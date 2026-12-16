#!/usr/bin/env python3
"""Cross-module checks: pipeline + runner + accounts + server working together (R1, R2).

Drives ``HarnessOrchestrator`` with the scriptable fake CLIs (tests/fake_cli.py):
the runner's own retries (another account, one soft retry) and the pipeline's fallback
providers never double up; a restarted attempt's text never reaches the next stage; every
failure ends with one clear line and a resumable turn; an unusable accounts.json stops at
once; a server shutdown kills the agent CLIs and records the turn as interrupted. Also the
server's account/auth/config endpoints and the main-chat routing contract.

Run: ``python3 tests/test_integration.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness_tree import procs  # noqa: E402
from harness_tree.accounts import AccountPool  # noqa: E402
from harness_tree.config import HarnessConfig, StageConfig, load_config  # noqa: E402
from harness_tree.pipeline import (  # noqa: E402
    HarnessOrchestrator,
    SessionStore,
    _extract_user_prompt,
    new_chat_fallback,
    parse_main_route,
    route_question,
)
from harness_tree.runner import stream_stage  # noqa: E402
from harness_tree.server import create_server  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -- {detail}"), flush=True)


def git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def pid_alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat[stat.rfind(")") + 2 :].split()[0] != "Z"


PLANNER = StageConfig(name="Planner", provider="codex", model="gpt-6.3-astra", effort="xhigh", mode="plan", sandbox="read-only")
EXECUTOR = StageConfig(
    name="Executor",
    provider="agy",
    model="gemini-4-neon",
    effort="xhigh",
    mode="exec",
    sandbox="workspace-write",
    fallback_providers=[{"provider": "claude", "model": "opus", "mode": "exec"}],
)
REVIEWER = StageConfig(name="Reviewer", provider="claude", model="opus", effort="xhigh", mode="review", sandbox="workspace-write")


class Env:
    """A plain git workspace (shared checkout), fake CLIs, two accounts per provider."""

    def __init__(self, td: Path, **cfg_kw) -> None:
        self.td = td
        self.bins = td / "bin"
        self.bins.mkdir()
        for name in ("codex", "agy", "claude"):
            shutil.copy(ROOT / "tests" / "fake_cli.py", self.bins / name)
            (self.bins / name).chmod(0o755)
        self.ws = td / "ws"
        self.ws.mkdir()
        git(self.ws, "init", "-q", "-b", "main")
        (self.ws / "app.py").write_text("print('v1')\n", encoding="utf-8")
        (self.ws / ".gitignore").write_text(".harness_tree/\n", encoding="utf-8")
        git(self.ws, "add", ".")
        git(self.ws, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
        self.cfg = HarnessConfig(
            readonly_sandbox="off",  # fake CLIs log into the test dir; sandbox tested in test_fix_findings
            workspace_dir=self.ws,
            state_dir=td / "state",
            cli_commands={p: str(self.bins / p) for p in ("codex", "agy", "claude")},
            stall_timeout_s=60.0,
            turn_timeout_s=120.0,
            stage_retries=1,
            pipelines={"t": [PLANNER, EXECUTOR, REVIEWER]},
            single_models={},
            **cfg_kw,
        )
        self.pool = AccountPool(self.cfg.state_dir / "accounts.json", auth_root=self.cfg.state_dir / "auth")
        for prov in ("codex", "agy", "claude"):
            self.pool.add_slot(prov, f"{prov}-1", priority=10)
            self.pool.add_slot(prov, f"{prov}-2", priority=20)
        self.n = 0

    def orch(self, pool: AccountPool | None = None) -> HarnessOrchestrator:
        return HarnessOrchestrator(self.cfg, pool or self.pool, SessionStore(self.cfg.sessions_state_path))

    def plan(self, **modes: list[str]) -> Path:
        self.n += 1
        path = self.td / f"plan{self.n}.json"
        path.write_text(json.dumps(modes), encoding="utf-8")
        os.environ["FAKE_PLAN"] = str(path)
        return path

    @staticmethod
    def calls(plan: Path, provider: str | None = None) -> list[dict]:
        log = plan.with_name(plan.name + ".log")
        if not log.exists():
            return []
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        return [r for r in rows if provider is None or r["provider"] == provider]

    def unbench_all(self) -> None:
        for prov in ("codex", "agy", "claude"):
            for sid in (f"{prov}-1", f"{prov}-2"):
                self.pool.unbench_slot(prov, sid)


def run_turn(orch: HarnessOrchestrator, chat: str, messages: list[dict], **kw) -> tuple[str, str, list[str]]:
    reasoning: list[str] = []
    content: list[str] = []
    errors: list[str] = []
    for delta in orch.run_stream("t", messages, session_id=chat, **kw):
        reasoning.append(delta.reasoning or "")
        content.append(delta.content or "")
        if delta.is_error:
            errors.append(delta.error_text)
    return "".join(reasoning), "".join(content), errors


# ---------------------------------------------------------------- 1. pipeline x runner retries

with tempfile.TemporaryDirectory(prefix="htree_int_") as tmp:
    env = Env(Path(tmp))
    orch = env.orch()

    # A Planner that crashes mid-answer is retried by the runner on the other account; the dead
    # attempt's half answer never becomes part of the plan the Executor gets.
    p1 = env.plan(codex=["crash", "ok"], agy=["ok"], claude=["ok"])
    r1, c1, e1 = run_turn(orch, "c-roll", [{"role": "user", "content": "build the feature"}])
    rec1 = orch.turn_states.load("c-roll")
    codex_calls = env.calls(p1, "codex")
    check(
        "runner retry inside a pipeline stage: the dead attempt's text is dropped, the retry runs on the other account",
        not e1
        and len(codex_calls) == 2
        and codex_calls[0]["codex_home"] != codex_calls[1]["codex_home"]
        and codex_calls[1]["codex_home"].endswith("codex-2")
        and "half an answer" not in str(rec1.get("plan_text"))
        and str(rec1.get("plan_text", "")).startswith("DONE codex call=1")
        and rec1.get("status") == "done"
        and "DONE claude" in c1,
        f"plan_text={rec1.get('plan_text')!r} calls={[c['codex_home'] for c in codex_calls]} err={e1}",
    )

    # The Executor crashes twice: the runner already retried once, so the pipeline goes straight
    # to the fallback provider (no second round of retries on agy).
    env.unbench_all()
    p2 = env.plan(codex=["ok"], agy=["crash", "crash"], claude=["ok"])
    r2, c2, e2 = run_turn(orch, "c-fb", [{"role": "user", "content": "build it"}])
    check(
        "runner gave up on agy after its own retry → the pipeline falls back to claude at once (no doubled retries)",
        not e2
        and len(env.calls(p2, "agy")) == 2
        and len(env.calls(p2, "claude")) == 2  # fallback Executor + Reviewer
        and len(env.calls(p2, "codex")) == 1
        and "falling back to claude / opus" in r2
        and "retrying agy" not in r2
        and orch.turn_states.load("c-fb").get("status") == "done",
        f"reason={r2[-600:]!r}",
    )

    # Every account of every candidate fails: one clear line, turn resumable from the Executor.
    env.unbench_all()
    p3 = env.plan(codex=["ok"], agy=["auth"], claude=["quota"])
    r3, c3, e3 = run_turn(orch, "c-dead", [{"role": "user", "content": "build it"}])
    rec3 = orch.turn_states.load("c-dead")
    check(
        "all accounts and fallbacks fail → exactly one '✗ Stopped at' line naming stage + why, turn recorded failed",
        not e3
        and c3.count("✗ ") == 1
        and "✗ Stopped at Stage 2/3 · Executor:" in c3
        and "login/auth error" in c3
        and "quota used up" in c3
        and "Nothing was landed" in c3
        and len(env.calls(p3, "agy")) == 2  # both agy accounts (auth → bench → next)
        and len(env.calls(p3, "claude")) == 2  # both claude accounts (quota → bench → next)
        and rec3.get("status") == "failed"
        and rec3.get("next_idx") == 1,
        f"content={c3!r} rec={ {k: rec3.get(k) for k in ('status', 'next_idx', 'error')} }",
    )
    env.unbench_all()
    p3b = env.plan(codex=["ok"], agy=["ok"], claude=["ok"])
    r3b, c3b, _ = run_turn(
        orch, "c-dead",
        [{"role": "user", "content": "build it"}, {"role": "assistant", "content": c3}, {"role": "user", "content": "continue"}],
    )
    check(
        "`continue` after the failure resumes at the Executor (the finished Planner is not re-run)",
        len(env.calls(p3b, "codex")) == 0
        and len(env.calls(p3b, "agy")) == 1
        and "Resuming the last task from Stage 2/3 · Executor" in r3b
        and orch.turn_states.load("c-dead").get("status") == "done",
        f"reason={r3b[-300:]!r}",
    )

    # Read-only guard forced on in the shared checkout: the Planner's edit is undone and the
    # Planner is retried by the pipeline (the runner does not retry a read-only violation).
    env.unbench_all()
    env.cfg.readonly_guard = "always"
    p4 = env.plan(codex=["edit", "ok"], agy=["ok"], claude=["ok"])
    r4, c4, e4 = run_turn(orch, "c-ro", [{"role": "user", "content": "plan it"}])
    env.cfg.readonly_guard = "auto"
    check(
        "a Planner edit is undone by the runner's guard and the pipeline retries the Planner once",
        not e4
        and len(env.calls(p4, "codex")) == 2
        and "changed files in a read-only stage (reverted)" in r4
        and (env.ws / "app.py").read_text() == "print('v1')\n"
        and orch.turn_states.load("c-ro").get("status") == "done",
        f"reason={r4[-500:]!r} app={(env.ws / 'app.py').read_text()!r}",
    )

    # An unusable accounts.json (no good copy to fall back on) stops the stage at once: no CLI
    # runs without account isolation, and no fallback provider is tried.
    env.unbench_all()
    env.cfg.state_dir.joinpath("accounts.json").write_text("{broken", encoding="utf-8")
    broken = AccountPool(env.cfg.state_dir / "accounts.json", auth_root=env.cfg.state_dir / "auth")
    p5 = env.plan(codex=["ok"], agy=["ok"], claude=["ok"])
    r5, c5, e5 = run_turn(env.orch(broken), "c-acct", [{"role": "user", "content": "build it"}])
    check(
        "unreadable accounts.json → one clear line at the Planner, no CLI started, nothing else tried",
        c5.count("✗ ") == 1
        and "✗ Stopped at Stage 1/3 · Planner:" in c5
        and "accounts.json" in c5
        and env.calls(p5) == [],
        f"content={c5!r} calls={env.calls(p5)}",
    )

# ---------------------------------------------------------------- 2. shutdown mid-stage

with tempfile.TemporaryDirectory(prefix="htree_int_sd_") as tmp:
    env = Env(Path(tmp))
    orch = env.orch()
    p6 = env.plan(codex=["ok"], agy=["stall"], claude=["ok"])
    box: dict = {}

    def _bg() -> None:
        box["out"] = run_turn(orch, "c-sd", [{"role": "user", "content": "build it"}])

    th = threading.Thread(target=_bg, daemon=True)
    th.start()
    deadline = time.time() + 30
    while time.time() < deadline and not env.calls(p6, "agy"):
        time.sleep(0.1)
    time.sleep(0.5)
    agy_pid = env.calls(p6, "agy")[0]["pid"] if env.calls(p6, "agy") else -1
    killed = orch.shutdown(timeout_s=15)
    th.join(timeout=20)
    rec6 = orch.turn_states.load("c-sd")
    check(
        "orchestrator.shutdown kills the running agent CLI and records the turn as interrupted (resumable)",
        killed >= 1
        and not th.is_alive()
        and agy_pid > 0
        and not pid_alive(agy_pid)
        and rec6.get("status") == "interrupted"
        and rec6.get("next_idx") == 1
        and "✗" not in box.get("out", ("", "", []))[1],
        f"killed={killed} rec={rec6.get('status')} next={rec6.get('next_idx')} out={box.get('out', ('', '', []))[1][-200:]!r}",
    )
    procs._shutting_down.clear()  # test hygiene: the flag is process-wide and permanent by design

    orch2 = env.orch()
    p6b = env.plan(codex=["ok"], agy=["ok"], claude=["ok"])
    r6b, c6b, _ = run_turn(
        orch2, "c-sd",
        [{"role": "user", "content": "build it"}, {"role": "assistant", "content": "…"}, {"role": "user", "content": "continue"}],
    )
    check(
        "after the restart `continue` resumes the interrupted Executor (Planner not re-run)",
        len(env.calls(p6b, "codex")) == 0
        and len(env.calls(p6b, "agy")) == 1
        and orch2.turn_states.load("c-sd").get("status") == "done",
        f"reason={r6b[-300:]!r}",
    )

# ---------------------------------------------------------------- 3. runner: callers can steer away from failed accounts

with tempfile.TemporaryDirectory(prefix="htree_int_ex_") as tmp:
    env = Env(Path(tmp))
    p7 = env.plan(claude=["ok"])
    meta7: dict = {}
    list(stream_stage(env.cfg, env.pool, REVIEWER, "x", env.ws, meta=meta7, exclude_slot_ids=("claude-1",)))
    meta8: dict = {}
    list(stream_stage(env.cfg, env.pool, REVIEWER, "x", env.ws, meta=meta8, exclude_slot_ids=("claude-1", "claude-2")))
    check(
        "exclude_slot_ids prefers another account, and still runs when every account was excluded",
        meta7.get("slot_id") == "claude-2" and meta8.get("outcome") == "ok" and meta8.get("slot_id") in {"claude-1", "claude-2"},
        f"{meta7.get('slot_id')} {meta8.get('slot_id')} {meta8.get('outcome')}",
    )
    p9 = env.plan(agy=["auth"])
    benched: list = []
    try:
        list(stream_stage(env.cfg, env.pool, StageConfig(name="X", provider="agy", model="m", mode="exec"), "x", env.ws))
    except Exception as exc:  # noqa: BLE001
        benched.append(str(exc))
    rows = {r["id"]: r for r in env.pool.list_slots(provider="agy")}
    check(
        "the runner benches with the failure kind (auth), and the no-account line comes from the pool's status",
        rows["agy-1"].get("bench_kind") == "auth" and rows["agy-2"].get("bench_kind") == "auth",
        f"{[(r['id'], r.get('bench_kind')) for r in rows.values()]} {benched}",
    )
    env.unbench_all()
    for sid in ("codex-1", "codex-2"):
        env.pool.bench_slot("codex", sid, "quota", cooldown_s=600, kind="quota")
    try:
        list(stream_stage(env.cfg, env.pool, PLANNER, "x", env.ws))
        no_acct = ""
    except Exception as exc:  # noqa: BLE001
        no_acct = str(exc)
    check(
        "no usable account → the error names each slot and why (from the pool), not a bare 'benched or reserved'",
        "No usable codex account" in no_acct and "codex-1:" in no_acct and "codex-2:" in no_acct,
        no_acct,
    )

# ---------------------------------------------------------------- 4. server endpoints

def _req(base: str, path: str, *, method: str = "GET", body: dict | None = None, key: str = "") -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=20) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read() or b"{}")


with tempfile.TemporaryDirectory(prefix="htree_int_srv_") as tmp:
    td = Path(tmp)
    cfg_path = td / "cfgdir" / "config.json"
    cfg_path.parent.mkdir()
    cfg_path.write_text(json.dumps({"workspace_dir": str(td), "state_dir": str(td / "state")}), encoding="utf-8")
    secret = "test-admin-key-123"
    os.environ["HARNESS_TREE_API_KEY_SHA256"] = hashlib.sha256(secret.encode()).hexdigest()
    try:
        scfg = load_config(cfg_path)
    finally:
        os.environ.pop("HARNESS_TREE_API_KEY_SHA256", None)
    scfg.host, scfg.port = "127.0.0.1", 0
    spool = AccountPool(scfg.state_dir / "accounts.json", auth_root=scfg.state_dir / "auth")
    spool.add_slot("claude", "c1", api_key="sk-keep-me-0000000000")
    srv = create_server(scfg, pool=spool)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        ok_status, _ = _req(base, "/v1/models", key=secret)
        bad_status, _ = _req(base, "/v1/models", key="wrong")
        none_status, _ = _req(base, "/v1/models")
        check(
            "auth with only HARNESS_TREE_API_KEY_SHA256 in the environment: the right key passes, others get 401",
            scfg.api_key == "" and ok_status == 200 and bad_status == 401 and none_status == 401,
            f"{ok_status} {bad_status} {none_status}",
        )

        st, _ = _req(base, "/v1/accounts/add", method="POST", body={"provider": "claude", "slot_id": "c1", "label": "renamed"}, key=secret)
        kept = spool.get_slot("claude", "c1")
        check(
            "re-adding a slot over HTTP without api_key keeps the stored key (fields left out are not wiped)",
            st == 200 and kept is not None and kept.api_key == "sk-keep-me-0000000000" and kept.label == "renamed",
            f"{st} {kept}",
        )
        st, _ = _req(base, "/v1/accounts/bench", method="POST", body={"provider": "claude", "slot_id": "c1", "cooldown_s": 90}, key=secret)
        row = spool.list_slots(provider="claude")[0]
        check("a bench from the API is recorded as manual (exact duration)", st == 200 and row.get("bench_kind") == "manual", str(row.get("bench_kind")))

        if os.geteuid() != 0:
            before = sorted(srv.cfg.pipelines)
            cfg_path.chmod(0o400)
            cfg_path.parent.chmod(0o500)
            try:
                st, body = _req(base, "/v1/tree", method="POST", body={"action": "upsert_pipeline", "pipeline_id": "new-one", "stages": [{"name": "S", "provider": "claude", "model": "opus"}]}, key=secret)
            finally:
                cfg_path.parent.chmod(0o700)
                cfg_path.chmod(0o600)
            check(
                "a config that cannot be saved (read-only) leaves the running tree unchanged",
                st == 500 and "nothing changed" in json.dumps(body) and sorted(srv.cfg.pipelines) == before,
                f"{st} {body} {sorted(srv.cfg.pipelines)}",
            )

        (scfg.state_dir / "accounts.json").write_text("{broken", encoding="utf-8")
        fresh_pool = AccountPool(scfg.state_dir / "accounts.json", auth_root=scfg.state_dir / "auth")
        srv.pool = fresh_pool
        st_acc, body_acc = _req(base, "/v1/accounts", key=secret)
        st_tree, _ = _req(base, "/v1/tree", key=secret)
        check(
            "an unusable accounts.json answers 503 with the reason on /v1/accounts and /v1/tree (no dropped connection)",
            st_acc == 503 and st_tree == 503 and "accounts.json" in json.dumps(body_acc),
            f"{st_acc} {st_tree} {body_acc}",
        )
    finally:
        srv.shutdown()
        srv.server_close()

# ---------------------------------------------------------------- 5. main-chat routing contract with the Hermes router plugin

task = "add dark mode to the editor"
rq = route_question(task)
fb = new_chat_fallback(task)
here_after_fb = parse_main_route([
    {"role": "user", "content": task},
    {"role": "assistant", "content": rq},
    {"role": "user", "content": "new"},
    {"role": "assistant", "content": fb},
    {"role": "user", "content": "here"},
])
after_ok = parse_main_route([
    {"role": "user", "content": task},
    {"role": "assistant", "content": rq},
    {"role": "user", "content": "[Message withheld: a pre_llm_call policy hook blocked it.]"},
    {"role": "assistant", "content": "✓ New chat **add dark mode** started → @session:abc"},
    {"role": "user", "content": "here"},
])
bang_here = parse_main_route([
    {"role": "user", "content": "!new fix the export button"},
    {"role": "assistant", "content": new_chat_fallback("fix the export button")},
    {"role": "user", "content": "do it here"},
])
new_after_pending = parse_main_route([
    {"role": "user", "content": task},
    {"role": "assistant", "content": rq},
    {"role": "user", "content": "[Message withheld: a pre_llm_call policy hook blocked it.]"},
    {"role": "assistant", "content": "⏳ New chat **add dark mode** still opening. Reply `new` to check."},
    {"role": "user", "content": "new"},
])
check(
    "`here` after the 'couldn't open a new chat' fallback still runs the pending task here",
    here_after_fb[0] == "here" and here_after_fb[2] == task and here_after_fb[1][-1]["content"] == task,
    str(here_after_fb),
)
check(
    "after the router opened the new chat (✓), a later `here` is an ordinary message (never runs the task twice)",
    after_ok == ("", after_ok[1], "") and len(after_ok[1]) == 5,
    str(after_ok[0]),
)
check(
    "`!new <task>` → fallback → `do it here` runs that task here (without the !new prefix)",
    bang_here[0] == "here" and bang_here[2] == "fix the export button" and bang_here[1][-1]["content"] == "fix the export button",
    str(bang_here),
)
check(
    "`new` after the router's '⏳ still opening' reply reaching the harness gets the fallback for the same task",
    new_after_pending == ("new", [], task),
    str(new_after_pending),
)
ctx = _extract_user_prompt(
    [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "an answer"},
        {"role": "user", "content": "[Message withheld: a pre_llm_call policy hook blocked it.]"},
        {"role": "assistant", "content": "✓ New chat **x** started → @session:abc"},
        {"role": "user", "content": "next question"},
    ],
    include_context=True,
)
check(
    "router noise (withheld rows, ✓/⏳ New chat replies) never reaches a stage prompt as chat context",
    "Message withheld" not in ctx and "New chat" not in ctx and "first question" in ctx and ctx.endswith("next question"),
    ctx,
)

# ---------------------------------------------------------------- 6. config keys and process hardening

with tempfile.TemporaryDirectory(prefix="htree_int_cfg_") as tmp:
    cpath = Path(tmp) / "c.json"
    cpath.write_text(json.dumps({
        "readonly_guard": False,
        "rate_limit_cooldown_s": 120,
        "overload_cooldown_s": 30,
        "auth_cooldown_s": 7200,
        "max_concurrent_cli": 6,
        "codex_native_sandbox": True,
    }), encoding="utf-8")
    c = load_config(cpath)
    bad = Path(tmp) / "bad.json"
    bad.write_text(json.dumps({"api_key_sha256": "nothex"}), encoding="utf-8")
    try:
        load_config(bad)
        bad_ok = False
    except ValueError:
        bad_ok = True
    check(
        "runner tuning keys load from the config (readonly_guard off, cooldowns, CLI cap, codex sandbox) and a bad key hash is refused",
        c.readonly_guard == "off"
        and c.rate_limit_cooldown_s == 120.0
        and c.overload_cooldown_s == 30.0
        and c.auth_cooldown_s == 7200.0
        and c.max_concurrent_cli == 6
        and c.codex_native_sandbox is True
        and bad_ok,
        str(c.to_public_dict().get("readonly_guard")),
    )

if sys.platform.startswith("linux"):
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import ctypes, subprocess, sys\n"
            "from harness_tree.__main__ import _make_non_dumpable\n"
            "print(_make_non_dumpable())\n"
            "print(ctypes.CDLL(None).prctl(3, 0, 0, 0, 0))\n"
            "child = subprocess.run([sys.executable, '-c', 'import ctypes; print(ctypes.CDLL(None).prctl(3, 0, 0, 0, 0))'], capture_output=True, text=True)\n"
            "print(child.stdout.strip())\n",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "HARNESS_TREE_DUMPABLE"},
    )
    lines = probe.stdout.split()
    check(
        "the server process is made non-dumpable (agents cannot read its environ); CLIs it starts are normal again",
        lines[:3] == ["ok", "0", "1"],
        probe.stdout + probe.stderr,
    )

# ---------------------------------------------------------------- Report

leftover = procs.live_trees()
check("no agent CLI process trees left registered", not leftover, str(leftover))

failed = [r for r in results if not r[1]]
for name, ok, detail in results:
    if not ok:
        print(f"FAIL  {name}  {detail}")
print(f"\n{len(results) - len(failed)}/{len(results)} integration checks passed.")
sys.exit(1 if failed else 0)
