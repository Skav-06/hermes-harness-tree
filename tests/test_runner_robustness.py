#!/usr/bin/env python3
"""Robustness tests for harness_tree.runner (R1: one failing agent must not wreck the tree).

Runs fake codex/agy/claude CLIs (tests/fake_cli.py) through ``stream_stage`` and checks:
typed failures, account rollover, retries, restart deltas, process-tree kills (no orphans),
read-only enforcement for gate/plan stages, codex sandbox bypass, agy AI credits forced
off, and large-prompt delivery. Run: ``python3 tests/test_runner_robustness.py``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness_tree import failures as F  # noqa: E402
from harness_tree import procs, stage_guard  # noqa: E402
from harness_tree.accounts import AccountPool  # noqa: E402
from harness_tree.config import HarnessConfig, StageConfig  # noqa: E402
from harness_tree.projectors import QuotaLimitError  # noqa: E402
from harness_tree.runner import (  # noqa: E402
    ARGV_PROMPT_LIMIT,
    StageExecutionError,
    build_cli_command,
    build_cli_invocation,
    ensure_agy_credits_off,
    readonly_guard_wanted,
    stream_stage,
)

results: list[tuple[str, bool, str]] = []


from harness_tree.runner import _MEDIA_RULE  # noqa: E402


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


class Env:
    def __init__(self, td: Path) -> None:
        self.td = td
        self.bins = td / "bin"
        self.bins.mkdir()
        for name in ("codex", "agy", "claude"):
            shutil.copy(ROOT / "tests" / "fake_cli.py", self.bins / name)
            (self.bins / name).chmod(0o755)
        self.plan_n = 0
        self.ws = td / "ws"
        self.ws.mkdir()
        git(self.ws, "init", "-q", "-b", "main")
        (self.ws / "app.py").write_text("print('v1')\n", encoding="utf-8")
        (self.ws / ".gitignore").write_text(".harness_tree/\n", encoding="utf-8")
        git(self.ws, "add", ".")
        git(self.ws, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
        self.wt = td / "wt-chat1"
        git(self.ws, "worktree", "add", "-q", "-b", "hermes/chat1", str(self.wt))
        self.cfg = HarnessConfig(
            readonly_sandbox="off",  # fake CLIs log into the test dir; sandbox tested in test_fix_findings
            workspace_dir=self.ws,
            state_dir=td / "state",
            cli_commands={p: str(self.bins / p) for p in ("codex", "agy", "claude")},
            stall_timeout_s=30.0,
            turn_timeout_s=120.0,
        )
        self.pool = AccountPool(self.cfg.state_dir / "accounts.json", auth_root=self.cfg.state_dir / "auth")
        for prov in ("codex", "agy", "claude"):
            self.pool.add_slot(prov, f"{prov}-1", priority=10)
            self.pool.add_slot(prov, f"{prov}-2", priority=20)
        self.plan_path = td / "plan.json"

    def plan(self, **modes: list[str]) -> Path:
        self.plan_n += 1
        path = self.td / f"plan{self.plan_n}.json"
        path.write_text(json.dumps(modes), encoding="utf-8")
        os.environ["FAKE_PLAN"] = str(path)
        return path

    def calls(self, plan: Path) -> list[dict]:
        log = plan.with_name(plan.name + ".log")
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]

    def reset_pool(self) -> None:
        for prov in ("codex", "agy", "claude"):
            for sid in (f"{prov}-1", f"{prov}-2"):
                self.pool.unbench_slot(prov, sid) if hasattr(self.pool, "unbench_slot") else None
                slot = self.pool._slots.get((prov, sid))
                if slot is not None:
                    slot.benched_until = 0.0

    def run(self, stage: StageConfig, prompt: str = "do the thing", cwd: Path | None = None, **kw):
        self.reset_pool()
        meta: dict = kw.pop("meta", {})
        deltas = []
        exc = None
        try:
            for d in stream_stage(self.cfg, self.pool, stage, prompt, cwd or self.wt, meta=meta, **kw):
                deltas.append(d)
        except Exception as e:  # noqa: BLE001
            exc = e
        return deltas, exc, meta


def content_of(deltas) -> str:
    return "".join(d.content for d in deltas if d.content)


def reasoning_of(deltas) -> str:
    return "".join(d.reasoning for d in deltas if d.reasoning)


PLAN = StageConfig(name="Planner", provider="codex", model="gpt-6.3-astra", effort="xhigh", mode="plan", sandbox="read-only")
GATE = StageConfig(name="Gate", provider="agy", model="gemini-4-carbon-medium", effort="medium", mode="gate", sandbox="read-only")
EXEC = StageConfig(name="Executor", provider="agy", model="gemini-4-neon-xhigh", effort="xhigh", mode="exec")
REVIEW = StageConfig(name="Reviewer", provider="claude", model="claude-opus-5-5", effort="high", mode="review")
CODEX_EXEC = StageConfig(name="Executor", provider="codex", model="gpt-6.3-astra", effort="high", mode="exec")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="ht-runner-") as td_raw:
        env = Env(Path(td_raw))
        cfg = env.cfg

        # ------------------------------------------------------------ command building
        new_cmd = build_cli_command(cfg, PLAN, "plan it")
        res_cmd = build_cli_command(cfg, PLAN, "follow up", resume_id="thr_1")
        check(
            "codex exec runs with --dangerously-bypass-approvals-and-sandbox and no --sandbox",
            "--dangerously-bypass-approvals-and-sandbox" in new_cmd and "--sandbox" not in new_cmd and new_cmd[-1] == "plan it",
            str(new_cmd),
        )
        check(
            "codex resume keeps order, bypass flag, model and effort",
            res_cmd[1:5] == ["exec", "resume", "thr_1", "--json"]
            and "--dangerously-bypass-approvals-and-sandbox" in res_cmd
            and "gpt-6.3-astra" in res_cmd
            and 'model_reasoning_effort="xhigh"' in res_cmd
            and res_cmd[-1] == "follow up",
            str(res_cmd),
        )
        cfg.codex_native_sandbox = True  # type: ignore[attr-defined]
        native_new = build_cli_command(cfg, PLAN, "p")
        native_res = build_cli_command(cfg, PLAN, "p", resume_id="thr_1")
        del cfg.codex_native_sandbox  # type: ignore[attr-defined]
        check(
            "codex_native_sandbox keeps --sandbox on exec and sandbox_mode on resume",
            "--sandbox" in native_new
            and "--dangerously-bypass-approvals-and-sandbox" not in native_new
            and 'sandbox_mode="read-only"' in native_res,
            f"{native_new} / {native_res}",
        )
        dash = build_cli_command(cfg, PLAN, "--help me")
        check("prompt starting with '-' is not parsed as a flag", dash[-1] == " --help me", str(dash[-1:]))

        sneaky = StageConfig(name="Exec", provider="agy", model="gemini-4-neon-xhigh", mode="exec", extra_settings={"useG1Credits": True, "foo": 1})
        agy_cmd = build_cli_command(cfg, sneaky, "x")
        settings = json.loads(agy_cmd[agy_cmd.index("--settings") + 1])
        check("agy --settings always forces useG1Credits false", settings.get("useG1Credits") is False and settings.get("foo") == 1, str(settings))
        plain_cmd = build_cli_command(cfg, EXEC, "x")
        check("agy --settings is passed even without extra_settings", "--settings" in plain_cmd, str(plain_cmd))

        home = env.td / "agyhome"
        sfile = home / ".gemini" / "antigravity-cli" / "settings.json"
        r1 = ensure_agy_credits_off(home)
        data1 = json.loads(sfile.read_text())
        sfile.write_text(json.dumps({"useG1Credits": True, "theme": "dark"}))
        r2 = ensure_agy_credits_off(home)
        data2 = json.loads(sfile.read_text())
        r3 = ensure_agy_credits_off(home)
        mode = sfile.stat().st_mode & 0o777
        sfile.write_text("{not json")
        r4 = ensure_agy_credits_off(home)
        legacy = home / ".gemini" / "settings.json"
        legacy.write_text(json.dumps({"useG1Credits": True, "x": 2}))
        r5 = ensure_agy_credits_off(home)
        legacy_data = json.loads(legacy.read_text())
        home2 = env.td / "agyhome2"
        ensure_agy_credits_off(home2)
        check(
            "legacy ~/.gemini/settings.json with credits on is switched off, never created",
            r5 == "unparsable; legacy written" and legacy_data == {"useG1Credits": False, "x": 2}
            and not (home2 / ".gemini" / "settings.json").exists(),
            f"{r5} {legacy_data}",
        )
        check(
            "agy slot settings.json: credits pinned off, other keys kept, 0600, bad JSON left alone",
            r1 == "written" and data1 == {"useG1Credits": False}
            and r2 == "written" and data2 == {"useG1Credits": False, "theme": "dark"}
            and r3 == "ok" and mode == 0o600 and r4 == "unparsable" and sfile.read_text() == "{not json",
            f"{r1} {data1} {r2} {data2} {r3} {oct(mode)} {r4}",
        )

        big = "x" * (ARGV_PROMPT_LIMIT + 10)
        inv = build_cli_invocation(cfg, PLAN, big)
        check("huge codex prompt goes via stdin ('-')", inv.argv[-1] == "-" and inv.stdin_text == big, str(inv.argv[-3:]))
        inv_c = build_cli_invocation(cfg, REVIEW, big)
        check("huge claude prompt goes via stdin (no positional)", big not in inv_c.argv and inv_c.stdin_text == big, str(inv_c.argv[:3]))

        # ------------------------------------------------------------ classification
        table = [
            ("You've hit your usage limit (weekly limit reached)", False, F.QUOTA),
            ("429 Too Many Requests", False, F.RATE),
            ("529 overloaded_error", False, F.OVERLOAD),
            ("401 Unauthorized: invalid api key", False, F.AUTH),
            ("No conversation found with session ID: abc", True, F.RESUME_MISS),
            ("No conversation found with session ID: abc", False, ""),
            ("bwrap: No permissions to create a new namespace", False, F.SANDBOX),
            ('Rejected("approval request failed")', False, F.SANDBOX),
            ("edited line 4290 of app.py", False, ""),
            ("Context limit reached, compacting", False, ""),
        ]
        bad = [(t, r, k, F.classify_error_text(t, resuming=r)) for t, r, k in table if F.classify_error_text(t, resuming=r) != k]
        check("failure classification table", not bad, str(bad))
        sf = StageExecutionError("x", kind=F.SANDBOX, provider="codex", stage_name="Planner", detail="bwrap failed")
        check(
            "StageFailure carries kind / fallback / one-line summary",
            sf.kind == F.SANDBOX and sf.fallback_ok and not sf.retry_same_provider
            and "Planner" in sf.summary() and "\n" not in sf.summary()
            and QuotaLimitError("q").kind == F.QUOTA
            and StageExecutionError("t", timed_out=True).kind == F.TIMEOUT,
            sf.summary(),
        )

        # ------------------------------------------------------------ success paths
        p = env.plan(codex=["ok"])
        deltas, exc, meta = env.run(PLAN)
        calls = env.calls(p)
        check(
            "plan stage succeeds; meta has slot/outcome/attempts; bypass flag reached the CLI",
            exc is None and "DONE codex" in content_of(deltas) and meta.get("outcome") == "ok"
            and meta.get("slot_id") == "codex-1" and len(meta.get("attempts", [])) == 1
            and "--dangerously-bypass-approvals-and-sandbox" in calls[0]["argv"],
            f"{exc!r} {meta}",
        )

        p = env.plan(agy=["ok"])
        deltas, exc, meta = env.run(EXEC)
        calls = env.calls(p)
        slot_settings = Path(calls[0]["home"]) / ".gemini" / "antigravity-cli" / "settings.json" if calls else Path("/nonexistent")
        check(
            "agy run pins useG1Credits false in the slot home before starting",
            exc is None and slot_settings.is_file() and json.loads(slot_settings.read_text()).get("useG1Credits") is False,
            f"{exc!r} {slot_settings}",
        )

        p = env.plan(codex=["ok_dash"])
        deltas, exc, meta = env.run(PLAN, prompt="-rf everything")
        check("leading-dash prompt reaches codex intact", exc is None and "PROMPT< -rf everything>" in content_of(deltas), content_of(deltas))

        p = env.plan(codex=["ok_stdin"])
        deltas, exc, meta = env.run(PLAN, prompt=big)
        check("huge prompt is delivered to codex on stdin", exc is None and f"STDIN={len(big)}" in content_of(deltas), f"{exc!r} {content_of(deltas)[:80]}")

        p = env.plan(agy=["prompt_file"])
        deltas, exc, meta = env.run(EXEC, prompt=big)
        info_txt = content_of(deltas)
        leftovers = list((env.wt / ".harness_tree" / "prompts").glob("*.md")) if (env.wt / ".harness_tree" / "prompts").exists() else []
        check(
            "huge agy prompt goes through a prompt file that is removed afterwards",
            # the file holds the prompt plus the harness's agy media rule
            exc is None and '"exists": true' in info_txt and f'"size": {len((big + _MEDIA_RULE).encode())}' in info_txt
            and not leftovers,
            f"{exc!r} {info_txt[:200]} {leftovers}",
        )

        p = env.plan(agy=["reasoning_only"])
        deltas, exc, meta = env.run(EXEC)
        check("exec stage that only worked through tools (no summary) still passes", exc is None and meta.get("outcome") == "ok", f"{exc!r}")

        # ------------------------------------------------------------ failure paths
        p = env.plan(codex=["sandbox"])
        t0 = time.monotonic()
        deltas, exc, meta = env.run(PLAN)
        dt = time.monotonic() - t0
        check(
            "codex 'bwrap: No permissions' kills the run at once and fails as sandbox (no account retry)",
            isinstance(exc, StageExecutionError) and exc.kind == F.SANDBOX and dt < 15 and len(env.calls(p)) == 1,
            f"{exc!r} dt={dt:.1f} calls={len(env.calls(p))}",
        )
        p = env.plan(codex=["approval"])
        deltas, exc, meta = env.run(PLAN)
        check("codex 'approval request failed' fails as sandbox", isinstance(exc, StageExecutionError) and exc.kind == F.SANDBOX, f"{exc!r}")

        p = env.plan(claude=["resume_miss_stderr", "ok"])
        deltas, exc, meta = env.run(REVIEW, resume_id="gone-123", preferred_slot_id="claude-1", fresh_prompt="FULL CONTEXT PROMPT")
        calls = env.calls(p)
        check(
            "claude 'No conversation found' → one fresh retry with the full-context prompt",
            exc is None and len(calls) == 2 and "--resume" in calls[0]["argv"] and "--resume" not in calls[1]["argv"]
            and "FULL CONTEXT PROMPT" in calls[1]["argv"] and any(d.restart for d in deltas),
            f"{exc!r} {[c['argv'][:3] for c in calls]}",
        )

        p = env.plan(agy=["agy_new_conv", "ok"])
        deltas, exc, meta = env.run(EXEC, resume_id="agy-conv-1", preferred_slot_id="agy-1", fresh_prompt="FULL")
        calls = env.calls(p)
        check(
            "agy silently starting a new conversation on --resume counts as a resume miss",
            exc is None and len(calls) == 2 and "--resume" not in calls[1]["argv"]
            and "answer without the chat context" not in content_of(deltas)[-60:] and any(d.restart for d in deltas),
            f"{exc!r} {meta.get('attempts')}",
        )

        p = env.plan(codex=["empty", "ok"])
        deltas, exc, meta = env.run(PLAN)
        calls = env.calls(p)
        check(
            "exit 0 without an answer is retried once on the other account",
            exc is None and len(calls) == 2 and calls[0]["codex_home"] != calls[1]["codex_home"]
            and meta["attempts"][0]["outcome"] == F.EMPTY_OUTPUT,
            f"{exc!r} {meta.get('attempts')}",
        )
        p = env.plan(codex=["garbage"])
        deltas, exc, meta = env.run(PLAN)
        check(
            "garbage output twice → empty_output failure that quotes the output",
            isinstance(exc, StageExecutionError) and exc.kind == F.EMPTY_OUTPUT and "Usage: codex exec" in str(exc)
            and len(env.calls(p)) == 2,
            f"{exc!r}",
        )

        p = env.plan(agy=["crash", "ok"])
        deltas, exc, meta = env.run(EXEC)
        calls = env.calls(p)
        restart_idx = next((i for i, d in enumerate(deltas) if d.restart), -1)
        check(
            "crash after partial output → restart delta, retry on the other account, success",
            exc is None and len(calls) == 2 and calls[0]["home"] != calls[1]["home"] and restart_idx > 0
            and "half an answer" in content_of(deltas[:restart_idx]) and "DONE agy" in content_of(deltas[restart_idx:]),
            f"{exc!r} restart_idx={restart_idx}",
        )
        p = env.plan(agy=["media_budget", "ok"])
        deltas, exc, meta = env.run(EXEC)
        calls = env.calls(p)
        check(
            "agy media budget error → retry told not to open media; every agy exec prompt carries the media rule",
            exc is None and len(calls) == 2
            and all("never open video or audio files" in c["prompt_tail"] for c in calls)
            and "previous attempt of this stage failed" not in calls[0]["prompt_tail"]
            and "previous attempt of this stage failed" in calls[1]["prompt_tail"],
            f"{exc!r} {[c['prompt_tail'][-300:] for c in calls]}",
        )
        p = env.plan(agy=["crash", "ok"])
        deltas, exc, meta = env.run(EXEC)
        calls = env.calls(p)
        check(
            "a plain crash retry gets no media note",
            exc is None and len(calls) == 2 and "previous attempt of this stage failed" not in calls[1]["prompt_tail"],
            f"{exc!r}",
        )
        p = env.plan(agy=["ok"])
        deltas, exc, meta = env.run(GATE)
        check(
            "the agy gate (Carbon Q&A) gets no media rule",
            exc is None and "never open video or audio files" not in env.calls(p)[0]["prompt_tail"],
            f"{exc!r}",
        )
        p = env.plan(codex=["ok"])
        deltas, exc, meta = env.run(PLAN)
        check(
            "non-agy stages get no media rule",
            exc is None and "never open video or audio files" not in env.calls(p)[0]["prompt_tail"],
            f"{exc!r}",
        )
        p = env.plan(agy=["media_budget", "quota", "ok"])
        deltas, exc, meta = env.run(EXEC, fresh_prompt="FULL")
        calls = env.calls(p)
        check(
            "media budget error, then a quota rollover: the third attempt is still told why the first failed",
            exc is None and len(calls) == 3
            and "previous attempt of this stage failed" not in calls[0]["prompt_tail"]
            and all("previous attempt of this stage failed" in c["prompt_tail"] for c in calls[1:])
            and all(c["prompt_tail"].count("previous attempt of this stage failed") == 1 for c in calls[1:]),
            f"{exc!r} {[c['prompt_tail'][-200:] for c in calls]}",
        )
        check(
            "the media rule says frames go only into .harness_tree/frames/",
            ".harness_tree/frames/" in _MEDIA_RULE and "never anywhere else in the project" in _MEDIA_RULE,
            _MEDIA_RULE,
        )
        p = env.plan(agy=["crash"])
        deltas, exc, meta = env.run(EXEC)
        check(
            "two crashes → typed crash failure with returncode and emitted_output",
            isinstance(exc, StageExecutionError) and exc.kind == F.CRASH and exc.returncode == 101 and exc.emitted_output
            and "panicked" in str(exc) and meta.get("outcome") == "failed" and meta["failure"]["kind"] == F.CRASH,
            f"{exc!r} {meta.get('failure')}",
        )

        p = env.plan(codex=["quota", "ok"])
        deltas, exc, meta = env.run(PLAN)
        slot1 = env.pool._slots[("codex", "codex-1")]
        q_bench = slot1.benched_until - time.time()
        check(
            "quota → bench ~quota_cooldown_s and roll over",
            exc is None and len(env.calls(p)) == 2 and q_bench > 3000 and any(d.restart for d in deltas),
            f"{exc!r} bench={q_bench:.0f}",
        )
        p = env.plan(codex=["rate", "ok"])
        deltas, exc, meta = env.run(PLAN)
        r_bench = env.pool._slots[("codex", "codex-1")].benched_until - time.time()
        check("429 rate limit → short bench (≈300s) and roll over", exc is None and 200 < r_bench < 400, f"{exc!r} bench={r_bench:.0f}")
        p = env.plan(claude=["overload", "ok"])
        deltas, exc, meta = env.run(REVIEW)
        o_bench = env.pool._slots[("claude", "claude-1")].benched_until - time.time()
        check("529 overloaded → very short bench (≈60s) and roll over", exc is None and 0 < o_bench < 120, f"{exc!r} bench={o_bench:.0f}")
        p = env.plan(codex=["quota"])
        deltas, exc, meta = env.run(PLAN)
        check(
            "quota on every account → QuotaLimitError(kind=quota)",
            isinstance(exc, QuotaLimitError) and exc.kind == F.QUOTA and len(env.calls(p)) == 2,
            f"{exc!r}",
        )
        p = env.plan(codex=["transient_429"])
        deltas, exc, meta = env.run(PLAN)
        check(
            "codex transient 'Reconnecting... 429' followed by success is not benched",
            exc is None and len(env.calls(p)) == 1 and env.pool._slots[("codex", "codex-1")].benched_until == 0.0
            and "codex retried by itself" in content_of(deltas),
            f"{exc!r} {meta.get('attempts')}",
        )
        os.environ["HARNESS_TREE_API_KEY"] = "test-secret-value"
        p = env.plan(codex=["env_dump"])
        deltas, exc, meta = env.run(PLAN)
        os.environ.pop("HARNESS_TREE_API_KEY", None)
        check("HARNESS_TREE_* settings and keys never reach the agent CLI", exc is None and "LEAKED=" in content_of(deltas) and "HARNESS_TREE_" not in content_of(deltas), content_of(deltas)[-80:])

        p = env.plan(agy=["auth", "ok"])
        deltas, exc, meta = env.run(EXEC)
        check("auth failure → bench and roll over to the next account", exc is None and len(env.calls(p)) == 2, f"{exc!r}")

        # ------------------------------------------------------------ process handling
        cfg.stall_timeout_s = 3.0
        pids_file = env.td / "pids.txt"
        os.environ["FAKE_PIDS"] = str(pids_file)
        p = env.plan(agy=["tree_hang", "ok"])
        deltas, exc, meta = env.run(EXEC)
        time.sleep(0.3)
        pids = [int(x) for x in pids_file.read_text().split()] if pids_file.exists() else []
        alive = [pid for pid in pids if pid_alive(pid)]
        check(
            "stall kills the CLI with child, grandchild, setsid'd and TERM-ignoring descendants; retry succeeds",
            exc is None and len(pids) >= 5 and not alive and meta["attempts"][0]["outcome"] == F.STALL,
            f"{exc!r} pids={pids} alive={alive} attempts={meta.get('attempts')}",
        )

        os.environ["FAKE_BUSY_S"] = "5"
        p = env.plan(codex=["busy_silent"])
        deltas, exc, meta = env.run(CODEX_EXEC)
        check("silent but CPU-busy CLI (e.g. running tests) is not treated as stalled", exc is None and len(env.calls(p)) == 1, f"{exc!r} {meta.get('attempts')}")

        p = env.plan(agy=["stall"])
        deltas, exc, meta = env.run(EXEC)
        check("stall on both attempts → typed stall failure", isinstance(exc, StageExecutionError) and exc.kind == F.STALL, f"{exc!r}")
        cfg.stall_timeout_s = 30.0

        cfg.turn_timeout_s = 2.0
        p = env.plan(codex=["stall"])
        deltas, exc, meta = env.run(PLAN)
        check(
            "turn timeout → typed timeout failure, not retried",
            isinstance(exc, StageExecutionError) and exc.kind == F.TIMEOUT and len(env.calls(p)) == 1,
            f"{exc!r} calls={len(env.calls(p))}",
        )
        cfg.turn_timeout_s = 120.0

        p = env.plan(codex=["linger"])
        t0 = time.monotonic()
        deltas, exc, meta = env.run(PLAN)
        dt = time.monotonic() - t0
        check("CLI that exits but leaves a child holding stdout does not hang the stage", exc is None and dt < 15, f"{exc!r} dt={dt:.1f}")

        # GeneratorExit: the client goes away mid-stage.
        pids_file.unlink(missing_ok=True)
        p = env.plan(agy=["tree_hang"])
        env.reset_pool()
        gen = stream_stage(cfg, env.pool, EXEC, "x", env.wt, meta={})
        got = None
        for d in gen:
            if d.content:
                got = d
                break
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and (not pids_file.exists() or len(pids_file.read_text().split()) < 5):
            time.sleep(0.1)
        gen.close()
        time.sleep(0.3)
        pids = [int(x) for x in pids_file.read_text().split()] if pids_file.exists() else []
        alive = [pid for pid in pids if pid_alive(pid)]
        check(
            "closing the stream generator kills the whole CLI tree",
            got is not None and len(pids) >= 5 and not alive and not procs.live_trees(),
            f"pids={pids} alive={alive} live={len(procs.live_trees())}",
        )

        # cancel_event
        pids_file.unlink(missing_ok=True)
        p = env.plan(agy=["tree_hang"])
        cancel = threading.Event()
        threading.Timer(1.5, cancel.set).start()
        deltas, exc, meta = env.run(EXEC, cancel_event=cancel)
        pids = [int(x) for x in pids_file.read_text().split()] if pids_file.exists() else []
        alive = [pid for pid in pids if pid_alive(pid)]
        check(
            "cancel kills the tree and returns quietly (outcome cancelled)",
            exc is None and meta.get("outcome") == "cancelled" and pids and not alive,
            f"{exc!r} {meta.get('outcome')} alive={alive}",
        )
        cancel2 = threading.Event()
        threading.Timer(1.0, cancel2.set).start()
        p = env.plan(agy=["stall"])
        deltas, exc, meta = env.run(EXEC, cancel_event=cancel2, raise_on_cancel=True)
        check(
            "raise_on_cancel → typed cancelled failure that must not fall back",
            isinstance(exc, StageExecutionError) and exc.kind == F.CANCELLED and not exc.fallback_ok,
            f"{exc!r}",
        )

        # Server shutdown (SIGTERM path) in a separate interpreter: terminate_all is final.
        pids_file.unlink(missing_ok=True)
        p = env.plan(agy=["tree_hang"])
        script = f"""
import sys, threading, time, json
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
from harness_tree.accounts import AccountPool
from harness_tree.config import HarnessConfig, StageConfig
from harness_tree import runner
cfg = HarnessConfig(workspace_dir=Path({str(env.ws)!r}), state_dir=Path({str(env.td / 'state2')!r}),
    cli_commands={{'agy': {str(env.bins / 'agy')!r}}}, stall_timeout_s=60, turn_timeout_s=120)
pool = AccountPool(cfg.state_dir / 'accounts.json', auth_root=cfg.state_dir / 'auth')
pool.add_slot('agy', 'agy-1')
stage = StageConfig(name='Executor', provider='agy', model='gemini-4-neon-xhigh', mode='exec')
meta = {{}}
done = threading.Event()
def run():
    for _ in runner.stream_stage(cfg, pool, stage, 'x', Path({str(env.wt)!r}), meta=meta):
        pass
    done.set()
t = threading.Thread(target=run, daemon=True); t.start()
pf = Path({str(pids_file)!r})
deadline = time.time() + 10
while time.time() < deadline and (not pf.exists() or len(pf.read_text().split()) < 5):
    time.sleep(0.1)
n = runner.terminate_all_cli('test shutdown')
done.wait(10)
print(json.dumps({{'killed_trees': n, 'stage_returned': done.is_set(), 'outcome': meta.get('outcome')}}))
"""
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60, env=os.environ.copy())
        time.sleep(0.3)
        pids = [int(x) for x in pids_file.read_text().split()] if pids_file.exists() else []
        alive = [pid for pid in pids if pid_alive(pid)]
        try:
            info = json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            info = {}
        check(
            "terminate_all_cli (server shutdown) kills running CLI trees and ends the stage",
            info.get("killed_trees") == 1 and info.get("stage_returned") and info.get("outcome") == "cancelled" and pids and not alive,
            f"{info} alive={alive} stderr={proc.stderr[-300:]}",
        )

        # ------------------------------------------------------------ read-only guard
        check(
            "guard auto-on for gate/plan in a chat worktree, off for exec and for the legacy shared checkout",
            readonly_guard_wanted(cfg, PLAN, env.wt) and readonly_guard_wanted(cfg, GATE, env.wt)
            and not readonly_guard_wanted(cfg, EXEC, env.wt) and not readonly_guard_wanted(cfg, PLAN, env.ws),
        )
        cfg.readonly_guard = "always"  # type: ignore[attr-defined]
        always_shared = readonly_guard_wanted(cfg, PLAN, env.ws)
        cfg.readonly_guard = "off"  # type: ignore[attr-defined]
        off_wt = readonly_guard_wanted(cfg, PLAN, env.wt)
        del cfg.readonly_guard  # type: ignore[attr-defined]
        check("readonly_guard config: 'always' covers the shared checkout, 'off' disables", always_shared and not off_wt)

        head0 = git(env.wt, "rev-parse", "HEAD")
        p = env.plan(codex=["edit"])
        deltas, exc, meta = env.run(PLAN)
        check(
            "planner editing a tracked file → edit undone, stage fails readonly_violation (no retry)",
            isinstance(exc, StageExecutionError) and exc.kind == F.READONLY_VIOLATION and not exc.retry_same_provider
            and (env.wt / "app.py").read_text() == "print('v1')\n" and git(env.wt, "status", "--porcelain") == ""
            and len(env.calls(p)) == 1,
            f"{exc!r} {(env.wt / 'app.py').read_text()!r} {git(env.wt, 'status', '--porcelain')!r} "
            f"ro={meta.get('readonly')} r={reasoning_of(deltas)[-300:]!r}",
        )

        p = env.plan(agy=["stray"])
        deltas, exc, meta = env.run(GATE)
        check(
            "gate leaving a stray new file → file removed, stage still passes",
            exc is None and not (env.wt / "notes_from_gate.md").exists() and "removed stray files" in reasoning_of(deltas),
            f"{exc!r}",
        )

        p = env.plan(codex=["commit"])
        deltas, exc, meta = env.run(PLAN)
        check(
            "planner committing → commit and edit undone (HEAD back), readonly_violation",
            isinstance(exc, StageExecutionError) and exc.kind == F.READONLY_VIOLATION
            and git(env.wt, "rev-parse", "HEAD") == head0 and git(env.wt, "status", "--porcelain") == "",
            f"{exc!r} head={git(env.wt, 'rev-parse', 'HEAD')} status={git(env.wt, 'status', '--porcelain')!r}",
        )

        p = env.plan(agy=["switch"])
        deltas, exc, meta = env.run(GATE)
        check(
            "gate switching branch → switched back, readonly_violation",
            isinstance(exc, StageExecutionError) and exc.kind == F.READONLY_VIOLATION
            and git(env.wt, "symbolic-ref", "HEAD") == "refs/heads/hermes/chat1",
            f"{exc!r} ref={git(env.wt, 'symbolic-ref', 'HEAD')}",
        )

        p = env.plan(codex=["stage_file"])
        deltas, exc, meta = env.run(PLAN)
        check(
            "planner staging an edit → index and file restored, readonly_violation",
            isinstance(exc, StageExecutionError) and exc.kind == F.READONLY_VIOLATION
            and git(env.wt, "status", "--porcelain") == "" and (env.wt / "app.py").read_text() == "print('v1')\n",
            f"{exc!r} {git(env.wt, 'status', '--porcelain')!r}",
        )

        # Pre-existing user changes survive the guard untouched.
        (env.wt / "app.py").write_text("print('user wip')\n", encoding="utf-8")
        (env.wt / "wip.txt").write_text("keep me\n", encoding="utf-8")
        p = env.plan(codex=["ok"])
        deltas, exc, meta = env.run(PLAN)
        keep_ok = exc is None and (env.wt / "app.py").read_text() == "print('user wip')\n" and (env.wt / "wip.txt").exists()
        p = env.plan(codex=["edit"])
        deltas, exc, meta = env.run(PLAN)
        check(
            "work in progress from before the stage is kept; only the stage's own edit is undone",
            keep_ok and isinstance(exc, StageExecutionError)
            and (env.wt / "app.py").read_text() == "print('user wip')\n" and (env.wt / "wip.txt").read_text() == "keep me\n",
            f"{exc!r} {(env.wt / 'app.py').read_text()!r}",
        )
        git(env.wt, "checkout", "-q", "--", "app.py")
        (env.wt / "wip.txt").unlink()

        # Shared checkout with isolation on: a lander fast-forward during the stage is accepted.
        cfg.worktree_isolation = True
        git(env.ws, "checkout", "-q", "-b", "next")
        (env.ws / "app.py").write_text("print('v2 landed')\n", encoding="utf-8")
        git(env.ws, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "landed")
        ff_sha = git(env.ws, "rev-parse", "HEAD")
        git(env.ws, "checkout", "-q", "main")
        os.environ["FAKE_FF_SHA"] = ff_sha
        p = env.plan(codex=["external_ff"])
        deltas, exc, meta = env.run(PLAN, cwd=env.ws)
        check(
            "fast-forward of the clean shared checkout during a plan stage is not undone",
            exc is None and git(env.ws, "rev-parse", "HEAD") == ff_sha and meta.get("readonly", {}).get("external_ff") is True,
            f"{exc!r} {meta.get('readonly')}",
        )
        cfg.worktree_isolation = False
        p = env.plan(codex=["edit"])
        deltas, exc, meta = env.run(PLAN, cwd=env.ws)
        legacy_kept = (env.ws / "app.py").read_text() == "print('edited by a read-only stage')\n"
        check("legacy shared checkout (no isolation): guard stays off", exc is None and legacy_kept, f"{exc!r}")
        git(env.ws, "checkout", "-q", "--", "app.py")

        # Writing stage with rollback_on_retry: partial work saved, tree reset before the retry.
        p = env.plan(agy=["edit_and_fail", "ok"])
        deltas, exc, meta = env.run(EXEC, rollback_on_retry=True)
        failed_dir = env.wt / ".harness_tree" / "failed"
        patches = list(failed_dir.glob("*.patch")) if failed_dir.exists() else []
        check(
            "rollback_on_retry: failed attempt's edits saved as a patch and reset before the retry",
            exc is None and patches and not (env.wt / "new_module.py").exists()
            and (env.wt / "app.py").read_text() == "print('v1')\n" and isinstance(meta.get("start_snapshot"), stage_guard.WorktreeSnapshot),
            f"{exc!r} patches={patches} status={git(env.wt, 'status', '--porcelain')!r}",
        )

        check("no CLI process trees left registered", not procs.live_trees(), str(procs.live_trees()))

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n{passed}/{len(results)} runner robustness checks passed.")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
