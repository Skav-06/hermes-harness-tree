#!/usr/bin/env python3
"""Account pool tests: disk sync with the CLI, file locking, honest status, benches, corrupt files."""
from __future__ import annotations

import fcntl
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness_tree import __main__ as cli  # noqa: E402
from harness_tree.accounts import (  # noqa: E402
    AccountPool,
    AccountStateError,
    classify_bench_reason,
    inspect_credentials,
)
from harness_tree.config import load_config  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))


SECRET = "sk-ant-ort01-SECRETVALUE-do-not-print"
NOW_MS = int(time.time() * 1000)


def write_claude(home: Path, *, refresh: str = SECRET, refresh_exp_ms: int | None = None,
                 access_exp_ms: int | None = None, access: str = "at-secret") -> None:
    home.mkdir(parents=True, exist_ok=True)
    oauth: dict = {"accessToken": access, "refreshToken": refresh}
    if refresh_exp_ms is not None:
        oauth["refreshTokenExpiresAt"] = refresh_exp_ms
    if access_exp_ms is not None:
        oauth["expiresAt"] = access_exp_ms
    tmp = home / ".credentials.json.tmp"
    tmp.write_text(json.dumps({"claudeAiOauth": oauth}), encoding="utf-8")
    os.replace(tmp, home / ".credentials.json")


def write_codex(home: Path, payload: dict) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "auth.json").write_text(json.dumps(payload), encoding="utf-8")


def write_agy(home: Path, rel: str = ".gemini/jetski-standalone-oauth-token") -> None:
    path = home / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"token": {"access_token": "a", "refresh_token": SECRET, "expiry": "x"}}))


def disk_slots(state: Path) -> dict[str, dict]:
    return {s["id"]: s for s in json.loads(state.read_text())["slots"]}


def clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HARNESS_TREE_")}
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def run_cli(cfg_path: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "harness_tree", "--config", str(cfg_path), "accounts", *args],
        cwd=str(ROOT), env=clean_env(), capture_output=True, text=True, timeout=60,
    )


def make_cfg(td: Path, **extra) -> Path:
    (td / "ws").mkdir(exist_ok=True)
    cfg = {"state_dir": str(td / "state"), "workspace_dir": str(td / "ws"), **extra}
    path = td / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


# ---------------------------------------------------------------- 1. CLI edits reach the running server

with tempfile.TemporaryDirectory(prefix="acct_sync_") as tmp:
    td = Path(tmp)
    cfg_path = make_cfg(td)
    state_dir = td / "state"
    state = state_dir / "accounts.json"

    r1 = run_cli(cfg_path, "add", "claude", "c1", "--priority", "10")
    r2 = run_cli(cfg_path, "add", "claude", "c2", "--priority", "20")
    for sid in ("c1", "c2"):
        write_claude(state_dir / "claude" / sid)
    srv = AccountPool(state, auth_root=state_dir, require_credentials=True)
    check("CLI add works and the server pool loads it",
          r1.returncode == 0 and r2.returncode == 0 and srv.select_slot("claude").id == "c1",
          r1.stdout + r1.stderr + r2.stderr)

    rb = run_cli(cfg_path, "bench", "claude", "c1", "--cooldown", "1h", "--reason", "manual test")
    sel = srv.select_slot("claude")
    check("CLI bench is honoured by the running server", rb.returncode == 0 and sel is not None and sel.id == "c2",
          rb.stdout + rb.stderr + str(sel))

    srv.record_turn("claude", "c2")
    d = disk_slots(state)
    check("server turn does not undo the CLI bench",
          d["c1"]["benched_until"] > time.time() + 3000 and d["c1"]["bench_kind"] == "manual"
          and d["c2"]["turns_used"] == 1, json.dumps(d))

    ra = run_cli(cfg_path, "add", "claude", "c3", "--priority", "1")
    write_claude(state_dir / "claude" / "c3")
    seen = [s["id"] for s in srv.list_slots("claude")]
    sel3 = srv.select_slot("claude")
    srv.record_turn("claude", "c3")
    d = disk_slots(state)
    check("slot added by the CLI is visible to the server and survives its next save",
          ra.returncode == 0 and "c3" in seen and sel3.id == "c3" and "c3" in d and d["c3"]["turns_used"] == 1
          and d["c1"]["benched_until"] > time.time(), f"{seen} {sel3} {list(d)}")

    rs = run_cli(cfg_path, "switch", "claude", "c2")
    sel_sw = srv.select_slot("claude")
    srv.record_turn("claude", "c2")
    d = disk_slots(state)
    check("CLI switch is honoured and not reverted by the server",
          rs.returncode == 0 and sel_sw.id == "c2" and d["c2"]["priority"] < d["c3"]["priority"],
          rs.stderr + json.dumps({k: v["priority"] for k, v in d.items()}))

    ru = run_cli(cfg_path, "unbench", "claude", "c1")
    c1 = [s for s in srv.list_slots("claude") if s["id"] == "c1"][0]
    check("CLI unbench is honoured by the server", ru.returncode == 0 and c1["status"] == "ready", str(c1))

    rr = run_cli(cfg_path, "remove", "claude", "c3")
    srv.record_turn("claude", "c3")
    benched_gone = srv.bench_slot("claude", "c3", "429", cooldown_s=60)
    d = disk_slots(state)
    check("CLI remove sticks: the server neither lists nor resurrects the slot",
          rr.returncode == 0 and "c3" not in d and benched_gone is False
          and all(s["id"] != "c3" for s in srv.list_slots()), rr.stdout + rr.stderr + str(list(d)))

    srv.bench_slot("claude", "c1", "You've hit your weekly limit", cooldown_s=3600)
    before = disk_slots(state)["c1"]
    rre = run_cli(cfg_path, "add", "claude", "c1", "--label", "Renamed")
    after = disk_slots(state)["c1"]
    check("re-adding a slot updates it but keeps bench, error, turns and priority",
          rre.returncode == 0 and "Updated" in rre.stdout and after["label"] == "Renamed"
          and after["benched_until"] == before["benched_until"] and after["last_error"] == before["last_error"]
          and after["priority"] == before["priority"] and after["turns_used"] == before["turns_used"],
          rre.stdout + json.dumps(after))

    mode = stat.S_IMODE(state.stat().st_mode)
    leftovers = [p.name for p in state_dir.iterdir() if p.name.endswith(".tmp")]
    check("accounts.json stays 0600 with no temp files left behind", mode == 0o600 and not leftovers,
          f"{oct(mode)} {leftovers}")

# ---------------------------------------------------------------- 2. Concurrent writers lose nothing

with tempfile.TemporaryDirectory(prefix="acct_conc_") as tmp:
    td = Path(tmp)
    state = td / "accounts.json"
    AccountPool(state, auth_root=td).add_slot("agy", "a1", home_dir=str(td / "h"))
    pool_a = AccountPool(state, auth_root=td)
    pool_b = AccountPool(state, auth_root=td)
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; from pathlib import Path; from harness_tree.accounts import AccountPool; "
         "p = AccountPool(Path(sys.argv[1])); [p.record_turn('agy', 'a1') for _ in range(40)]",
         str(state)],
        cwd=str(ROOT), env=clean_env(),
    )
    threads = [
        threading.Thread(target=lambda p=p: [p.record_turn("agy", "a1") for _ in range(60)])
        for p in (pool_a, pool_b)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    child.wait(timeout=60)
    total = disk_slots(state)["a1"]["turns_used"]
    check("two pools plus another process counting turns lose no update (160)", total == 160, str(total))

# ---------------------------------------------------------------- 3. Lock held elsewhere

with tempfile.TemporaryDirectory(prefix="acct_lock_") as tmp:
    td = Path(tmp)
    state = td / "accounts.json"
    pool = AccountPool(state, auth_root=td, lock_timeout_s=0.3)
    pool.add_slot("codex", "x1", home_dir=str(td / "x1"))
    holder = os.open(str(td / "accounts.json.lock"), os.O_RDWR)
    fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        try:
            pool.unbench_slot("codex", "x1")
            strict_raised = False
        except AccountStateError as exc:
            strict_raised = "held by another process" in str(exc)
        pool.record_turn("codex", "x1")
        turns = disk_slots(state)["x1"]["turns_used"]
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
    check("a stuck lock makes operator commands fail clearly, while turn bookkeeping still saves",
          strict_raised and turns == 1, f"raised={strict_raised} turns={turns}")

# ---------------------------------------------------------------- 4. Honest credential status

with tempfile.TemporaryDirectory(prefix="acct_creds_") as tmp:
    td = Path(tmp)
    state = td / "accounts.json"
    pool = AccountPool(state, auth_root=td, require_credentials=True)
    for sid in ("none", "token", "creds", "old", "accessonly", "garbage"):
        pool.add_slot("claude", sid)
    home = lambda p, s: td / p / s  # noqa: E731
    (home("claude", "token") / ".oauth-token").write_text("sk-ant-oat01-" + SECRET + "\n")
    write_claude(home("claude", "creds"), refresh_exp_ms=NOW_MS + 9 * 86400_000)
    write_claude(home("claude", "old"), refresh_exp_ms=NOW_MS - 1000)
    write_claude(home("claude", "accessonly"), refresh="", access_exp_ms=NOW_MS - 1000)
    (home("claude", "garbage") / ".credentials.json").write_text("{not json")
    pool.add_slot("claude", "apikey", api_key="sk-secret-api-key")

    for sid in ("empty", "chatgpt", "missing"):
        pool.add_slot("codex", sid)
    write_codex(home("codex", "empty"), {})
    write_codex(home("codex", "chatgpt"), {"tokens": {"refresh_token": SECRET, "access_token": "a"},
                                           "last_refresh": "2026-12-15T23:15:00Z"})
    for sid in ("nologin", "jetski", "unified"):
        pool.add_slot("agy", sid)
    (home("agy", "nologin") / ".gemini" / "config").mkdir(parents=True)
    write_agy(home("agy", "jetski"))
    write_agy(home("agy", "unified"), ".gemini/antigravity-cli/antigravity-oauth-token-unified")

    status = {(s["provider"], s["id"]): s for s in pool.list_slots()}
    expect = {
        ("claude", "none"): "no-credentials",
        ("claude", "token"): "ready",
        ("claude", "creds"): "ready",
        ("claude", "old"): "login-expired",
        ("claude", "accessonly"): "login-expired",
        ("claude", "garbage"): "bad-credentials",
        ("claude", "apikey"): "ready",
        ("codex", "empty"): "no-credentials",
        ("codex", "chatgpt"): "ready",
        ("codex", "missing"): "no-credentials",
        ("agy", "nologin"): "no-credentials",
        ("agy", "jetski"): "ready",
        ("agy", "unified"): "ready",
    }
    wrong = {k: status[k]["status"] for k, v in expect.items() if status[k]["status"] != v}
    check("status reads the real login files (ready / no-credentials / login-expired / bad-credentials)",
          not wrong, str(wrong))
    check("slots without a usable login are never selectable",
          all(status[k]["selectable"] == (v == "ready") for k, v in expect.items()),
          str({k: status[k]["selectable"] for k in expect}))
    check("status detail tells how to fix a missing login",
          "accounts login claude none" in status[("claude", "none")]["status_detail"]
          and status[("claude", "creds")]["credentials_expire_at"] > time.time(),
          status[("claude", "none")]["status_detail"])
    dumped = json.dumps(pool.list_slots())
    check("status output never contains token or key values",
          SECRET not in dumped and "sk-secret-api-key" not in dumped and "at-secret" not in dumped, "")

    picks = []
    excluded: set[str] = set()
    while True:
        s = pool.select_slot("claude", exclude_ids=excluded)
        if s is None:
            break
        picks.append(s.id)
        excluded.add(s.id)
    check("select_slot only hands out claude slots with a working login",
          sorted(picks) == ["apikey", "creds", "token"], str(picks))

    legacy = AccountPool(state, auth_root=td)
    leg = {(s["provider"], s["id"]): s for s in legacy.list_slots()}
    check("without require_credentials the status is still honest but selection is unchanged",
          leg[("claude", "none")]["status"] == "no-credentials" and leg[("claude", "none")]["selectable"]
          and legacy.select_slot("claude", exclude_ids={"apikey", "creds", "token", "old", "accessonly", "garbage"}).id == "none",
          str(leg[("claude", "none")]))
    proxy_state = inspect_credentials("claude", str(td / "nowhere"), cliproxy_url="http://127.0.0.1:8317")
    check("slots served through the API proxy count as logged in", proxy_state.ok and proxy_state.source == "proxy",
          str(proxy_state))

# ---------------------------------------------------------------- 5. Pinned resume keeps working

with tempfile.TemporaryDirectory(prefix="acct_pin_") as tmp:
    td = Path(tmp)
    pool = AccountPool(td / "accounts.json", auth_root=td, require_credentials=True)
    for sid, prio in (("p1", 10), ("p2", 20)):
        pool.add_slot("agy", sid, priority=prio)
        write_agy(td / "agy" / sid)
    pinned = pool.select_slot("agy", exclude_ids={"p1"})
    pool.bench_slot("agy", "p2", "429 RESOURCE_EXHAUSTED quota", cooldown_s=600)
    pinned_benched = pool.select_slot("agy", exclude_ids={"p1"})
    pool.unbench_slot("agy", "p2")
    (td / "agy" / "p2" / ".gemini" / "jetski-standalone-oauth-token").unlink()
    pinned_nologin = pool.select_slot("agy", exclude_ids={"p1"})
    check("pinned resume: the owning slot is returned while usable, None once benched or logged out",
          pinned is not None and pinned.id == "p2" and pinned_benched is None and pinned_nologin is None,
          f"{pinned} {pinned_benched} {pinned_nologin}")

# ---------------------------------------------------------------- 6. Bench kinds and backoffs

check("bench reasons are classified",
      classify_bench_reason('API Error: 529 {"type":"overloaded_error","message":"Overloaded"}') == "overload"
      and classify_bench_reason("HTTP 429 Too Many Requests") == "rate"
      and classify_bench_reason("You've hit your weekly limit · resets 11am (UTC)") == "quota"
      and classify_bench_reason("429 RESOURCE_EXHAUSTED: quota exceeded") == "quota"
      and classify_bench_reason("OAuth token has expired. Please obtain a new token") == "auth"
      and classify_bench_reason("refresh token was already used") == "auth"
      and classify_bench_reason("manual bench") == "other",
      "")

with tempfile.TemporaryDirectory(prefix="acct_bench_") as tmp:
    td = Path(tmp)
    pool = AccountPool(td / "accounts.json", auth_root=td)
    for sid in ("o", "r", "q", "m"):
        pool.add_slot("claude", sid)
    pool.bench_slot("claude", "o", "overloaded_error: Overloaded", cooldown_s=3600)
    pool.bench_slot("claude", "r", "429 Too Many Requests", cooldown_s=3600)
    pool.bench_slot("claude", "q", "Claude AI usage limit reached", cooldown_s=3600)
    now = time.time()
    d = disk_slots(td / "accounts.json")
    check("overload and plain 429 get short backoffs; quota keeps the full cooldown",
          d["o"]["benched_until"] - now <= 61 and d["r"]["benched_until"] - now <= 301
          and d["q"]["benched_until"] - now > 3500
          and (d["o"]["bench_kind"], d["r"]["bench_kind"], d["q"]["bench_kind"]) == ("overload", "rate", "quota"),
          json.dumps(d))
    pool.bench_slot("claude", "q", "overloaded_error", cooldown_s=3600)
    q = disk_slots(td / "accounts.json")["q"]
    check("a later short bench never shortens a longer one or replaces its reason",
          q["benched_until"] - time.time() > 3500 and q["bench_kind"] == "quota", json.dumps(q))
    pool.bench_slot("claude", "q", "operator says 10s", cooldown_s=10, kind="manual")
    q = disk_slots(td / "accounts.json")["q"]
    check("a manual bench sets exactly the given time", q["benched_until"] - time.time() <= 11, json.dumps(q))

# ---------------------------------------------------------------- 7. Rejected logins stay out until re-login

with tempfile.TemporaryDirectory(prefix="acct_auth_") as tmp:
    td = Path(tmp)
    pool = AccountPool(td / "accounts.json", auth_root=td, require_credentials=True)
    pool.add_slot("claude", "dead")
    write_claude(td / "claude" / "dead")
    pool.bench_slot("claude", "dead", "OAuth token has expired (401)", cooldown_s=0)
    time.sleep(0.01)
    st = pool.list_slots("claude")[0]
    still_out = pool.select_slot("claude") is None
    write_claude(td / "claude" / "dead", refresh=SECRET + "-new-login")
    back = pool.select_slot("claude")
    st2 = pool.list_slots("claude")[0]
    check("auth failure keeps the slot out (login-failed) until its login files change",
          st["status"] == "login-failed" and still_out and back is not None and st2["status"] == "ready",
          f"{st['status']} {still_out} {back} {st2['status']}")
    pool.bench_slot("claude", "dead", "authentication failed", cooldown_s=0)
    out_again = pool.select_slot("claude") is None
    pool.unbench_slot("claude", "dead")
    check("unbench clears a rejected-login mark", out_again and pool.select_slot("claude") is not None, "")
    pool.bench_slot("claude", "dead", "authentication failed", cooldown_s=0)
    pool.record_turn("claude", "dead")
    check("a successful turn clears the rejected-login mark and stale error",
          disk_slots(td / "accounts.json")["dead"]["auth_failed_cred"] == ""
          and disk_slots(td / "accounts.json")["dead"]["last_error"] == "", "")

    retry_pool = AccountPool(td / "accounts.json", auth_root=td, require_credentials=True, auth_retry_s=0.05)
    retry_pool.bench_slot("claude", "dead", "authentication failed", cooldown_s=0)
    blocked = retry_pool.select_slot("claude") is None
    time.sleep(0.1)
    st_retry = retry_pool.list_slots("claude")[0]
    check("a rejected login is retried once after the retry window, still shown as login-failed",
          blocked and retry_pool.select_slot("claude") is not None and st_retry["status"] == "login-failed"
          and st_retry["selectable"] and "retried" in st_retry["status_detail"], str(st_retry))

# ---------------------------------------------------------------- 8. Corrupt accounts.json

with tempfile.TemporaryDirectory(prefix="acct_corrupt_") as tmp:
    td = Path(tmp)
    cfg_path = make_cfg(td)
    state_dir = td / "state"
    state_dir.mkdir()
    state = state_dir / "accounts.json"
    state.write_text('{"version": 1, "slots": [ {"id": "c1", "provider": "claude"')
    pool = AccountPool(state, auth_root=state_dir)
    try:
        pool.list_slots()
        refused = False
    except AccountStateError as exc:
        refused = "corrupt-" in str(exc)
    try:
        pool.select_slot("claude")
        refused_select = False
    except ValueError:
        refused_select = True
    copies = sorted(state_dir.glob("accounts.json.corrupt-*"))
    check("an unreadable accounts.json at start is moved aside and the pool refuses to run empty",
          refused and refused_select and len(copies) == 1 and not state.exists(), str(copies))

    second = AccountPool(state, auth_root=state_dir)
    try:
        second.list_slots()
        second_refused = False
    except AccountStateError:
        second_refused = True
    rl = run_cli(cfg_path, "list")
    check("a restart also refuses while only the quarantined copy exists; the CLI says why",
          second_refused and rl.returncode == 1 and "quarantined" in rl.stderr, rl.stdout + rl.stderr)

    radd = run_cli(cfg_path, "add", "claude", "c1")
    recovered = [s["id"] for s in pool.list_slots()]
    check("re-adding a slot gives a valid file and the pool recovers", radd.returncode == 0 and recovered == ["c1"],
          radd.stdout + radd.stderr + str(recovered))

    pool.add_slot("claude", "c2", label="keep me")
    state.write_text("garbage {")
    after = sorted(s["id"] for s in pool.list_slots())
    on_disk = sorted(disk_slots(state))
    check("a running pool restores its last good copy when the file is corrupted under it",
          after == ["c1", "c2"] and on_disk == ["c1", "c2"]
          and len(list(state_dir.glob("accounts.json.corrupt-*"))) == 2, f"{after} {on_disk}")

    for bad in ('{"slots": 5}', '{"slots": [{"id": "z", "provider": "codex", "priority": "high"}]}'):
        with tempfile.TemporaryDirectory(prefix="acct_bad_") as tmp2:
            p2 = Path(tmp2) / "accounts.json"
            p2.write_text(bad)
            bad_pool = AccountPool(p2)
            check(f"structurally bad accounts.json is not loaded as empty: {bad[:30]}",
                  bool(bad_pool.load_error) and list(Path(tmp2).glob("accounts.json.corrupt-*")) != [],
                  bad_pool.load_error)

    with tempfile.TemporaryDirectory(prefix="acct_old_") as tmp2:
        p3 = Path(tmp2) / "accounts.json"
        p3.write_text(json.dumps([{"id": "legacy", "provider": "CODEX", "priority": "5", "benched_until": 0}]))
        old = AccountPool(p3).list_slots()
        check("older accounts.json formats still load", old and old[0]["id"] == "legacy" and old[0]["priority"] == 5,
              str(old))

# ---------------------------------------------------------------- 9. Older helper scripts keep working

with tempfile.TemporaryDirectory(prefix="acct_helper_") as tmp:
    td = Path(tmp)
    pool = AccountPool(td / "accounts.json", auth_root=td)
    pool.add_slot("claude", "h1")
    with pool._lock:
        pool._slots[("claude", "h1")].turns_used = 7
        pool._save_locked()
    check("the laptop helper's direct _slots/_save_locked pattern still persists",
          disk_slots(td / "accounts.json")["h1"]["turns_used"] == 7, "")

# ---------------------------------------------------------------- 10. CLI output, durations, login flow

check("bench durations parse", cli.parse_duration("2d") == 172800 and cli.parse_duration("90s") == 90
      and cli.parse_duration("15m") == 900 and cli.parse_duration("3600") == 3600
      and cli.parse_duration("forever") > 300 * 86400, "")
try:
    cli.parse_duration("soon")
    bad_dur = False
except Exception:
    bad_dur = True
check("bad durations are rejected", bad_dur, "")

with tempfile.TemporaryDirectory(prefix="acct_cliout_") as tmp:
    td = Path(tmp)
    fake = td / "fake-claude"
    fake.write_text(
        "#!/bin/sh\n"
        'mkdir -p "$CLAUDE_CONFIG_DIR"\n'
        "printf '{\"claudeAiOauth\":{\"accessToken\":\"a\",\"refreshToken\":\"fresh-login-token-xyz\"}}' "
        '> "$CLAUDE_CONFIG_DIR/.credentials.json"\n'
    )
    fake.chmod(0o755)
    cfg_path = make_cfg(td, cli_commands={"claude": str(fake)})
    state_dir = td / "state"
    run_cli(cfg_path, "add", "claude", "ok1")
    run_cli(cfg_path, "add", "claude", "nologin", "--api-base-url", "", "--label", "Spare")
    run_cli(cfg_path, "add", "claude", "keyslot", "--api-key", "sk-cli-secret-key")
    write_claude(state_dir / "claude" / "ok1")
    rb = run_cli(cfg_path, "bench", "claude", "keyslot", "--cooldown", "2h", "--reason", "weekly limit")
    out = run_cli(cfg_path, "list")
    js = run_cli(cfg_path, "list", "--json")
    recs = {r["id"]: r for r in json.loads(js.stdout)}
    check("accounts list shows real status per slot and a ready count",
          out.returncode == 0 and "no-credentials" in out.stdout and "benched 1h59m" in out.stdout
          and "ready" in out.stdout and "claude 1/3 ready" in out.stdout and "sk-cli-secret-key" not in out.stdout,
          out.stdout + out.stderr)
    check("accounts list --json carries the status fields",
          recs["nologin"]["status"] == "no-credentials" and recs["keyslot"]["status"] == "benched"
          and recs["keyslot"]["bench_kind"] == "manual" and recs["ok1"]["selectable"] is True
          and recs["keyslot"]["api_key"] == "***", js.stdout[:400])
    check("CLI bench accepts human durations", rb.returncode == 0 and 7000 < recs["keyslot"]["bench_remaining_s"] <= 7200,
          rb.stdout + rb.stderr)

    srv = AccountPool(state_dir / "accounts.json", auth_root=state_dir, require_credentials=True)
    write_claude(state_dir / "claude" / "nologin")
    srv.bench_slot("claude", "nologin", "authentication failed: invalid refresh token", cooldown_s=3600)
    rlog = run_cli(cfg_path, "login", "claude", "nologin")
    after = [s for s in srv.list_slots("claude") if s["id"] == "nologin"][0]
    check("login with a fresh login file clears an auth bench and reports ready",
          rlog.returncode == 0 and after["status"] == "ready" and "ready" in rlog.stdout,
          rlog.stdout + rlog.stderr + str(after))
    rmissing = run_cli(cfg_path, "login", "claude", "ghost")
    check("login for an unknown slot fails clearly", rmissing.returncode == 1 and "not found" in rmissing.stderr,
          rmissing.stderr)

    saved = cli._save_setup_token(str(td / "tok-home"), "sk-ant-oat01-abc")
    check("setup-token is stored 0600 as .oauth-token",
          saved.read_text().strip() == "sk-ant-oat01-abc" and stat.S_IMODE(saved.stat().st_mode) == 0o600, "")

    cfg = load_config(cfg_path)
    os.environ["HARNESS_TREE_REQUIRE_CREDENTIALS"] = "0"
    try:
        opted_out = cli._make_pool(cfg).require_credentials
    finally:
        os.environ.pop("HARNESS_TREE_REQUIRE_CREDENTIALS", None)
    check("server and CLI pools require a login before selecting a slot (env can opt out)",
          cli._make_pool(cfg).require_credentials and not opted_out, "")

# ---------------------------------------------------------------- 11. Runner integration

from harness_tree.config import HarnessConfig, StageConfig  # noqa: E402
from harness_tree.runner import stream_stage  # noqa: E402

with tempfile.TemporaryDirectory(prefix="acct_runner_") as tmp:
    td = Path(tmp)
    ws = td / "ws"
    ws.mkdir()
    fake = td / "claude"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os\n"
        "out = 'ran in ' + os.path.basename(os.environ.get('CLAUDE_CONFIG_DIR', ''))\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 's1'}), flush=True)\n"
        "print(json.dumps({'type': 'result', 'session_id': 's1', 'is_error': False, 'result': out}), flush=True)\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    rcfg = HarnessConfig(workspace_dir=ws, state_dir=td / "state", cli_commands={"claude": str(fake)})
    rpool = AccountPool(rcfg.state_dir / "accounts.json", auth_root=rcfg.state_dir, require_credentials=True)
    rpool.add_slot("claude", "nolog", priority=1)
    rpool.add_slot("claude", "good", priority=10)
    write_claude(rcfg.state_dir / "claude" / "good")
    stage = StageConfig(name="Reviewer", provider="claude", model="opus", mode="review")
    meta: dict = {}
    text = "".join(d.content for d in stream_stage(rcfg, rpool, stage, "hi", ws, meta=meta))
    check("the runner skips a slot without a login and runs on the logged-in one",
          meta.get("slot_id") == "good" and "ran in good" in text, f"{meta} {text!r}")

    (rcfg.state_dir / "accounts.json").write_text("{broken")
    broken_pool = AccountPool(rcfg.state_dir / "accounts.json", auth_root=rcfg.state_dir, require_credentials=True)
    try:
        list(stream_stage(rcfg, broken_pool, stage, "hi", ws))
        runner_err = ""
    except ValueError as exc:  # the pipeline turns ValueError into one clean error line
        runner_err = str(exc)
    check("with an unreadable accounts.json the stage stops with one clear error instead of running unisolated",
          "accounts.json" in runner_err and "corrupt-" in runner_err, runner_err)

# ---------------------------------------------------------------- 12. No CLI outlives the server

own = subprocess.Popen(["sleep", "30"], start_new_session=True)
plain = subprocess.Popen(["sleep", "30"])
time.sleep(0.2)
left = cli._terminate_child_sessions(grace_s=3.0)
own_gone = own.wait(timeout=5) is not None
plain_alive = plain.poll() is None
plain.send_signal(signal.SIGKILL)
plain.wait()
check("shutdown kills CLI process groups the server started, and nothing else",
      own_gone and plain_alive and left == 0, f"left={left} own_rc={own.returncode} plain_alive={plain_alive}")

# ---------------------------------------------------------------- Report

failed = [r for r in results if not r[1]]
for name, ok, detail in results:
    if not ok:
        print(f"FAIL  {name}  {detail}")
print(f"\n{len(results) - len(failed)}/{len(results)} account-pool checks passed.")
sys.exit(1 if failed else 0)
