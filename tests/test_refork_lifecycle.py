#!/usr/bin/env python3
"""Rebuild after a land conflict: lifecycle and crash safety (round-2 findings).

Covers the session refork_state machine (backup sha, "applying" -> "applied", roll forward /
roll back / stuck at the next attach, every rollback checked), rebuild-round stages under a
RUNNING turn record (restart undo, `continue` resumes them), the review-shape rule (in-turn
resolve only for exactly one single-branch review stage), 'rebuilt_empty', ignored files the
rebuilt tree holds, the 'already on base' turn record, hook placement (the attach-time rebuild
only before writing stages, never for gate answers, read-only turns or a resumed REVIEWED
commit) and the routing / notes of a pending rebuild (`continue`, `status`, retries, gate).
Round 3: a round's write-guard blockers outlive it (failure and hard kill), a graceful restart
during a round is resumable, Stop during a round's Executor or Reviewer undoes its edits, a hard
kill in an 'already on base' rebuild, ignored rebuilt files land only as a Reviewer saw them (its
own edits included, also after a test gate, a failed test-fix round or a restart before the
commit), a round cut by a deploy before any stage started is not recorded interrupted, and a late
superseded 'landed' answer clears the rebuild state.

Real git everywhere (bare origin, the harness's shared clone, chat worktrees), fake CLIs and a
fake host lander that answers per the lander -> harness contract (reason / base_sha /
from_sha / refreshed on conflicts). Nothing outside temporary directories is touched.

Run: ``python3 tests/test_refork_lifecycle.py``.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness_tree import landing  # noqa: E402
from harness_tree.accounts import AccountPool  # noqa: E402
from harness_tree.config import HarnessConfig, StageConfig  # noqa: E402
from harness_tree.pipeline import (  # noqa: E402
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_REVIEWED,
    TURN_RUNNING,
    HarnessOrchestrator,
    SessionStore,
    _chat_slug,
)

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {detail}"), flush=True)


def _g(cwd: Path, *args: str, input_text: str | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    full_env = dict(os.environ)
    full_env["GIT_TERMINAL_PROMPT"] = "0"
    if env:
        full_env.update(env)
    try:
        return subprocess.run(
            ["git", "-c", "commit.gpgsign=false", *args],
            cwd=str(cwd),
            input=input_text,
            capture_output=True,
            text=True,
            check=False,
            env=full_env,
        )
    except (FileNotFoundError, NotADirectoryError) as exc:
        return subprocess.CompletedProcess(["git", *args], 127, "", str(exc))


_LANDER_ID = {
    "GIT_AUTHOR_NAME": "Fake Lander",
    "GIT_AUTHOR_EMAIL": "lander@example.com",
    "GIT_COMMITTER_NAME": "Fake Lander",
    "GIT_COMMITTER_EMAIL": "lander@example.com",
}


sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_lander import ContractLander  # noqa: E402


class _ContractLander(ContractLander):
    """The host lander stand-in (tests/fake_lander.py: the real lander's decisions and result
    fields), plus ``force[session]``: content conflicts to answer for that chat's next PASS
    requests (on today's base, with the contract's reason/base_sha/from_sha/refreshed), and
    ``hold[session]``: how many of that chat's requests to answer before one is held until
    ``release`` is set (a lander slower than ``land_wait_s``)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.force: dict[str, int] = {}
        self.hold: dict[str, int] = {}
        self.release = threading.Event()

    def _process(self, req: dict) -> dict:
        left = self.hold.get(req["session"])
        if left is not None:
            if left <= 0:
                del self.hold[req["session"]]
                self.release.wait(60)
            else:
                self.hold[req["session"]] = left - 1
        if req["mode"] == "auto" and req["verdict"] == "PASS" and self.force.get(req["session"], 0) > 0:
            self.force[req["session"]] -= 1
            return self.merge_conflict(req, "forced conflict")
        return super()._process(req)


class _Killed(BaseException):
    """A hard kill (SIGKILL / OOM) at an exact point: unwinds without running `except Exception`."""


def _turn(orch: HarnessOrchestrator, model: str, session: str, text: str, *, history: list[str] | None = None,
          chat_role: str = "", cancel: threading.Event | None = None) -> tuple[str, str, list[str], bool]:
    """One request; ``history`` = earlier user messages (each followed by an assistant reply);
    ``cancel`` = the request's cancel event (Stop, or a graceful shutdown's)."""
    messages: list[dict] = []
    for old in history or []:
        messages.append({"role": "user", "content": old})
        messages.append({"role": "assistant", "content": "ok"})
    messages.append({"role": "user", "content": text})
    reasoning: list[str] = []
    content: list[str] = []
    errors: list[str] = []
    killed = False
    try:
        for delta in orch.run_stream(model, messages, session_id=session, chat_role=chat_role, cancel_event=cancel):
            if delta.reasoning:
                reasoning.append(delta.reasoning)
            if delta.content:
                content.append(delta.content)
            if delta.is_error:
                errors.append(delta.error_text)
    except _Killed:
        killed = True
    return "".join(reasoning), "".join(content), errors, killed


@contextlib.contextmanager
def _patched(obj, name: str, replacement):
    old = getattr(obj, name)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _is_tree(cwd: Path, sha: str) -> bool:
    return bool(sha) and _g(cwd, "cat-file", "-t", sha).stdout.strip() == "tree"


with tempfile.TemporaryDirectory(prefix="htree_rfl_") as td:
    td_p = Path(td)
    origin = td_p / "origin.git"
    _g(td_p, "init", "--quiet", "--bare", "-b", "v3.3", str(origin))
    seed = td_p / "seed"
    _g(td_p, "clone", "--quiet", str(origin), str(seed))
    for n in range(1, 16):
        (seed / f"f{n}.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    _g(seed, "add", "-A")
    _g(seed, "commit", "--quiet", "-m", "init", env=_LANDER_ID)
    _g(seed, "push", "--quiet", "origin", "HEAD:refs/heads/v3.3")
    dev = td_p / "dev"
    dev.mkdir()
    main_repo = dev / "v3"
    _g(td_p, "clone", "--quiet", "-b", "v3.3", str(origin), str(main_repo))

    def _base_push(files: dict[str, str], msg: str) -> str:
        """A hand push to v3.3 (the shared repo's origin/v3.3 stays stale until the lander fetches)."""
        _g(seed, "fetch", "--quiet", "origin")
        _g(seed, "reset", "--quiet", "--hard", "origin/v3.3")
        for path, data in files.items():
            target = seed / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(data, encoding="utf-8")
        _g(seed, "add", "-A")
        _g(seed, "commit", "--quiet", "-m", msg, env=_LANDER_ID)
        _g(seed, "push", "--quiet", "origin", "HEAD:refs/heads/v3.3")
        return _g(seed, "rev-parse", "HEAD").stdout.strip()

    def _two(n: int, line: str) -> dict[str, str]:
        return {f"f{n}.txt": f"one\n{line}\nthree\n"}

    bins = td_p / "bin"
    bins.mkdir()
    plan_log = td_p / "plan.jsonl"
    exec_log = td_p / "exec.jsonl"
    gate_log = td_p / "gate.jsonl"
    rev_log = td_p / "rev.jsonl"
    gate_mode = td_p / "gate_mode"
    gate_mode.write_text("forward", encoding="utf-8")
    (bins / "codex").write_text(
        "#!/usr/bin/env python3\n"
        "import json, subprocess, sys\n"
        "from pathlib import Path\n"
        "head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()\n"
        f"with open({str(plan_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'head': head, 'cwd': str(Path.cwd()), 'prompt': sys.argv[-1]}) + '\\n')\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'rfl-plan'}), flush=True)\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': 'Plan: do it.'}}), flush=True)\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 5, 'output_tokens': 5}}), flush=True)\n",
        encoding="utf-8",
    )
    (bins / "agy").write_text(
        "#!/usr/bin/env python3\n"
        "import json, re, subprocess, sys\n"
        "from pathlib import Path\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "def emit(text, cid):\n"
        "    print(json.dumps({'event': 'init', 'init': {'conversation_id': cid}}), flush=True)\n"
        "    print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'text_delta': text}}), flush=True)\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'conversation_id': cid}}), flush=True)\n"
        "if '--mode' in sys.argv:\n"
        f"    with open({str(gate_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "        fh.write(json.dumps({'prompt': prompt}) + '\\n')\n"
        f"    mode = Path({str(gate_mode)!r}).read_text(encoding='utf-8').strip()\n"
        "    emit('[FORWARD_TO_TREE]' if mode == 'forward' else 'Gate answer.', 'rfl-gate')\n"
        "    sys.exit(0)\n"
        "req = prompt.split('User Request:')[-1]\n"
        f"with open({str(exec_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'prompt': prompt, 'cwd': str(Path.cwd())}) + '\\n')\n"
        "keep_base = 'KEEP_BASE' in req\n"
        "def resolve(path):\n"
        "    out, mode = [], 'keep'\n"
        "    for line in path.read_text(encoding='utf-8').split('\\n'):\n"
        "        if line.startswith('<<<<<<<'):\n"
        "            mode = 'ours'; continue\n"
        "        if line.startswith('|||||||'):\n"
        "            mode = 'base'; continue\n"
        "        if line.startswith('=======') and mode in ('ours', 'base'):\n"
        "            mode = 'theirs'; continue\n"
        "        if line.startswith('>>>>>>>'):\n"
        "            mode = 'keep'; continue\n"
        "        if mode == 'base' or (keep_base and mode == 'theirs'):\n"
        "            continue\n"
        "        out.append(line)\n"
        "    path.write_text('\\n'.join(out), encoding='utf-8')\n"
        "fixed = []\n"
        "for f in subprocess.run(['git', 'ls-files'], capture_output=True, text=True).stdout.split():\n"
        "    p = Path(f)\n"
        "    try:\n"
        "        text = p.read_text(encoding='utf-8')\n"
        "    except (OSError, UnicodeDecodeError):\n"
        "        continue\n"
        "    if '\\n<<<<<<<' in '\\n' + text:\n"
        "        resolve(p)\n"
        "        fixed.append(f)\n"
        "for sw in re.finditer(r'SWAP=([\\w.]+):([\\w-]+):([\\w-]+)', req):\n"
        "    p = Path(sw.group(1))\n"
        "    lines = p.read_text(encoding='utf-8').split('\\n')\n"
        "    p.write_text('\\n'.join(sw.group(3) if l == sw.group(2) else l for l in lines), encoding='utf-8')\n"
        "for m in re.finditer(r'FEATURE=(\\w+)', req):\n"
        "    Path(m.group(1) + '.txt').write_text(m.group(1) + '\\n', encoding='utf-8')\n"
        "for m in re.finditer(r'IGN=(\\w+)/(\\w+)', req):\n"
        "    Path(m.group(1)).mkdir(exist_ok=True)\n"
        "    Path(m.group(1), m.group(2) + '.txt').write_text('ign ' + m.group(2) + '\\n', encoding='utf-8')\n"
        "for m in re.finditer(r'LOG=(\\w+)', req):\n"
        "    Path('logs').mkdir(exist_ok=True)\n"
        "    Path('logs', m.group(1) + '.txt').write_text('log ' + m.group(1) + '\\n', encoding='utf-8')\n"
        "if 'DETACH' in req and fixed:\n"
        "    keep = {f: Path(f).read_text(encoding='utf-8') for f in fixed}\n"
        "    subprocess.run(['git', '-c', 'advice.detachedHead=false', 'checkout', '-q', '-f', '--detach', 'HEAD~1'])\n"
        "    for f, t in keep.items():\n"
        "        Path(f).write_text(t, encoding='utf-8')\n"
        "emit('Executed.', 'rfl-exec')\n",
        encoding="utf-8",
    )
    # Reviewer: PASS (FAIL when told another branch was checked out); REVEDIT=<dir>/<name> in the
    # request appends a line to <dir>/<name>.txt (the Reviewer's own edit of that file).
    (bins / "claude").write_text(
        "#!/usr/bin/env python3\n"
        "import json, re, sys\n"
        "from pathlib import Path\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        f"with open({str(rev_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'prompt': prompt}) + '\\n')\n"
        "for m in re.finditer(r'REVEDIT=(\\w+)/(\\w+)', prompt.split('User Request:')[-1]):\n"
        "    p = Path(m.group(1), m.group(2) + '.txt')\n"
        "    if p.is_file():\n"
        "        p.write_text(p.read_text(encoding='utf-8') + 'reviewed\\n', encoding='utf-8')\n"
        "out = 'Reviewed.\\nHARNESS_REVIEW: PASS'\n"
        "if 'switched the chat worktree' in prompt:\n"
        "    out = 'Another branch was checked out.\\nHARNESS_REVIEW: FAIL — foreign checkout'\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 'rfl-rev'}), flush=True)\n"
        "print(json.dumps({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': out}}}), flush=True)\n"
        "print(json.dumps({'type': 'result', 'session_id': 'rfl-rev', 'is_error': False, 'result': out}), flush=True)\n",
        encoding="utf-8",
    )
    for fake in bins.iterdir():
        fake.chmod(0o755)

    gate = StageConfig(name="Front Door", provider="agy", model="gemini-4-neon-xhigh", effort="xhigh", mode="gate", sandbox="read-only")
    planner = StageConfig(name="Planner", provider="codex", model="gpt-6.3-astra", effort="xhigh", mode="plan", sandbox="read-only")
    executor = StageConfig(name="Executor", provider="agy", model="gemini-4-neon-xhigh", effort="xhigh", mode="exec", sandbox="workspace-write")
    reviewer = StageConfig(name="Reviewer", provider="claude", model="opus", effort="max", mode="review", sandbox="workspace-write")
    security = StageConfig(name="Security Reviewer", provider="claude", model="opus", effort="max", mode="review", sandbox="workspace-write")
    cfg = HarnessConfig(
        readonly_sandbox="off",
        workspace_dir=main_repo,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="auto",
        land_wait_s=30.0,
        cli_commands={name: str(bins / name) for name in ("codex", "agy", "claude")},
        pipelines={
            "tree": [planner, executor, reviewer],
            "gtree": [gate, planner, executor, reviewer],
            "two-rev": [gate, planner, executor, reviewer, security],
            "ro-tree": [planner],
        },
        single_models={
            "ro": StageConfig(name="Read only", provider="codex", model="gpt-6.3-astra", effort="low", mode="plan", sandbox="read-only"),
            "solo": StageConfig(name="Solo", provider="agy", model="gemini-4-neon-xhigh", effort="xhigh", mode="exec", sandbox="workspace-write"),
        },
    )

    def _new_orch() -> HarnessOrchestrator:
        """A fresh harness process on the same state (a restart)."""
        return HarnessOrchestrator(
            cfg,
            AccountPool(cfg.state_dir / "accounts.json", auth_root=cfg.state_dir / "auth"),
            SessionStore(cfg.sessions_state_path),
        )

    orch = _new_orch()
    wt_root = cfg.resolved_worktree_root
    lander = _ContractLander(cfg.land_queue_dir, main_repo, td_p / "land-tmp").start()

    def _wt(sid: str) -> Path:
        return wt_root / _chat_slug(sid)

    def _reqs(sid: str) -> list[dict]:
        return [req for req in lander.seen if req.get("session") == _chat_slug(sid)]

    def _origin(path: str) -> str:
        return _g(origin, "show", f"v3.3:{path}").stdout

    def _lines(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _head(sid: str) -> str:
        return _g(_wt(sid), "rev-parse", "HEAD").stdout.strip()

    def _conflicted(sid: str, n: int, extra: str = "", *, rounds: int = 0, model: str = "tree", chat_role: str = "") -> tuple[str, str]:
        """Chat ``sid`` commits a change to f<n>.txt line two that conflicts with a base push;
        the lander answers 'conflict'. ``rounds`` = refork_rounds for that turn. Returns
        (chat head, base sha)."""
        tip = _base_push(_two(n, f"base-two-{n}"), f"base: f{n}")
        old = cfg.refork_rounds
        cfg.refork_rounds = rounds
        try:
            _r, c, e, _k = _turn(orch, model, sid, f"SWAP=f{n}.txt:two:chat-two FEATURE={sid.replace('-', '_')} {extra}", chat_role=chat_role)
        finally:
            cfg.refork_rounds = old
        assert "⚠ Conflict with v3.3" in c or "Rebuilt" in c, c[-800:] + repr(e)
        return _reqs(sid)[0]["head_sha"] if _reqs(sid) else "", tip

    def _session(sid: str) -> dict:
        return orch.sessions.get(sid)

    def _record(sid: str) -> dict:
        return orch.turn_states.load(sid)

    def _both_sides(n: int) -> bool:
        return _origin(f"f{n}.txt") == f"one\nbase-two-{n}\nchat-two\nthree\n"

    try:
        # ------------------------------------------------------------ 1. roll forward after a kill mid-apply
        real_restore = landing.restore_worktree_state

        def _kill_on_tree(worktree, sha):
            if _is_tree(worktree, sha) and Path(worktree) == _wt("c1"):
                raise _Killed()
            return real_restore(worktree, sha)

        tip1 = _base_push(_two(1, "base-two-1"), "base: f1")
        with _patched(landing, "restore_worktree_state", _kill_on_tree):
            r1, c1, e1, k1 = _turn(orch, "tree", "c1", "SWAP=f1.txt:two:chat-two FEATURE=c1")
        s1 = _session("c1")
        head1 = _reqs("c1")[0]["head_sha"] if _reqs("c1") else ""
        check(
            "1a. a kill between the reset onto the base and the restore leaves refork_state 'applying' "
            "with the backup sha recorded and HEAD on the base",
            k1 and s1.get("refork_state") == "applying" and s1.get("refork_backup_sha") == head1 and head1
            and s1.get("refork_tip") == tip1 and _head("c1") == tip1
            and _g(main_repo, "rev-parse", s1.get("refork_backup", "-")).stdout.strip() == head1,
            repr({k: s1.get(k) for k in ("refork_state", "refork_tip", "refork_backup_sha", "last_land_status")}) + c1[-400:],
        )
        orch = _new_orch()
        r1b, c1b, e1b, _ = _turn(orch, "tree", "c1", "FEATURE=c1b")
        s1b = _session("c1")
        check(
            "1b. the next attach rolls the rebuild forward first; the turn resolves it and both sides land",
            "Finishing the rebuild of hermes/c1" in r1b and "✓ Landed on v3.3" in c1b and _both_sides(1)
            and _origin("c1.txt") == "c1\n" and _origin("c1b.txt") == "c1b\n" and "<<<<<<<" not in _origin("f1.txt")
            and s1b.get("last_land_status") == "landed" and not s1b.get("refork_tip"),
            r1b[-300:] + c1b[-500:] + repr(e1b) + repr(_origin("f1.txt"))
            + repr({k: s1b.get(k) for k in ("last_land_status", "refork_state", "refork_tip")})
            + repr((_origin("c1.txt"), _origin("c1b.txt"))),
        )

        check(
            "1c. landing clears the whole rebuild state (refork_state and refork_last too)",
            not any(s1b.get(k) for k in ("refork_state", "refork_head", "refork_last", "refork_backup_sha")),
            repr({k: s1b.get(k) for k in ("refork_state", "refork_last")}),
        )

        # ------------------------------------------------------------ 2. roll back after a kill before the reset
        head2, tip2 = _conflicted("c2", 2)
        real_reset = landing.reset_worktree

        def _kill_on_reset(worktree, target):
            if Path(worktree) == _wt("c2") and target == tip2:
                raise _Killed()
            return real_reset(worktree, target)

        with _patched(landing, "reset_worktree", _kill_on_reset):
            _r2, c2, _e2, k2 = _turn(orch, "tree", "c2", "FEATURE=c2b")
        s2 = _session("c2")
        check(
            "2a. a kill before the reset: refork_state 'applying' while HEAD is still the chat's head",
            k2 and s2.get("refork_state") == "applying" and _head("c2") == head2 and s2.get("last_land_status") == "conflict",
            repr({k: s2.get(k) for k in ("refork_state", "last_land_status")}),
        )
        orch = _new_orch()
        r2b, c2b, e2b, _ = _turn(orch, "tree", "c2", "FEATURE=c2c")
        check(
            "2b. the next attach rolls it back (checked), then the turn rebuilds normally and lands",
            "Undid a rebuild of hermes/c2" in r2b and "↻ Rebuilt hermes/c2" in c2b and "✓ Landed on v3.3" in c2b
            and _both_sides(2) and _origin("c2.txt") == "c2\n" and _origin("c2c.txt") == "c2c\n",
            r2b[-400:] + c2b[-800:] + repr(e2b),
        )

        # ------------------------------------------------------------ 3. stuck: HEAD is neither head nor base
        head3, tip3 = _conflicted("c3", 3)

        def _kill_on_reset3(worktree, target):
            if Path(worktree) == _wt("c3") and target == tip3:
                raise _Killed()
            return real_reset(worktree, target)

        with _patched(landing, "reset_worktree", _kill_on_reset3):
            _turn(orch, "tree", "c3", "FEATURE=c3b")
        fork3 = _reqs("c3")[0]["fork_sha"]
        _g(_wt("c3"), "reset", "--quiet", "--hard", fork3)  # someone moved the branch meanwhile
        orch = _new_orch()
        plans_before = len(_lines(plan_log))
        r3, c3, e3, _ = _turn(orch, "tree", "c3", "FEATURE=c3c")
        s3 = _session("c3")
        check(
            "3a. HEAD neither the old head nor the base: nothing runs, the user gets the backup commit sha",
            "was left mid-rebuild" in c3 and head3 in c3 and len(_lines(plan_log)) == plans_before
            and s3.get("refork_state") == "applying" and len(_reqs("c3")) == 1 and _head("c3") == fork3,
            c3[-600:] + repr(e3),
        )
        # A reviewed-but-uncommitted turn must not be committed onto that branch either.
        rec3 = _record("c3")
        rec3.update(status=TURN_REVIEWED, review_line="HARNESS_REVIEW: PASS", wrote=True, turn_wrote=True,
                    exec_ran=True, land_head="", land_queued=False, final_text="")
        orch.turn_states.save("c3", rec3)
        (_wt("c3") / "rev3.txt").write_text("reviewed\n", encoding="utf-8")
        r3r, c3r, e3r, _ = _turn(orch, "tree", "c3", "continue", history=["FEATURE=c3c"])
        check(
            "3c. resuming a reviewed turn on that branch commits nothing either",
            "was left mid-rebuild" in (c3r + " ".join(e3r)) and _head("c3") == fork3 and len(_reqs("c3")) == 1
            and _g(_wt("c3"), "status", "--porcelain").stdout.strip() == "?? rev3.txt",
            c3r[-500:] + repr(e3r) + repr(_g(_wt("c3"), "log", "--oneline", "-3").stdout),
        )
        (_wt("c3") / "rev3.txt").unlink()
        _g(_wt("c3"), "reset", "--quiet", "--hard", head3)  # the user follows the message
        r3b, c3b, e3b, _ = _turn(orch, "tree", "c3", "FEATURE=c3d")
        check(
            "3b. after the user puts the backup back, the rebuild is undone, redone and lands",
            "Undid a rebuild of hermes/c3" in r3b and "✓ Landed on v3.3" in c3b and _both_sides(3) and _origin("c3d.txt") == "c3d\n",
            c3b[-600:] + repr(e3b),
        )

        # ------------------------------------------------------------ 4. failed restore + failed rollback (checked)
        tip4 = _base_push(_two(4, "base-two-4"), "base: f4")
        holder: dict[str, str] = {}

        def _fail_restore(worktree, sha):
            if _is_tree(worktree, sha) and Path(worktree) == _wt("c4"):
                return False, "restore boom"
            return real_restore(worktree, sha)

        def _fail_back(worktree, target):
            if Path(worktree) == _wt("c4") and target != tip4 and _reqs("c4") and target == _reqs("c4")[0]["head_sha"]:
                holder["tried"] = target
                return False, "rollback boom"
            return real_reset(worktree, target)

        with _patched(landing, "restore_worktree_state", _fail_restore), _patched(landing, "reset_worktree", _fail_back):
            _r4, c4, e4, _ = _turn(orch, "tree", "c4", "SWAP=f4.txt:two:chat-two FEATURE=c4")
        s4 = _session("c4")
        head4 = _reqs("c4")[0]["head_sha"]
        check(
            "4a. a failed restore whose rollback also fails is not taken for success: state stays "
            "'applying', the user is told and given the backup sha",
            holder.get("tried") == head4 and "could not put it back" in c4 and head4 in c4
            and s4.get("refork_state") == "applying" and _head("c4") == tip4 and len(_reqs("c4")) == 1,
            c4[-700:] + repr({k: s4.get(k) for k in ("refork_state", "last_land_status")}),
        )
        r4b, c4b, e4b, _ = _turn(orch, "tree", "c4", "FEATURE=c4b")
        check(
            "4b. the next attach finishes that rebuild (HEAD is on the base) and the work lands",
            "Finishing the rebuild of hermes/c4" in r4b and "✓ Landed on v3.3" in c4b and _both_sides(4)
            and _origin("c4.txt") == "c4\n" and _origin("c4b.txt") == "c4b\n",
            c4b[-700:] + repr(e4b),
        )

        head15, tip15 = _conflicted("c15", 14)

        def _fail_restore15(worktree, sha):
            if _is_tree(worktree, sha) and Path(worktree) == _wt("c15"):
                return False, "restore boom"
            return real_restore(worktree, sha)

        def _fail_back15(worktree, target):
            if Path(worktree) == _wt("c15") and target == head15:
                return False, "rollback boom"
            return real_reset(worktree, target)

        plans_before = len(_lines(plan_log))
        execs_before = len(_lines(exec_log))
        with _patched(landing, "restore_worktree_state", _fail_restore15), _patched(landing, "reset_worktree", _fail_back15):
            _r15, c15, e15, _ = _turn(orch, "tree", "c15", "FEATURE=c15b")
        check(
            "4c. the same failure in the pre-write rebuild stops the turn: no stage runs on that branch",
            "could not put it back" in c15 and head15 in c15 and len(_lines(plan_log)) == plans_before
            and len(_lines(exec_log)) == execs_before and _session("c15").get("refork_state") == "applying"
            and _head("c15") == tip15,
            c15[-600:] + repr(e15),
        )
        _r15b, c15b, _e15b, _ = _turn(orch, "tree", "c15", "FEATURE=c15c")
        check("4d. the next attach finishes it and the work lands", "✓ Landed on v3.3" in c15b and _both_sides(14), c15b[-500:])

        # ------------------------------------------------------------ 5. failed restore, rollback works
        _base_push(_two(5, "base-two-5"), "base: f5")

        def _fail_restore5(worktree, sha):
            if _is_tree(worktree, sha) and Path(worktree) == _wt("c5"):
                return False, "restore boom"
            return real_restore(worktree, sha)

        with _patched(landing, "restore_worktree_state", _fail_restore5):
            _r5, c5, _e5, _ = _turn(orch, "tree", "c5", "SWAP=f5.txt:two:chat-two FEATURE=c5")
        s5 = _session("c5")
        head5 = _reqs("c5")[0]["head_sha"]
        check(
            "5a. a failed restore is rolled back to the chat's head and the rebuild state cleared",
            "the branch is back at" in c5 and _head("c5") == head5 and not s5.get("refork_state")
            and s5.get("last_land_status") == "conflict",
            c5[-500:] + repr({k: s5.get(k) for k in ("refork_state", "last_land_status")}),
        )
        _r5b, c5b, _e5b, _ = _turn(orch, "tree", "c5", "FEATURE=c5b")
        check("5b. the next writing turn rebuilds and lands", "✓ Landed on v3.3" in c5b and _both_sides(5), c5b[-500:])

        # ------------------------------------------------------------ 6. round stages under RUNNING records; kill mid-resolve
        _base_push(_two(6, "base-two-6"), "base: f6")
        seen6: dict[str, object] = {}
        real_attempts = HarnessOrchestrator._run_stage_attempts

        def _attempts6(self, stage, **kw):
            rec = self.turn_states.load("c6")
            if str(rec.get("stage_name") or "").startswith("Rebuild on") and stage.mode == "exec" and "rec" not in seen6:
                seen6["rec"] = dict(rec)
                seen6["status"] = self._status_reply("c6")
                (_wt("c6") / "half.txt").write_text("half-written resolution\n", encoding="utf-8")
                seen6["file"] = self.turn_states.path_for("c6").read_text(encoding="utf-8")
                raise _Killed()
            return (yield from real_attempts(self, stage, **kw))

        orch._run_stage_attempts = types.MethodType(_attempts6, orch)
        _r6, c6, _e6, k6 = _turn(orch, "tree", "c6", "SWAP=f6.txt:two:chat-two FEATURE=c6")
        rec6 = seen6.get("rec") or {}
        if "file" in seen6:
            # A real SIGKILL never runs `finally`: the record stays as it was at the kill.
            orch.turn_states.path_for("c6").write_text(str(seen6["file"]), encoding="utf-8")
        check(
            "6a. the resolve Executor of a rebuild round runs under a RUNNING record (stage name, "
            "pre-stage snapshot, the Executor's pipeline index) and `status` says so",
            k6 and rec6.get("status") == TURN_RUNNING and rec6.get("stage_name") == "Rebuild on v3.3 · Executor"
            and bool(rec6.get("snapshot")) and rec6.get("next_idx") == 1 and rec6.get("wrote") is True
            and rec6.get("review_line") == "" and "⏳ Working" in str(seen6.get("status")),
            repr({k: rec6.get(k) for k in ("status", "stage_name", "snapshot", "next_idx", "wrote")}) + repr(seen6.get("status")),
        )
        orch = _new_orch()
        check(
            "6b. after the restart that record is interrupted (resumable)",
            orch.turn_states.load("c6").get("status") == TURN_INTERRUPTED,
            repr(orch.turn_states.load("c6").get("status")),
        )
        r6c, c6c, e6c, _ = _turn(orch, "tree", "c6", "continue", history=["SWAP=f6.txt:two:chat-two FEATURE=c6"])
        check(
            "6c. `continue` undoes the half-written resolve edits and resumes at the Executor: it lands, "
            "without the half-written file",
            "Undid the unfinished edits of interrupted Rebuild on v3.3 · Executor" in r6c and "✓ Landed on v3.3" in c6c
            and _both_sides(6) and _origin("c6.txt") == "c6\n" and _origin("half.txt") == ""
            and not (_wt("c6") / "half.txt").exists(),
            r6c[-500:] + c6c[-600:] + repr(e6c),
        )

        # normal round: the record is DONE again afterwards
        _base_push(_two(7, "base-two-7"), "base: f7")
        _r7, c7, _e7, _ = _turn(orch, "tree", "c7", "SWAP=f7.txt:two:chat-two FEATURE=c7")
        rec7 = _record("c7")
        check(
            "6d. a finished rebuild round leaves the turn record DONE, and the rebuild message gives the "
            "full backup commit sha",
            "✓ Landed on v3.3" in c7 and rec7.get("status") == TURN_DONE and _reqs("c7")[0]["head_sha"] in c7
            and _both_sides(7),
            c7[-500:] + repr(rec7.get("status")),
        )

        # ------------------------------------------------------------ 7. resumed REVIEWED commit never rebuilds
        head8, _tip8 = _conflicted("c8", 8)
        rec8 = _record("c8")
        rec8.update(status=TURN_REVIEWED, review_line="HARNESS_REVIEW: PASS", wrote=True, turn_wrote=True,
                    exec_ran=True, land_head="", land_queued=False, final_text="")
        orch.turn_states.save("c8", rec8)
        n8 = len(_reqs("c8"))
        r8, c8, e8, _ = _turn(orch, "tree", "c8", "continue", history=["SWAP=f8.txt:two:chat-two FEATURE=c8"])
        check(
            "7a. resuming a REVIEWED turn only commits its reviewed work: no rebuild in that turn",
            "Rebuilt" not in (r8 + c8) and _head("c8") == head8 and len(_reqs("c8")) == n8
            and _session("c8").get("last_land_status") == "conflict" and not _session("c8").get("refork_state"),
            r8[-400:] + c8[-400:] + repr(e8),
        )
        _r8b, c8b, _e8b, _ = _turn(orch, "tree", "c8", "FEATURE=c8b")
        check("7b. the next writing turn rebuilds and lands", "↻ Rebuilt hermes/c8" in c8b and "✓ Landed on v3.3" in c8b and _both_sides(8), c8b[-500:])

        # ------------------------------------------------------------ 8. hook placement
        head9, tip9 = _conflicted("c9", 9, model="gtree", chat_role="task")
        gate_mode.write_text("answer", encoding="utf-8")
        r9, c9, e9, _ = _turn(orch, "gtree", "c9", "ASK: what is going on?", history=["SWAP=f9.txt:two:chat-two FEATURE=c9"], chat_role="task")
        check(
            "8a. a gate-answered message never rebuilds (the branch stays on the chat's head)",
            "Gate answer." in c9 and "Rebuilt" not in (r9 + c9) and _head("c9") == head9
            and _session("c9").get("last_land_status") == "conflict",
            r9[-300:] + c9[-300:] + repr(e9),
        )
        r9b, c9b, e9b, _ = _turn(orch, "ro", "c9", "hello")
        check(
            "8b. a read-only single-model turn never rebuilds",
            "Rebuilt" not in (r9b + c9b) and _head("c9") == head9 and _session("c9").get("last_land_status") == "conflict",
            r9b[-300:] + c9b[-300:] + repr(e9b),
        )
        plans_ro = len(_lines(plan_log))
        r9r, c9r, e9r, _ = _turn(orch, "ro-tree", "c9", "just look around")
        check(
            "8b2. a tree turn whose stages are all read-only never rebuilds (its Planner sees the chat's head)",
            "Rebuilt" not in (r9r + c9r) and _head("c9") == head9 and _session("c9").get("last_land_status") == "conflict"
            and len(_lines(plan_log)) == plans_ro + 1 and _lines(plan_log)[-1].get("head") == head9,
            r9r[-300:] + c9r[-300:] + repr(e9r),
        )
        gate_mode.write_text("forward", encoding="utf-8")
        plans_before = len(_lines(plan_log))
        r9c, c9c, e9c, _ = _turn(orch, "gtree", "c9", "FEATURE=c9b", history=["SWAP=f9.txt:two:chat-two FEATURE=c9", "ASK: what is going on?"], chat_role="task")
        new_plans = _lines(plan_log)[plans_before:]
        check(
            "8c. a turn that goes on to write rebuilds before its first tree stage: the Planner already "
            "works on the rebuilt branch; then it lands",
            "↻ Rebuilt hermes/c9" in c9c and "✓ Landed on v3.3" in c9c and len(new_plans) == 1
            and new_plans[0]["head"] == tip9 and _both_sides(9) and _origin("c9b.txt") == "c9b\n",
            c9c[-600:] + repr(e9c) + repr([p.get("head", "")[:7] for p in new_plans]) + tip9[:7],
        )

        # ------------------------------------------------------------ 9. ignored files the rebuilt tree holds
        _base_push({".gitignore": "logs/\n", **_two(10, "base-two-10")}, "base: ignore logs/ and f10")
        cfg.test_commands = ["true"]
        try:
            _r10, c10, e10, _ = _turn(orch, "tree", "c10", "SWAP=f10.txt:two:chat-two LOG=r FEATURE=c10")
        finally:
            cfg.test_commands = []
        check(
            "9. a chat file under a path the newest base ignores is kept by the rebuild and committed "
            "(even after the test gate reset the index): it lands",
            "↻ Rebuilt hermes/c10" in c10 and "✓ Landed on v3.3" in c10 and _origin("logs/r.txt") == "log r\n"
            and _both_sides(10) and _origin(".gitignore") == "logs/\n",
            c10[-700:] + repr(e10) + repr(_g(origin, "ls-tree", "-r", "--name-only", "v3.3").stdout),
        )

        _base_push({".gitignore": "logs/\ntmpd/\n", **_two(13, "base-two-13")}, "base: ignore tmpd/ and f13")
        old_rounds = cfg.refork_rounds
        cfg.refork_rounds = 0
        try:
            _r14, c14, _e14, _ = _turn(orch, "tree", "c14", "SWAP=f13.txt:two:chat-two IGN=tmpd/q FEATURE=c14")
        finally:
            cfg.refork_rounds = old_rounds
        revs_before = len(_lines(rev_log))
        _r14b, c14b, e14b, _ = _turn(orch, "tree", "c14", "FEATURE=c14b")
        new_revs = _lines(rev_log)[revs_before:]
        check(
            "9b. after a pre-write rebuild the ignored chat file is staged right away: the turn's Reviewer "
            "sees it, and it lands",
            "⚠ Conflict with v3.3" in c14 and "↻ Rebuilt hermes/c14" in c14b and "✓ Landed on v3.3" in c14b
            and len(new_revs) == 1 and "tmpd/q.txt" in new_revs[0]["prompt"] and _origin("tmpd/q.txt") == "ign q\n"
            and _origin("f13.txt") == "one\nbase-two-13\nchat-two\nthree\n",
            c14b[-600:] + repr(e14b) + repr([r["prompt"][-900:] for r in new_revs]),
        )

        # ------------------------------------------------------------ 10. a resolution that leaves nothing: rebuilt_empty
        tip11 = _base_push(_two(11, "base-two-11"), "base: f11")
        msg11 = "SWAP=f11.txt:two:chat-two KEEP_BASE"
        _r11, c11, e11, _ = _turn(orch, "tree", "c11", msg11)
        s11 = _session("c11")
        rec11 = _record("c11")
        head11 = _reqs("c11")[0]["head_sha"] if _reqs("c11") else "-"
        check(
            "10a. the resolution kept the base everywhere: status 'rebuilt_empty', rebuild state cleared, "
            "fork = base, the user told where the chat's work is (backup sha)",
            "Nothing left to commit after the rebuild" in c11 and head11 in c11
            and s11.get("last_land_status") == "rebuilt_empty" and s11.get("fork_sha") == tip11
            and not s11.get("refork_tip") and not s11.get("refork_state") and len(_reqs("c11")) == 1
            and rec11.get("rebuilt_empty") == head11 and rec11.get("status") == TURN_DONE
            and _head("c11") == tip11,
            c11[-700:] + repr(e11) + repr({k: s11.get(k) for k in ("last_land_status", "refork_tip", "refork_state")}),
        )
        orch.turn_states.update("c11", final_text="")
        _r11b, c11b, _e11b, _ = _turn(orch, "tree", "c11", msg11)
        check(
            "10b. a retry of that message says so (not 'Nothing was committed')",
            "already ran to the end" in c11b and "kept the base's version everywhere" in c11b and head11 in c11b,
            c11b[-400:],
        )

        # ------------------------------------------------------------ 11. review shape -> defer; pending-rebuild routing
        gate_mode.write_text("forward", encoding="utf-8")
        msg12 = "SWAP=f12.txt:two:chat-two FEATURE=c12"
        _base_push(_two(12, "base-two-12"), "base: f12")
        revs_before = len(_lines(rev_log))
        _r12, c12, e12, _ = _turn(orch, "two-rev", "c12", msg12, chat_role="task")
        s12 = _session("c12")
        check(
            "11a. a pipeline with two review stages is not resolved in-turn: rebuilt, deferred to the "
            "next full-tree turn (no second land request)",
            "↻ Rebuilt hermes/c12" in c12 and len(_reqs("c12")) == 1 and s12.get("last_land_status") == "reforked"
            and s12.get("refork_state") == "applied" and _record("c12").get("status") == TURN_DONE,
            c12[-700:] + repr(e12) + repr(len(_reqs("c12"))),
        )
        gate_mode.write_text("answer", encoding="utf-8")
        gates_before = len(_lines(gate_log))
        _r12b, c12b, _e12b, _ = _turn(orch, "two-rev", "c12", "ASK: how is it going?", history=[msg12], chat_role="task")
        gate_prompts = _lines(gate_log)[gates_before:]
        check(
            "11b. the gate is told about the pending rebuild",
            "Gate answer." in c12b and len(gate_prompts) == 1 and "rebuilt on the newest" in gate_prompts[0]["prompt"]
            and "`continue`" in gate_prompts[0]["prompt"],
            c12b[-300:] + repr([p["prompt"][-600:] for p in gate_prompts]),
        )
        _r12c, c12c, _e12c, _ = _turn(orch, "two-rev", "c12", "status", history=[msg12], chat_role="task")
        check("11c. `status` mentions the pending rebuild", "rebuilt on the newest" in c12c and "continue" in c12c, c12c)
        rec12 = _record("c12")
        saved12 = dict(rec12)
        rec12.update(final_text="")
        orch.turn_states.save("c12", rec12)
        _r12d, c12d, _e12d, _ = _turn(orch, "two-rev", "c12", msg12, chat_role="task")
        orch.turn_states.save("c12", saved12)
        check(
            "11d. a retry of the deferred message names the pending rebuild, not 'Nothing was committed'",
            "already ran to the end" in c12d and "rebuilt on the newest" in c12d and "Reply `continue`" in c12d,
            c12d[-400:],
        )
        gates_before = len(_lines(gate_log))
        revs_mid = len(_lines(rev_log))
        _r12e, c12e, e12e, _ = _turn(orch, "two-rev", "c12", "continue", history=[msg12, "ASK: how is it going?"], chat_role="task")
        check(
            "11e. `continue` with a pending rebuild runs the full tree (the gate never answers it): "
            "both reviewers run, then it lands",
            "Gate answer." not in c12e and len(_lines(gate_log)) == gates_before and "✓ Landed on v3.3" in c12e
            and len(_lines(rev_log)) - revs_mid == 2 and _both_sides(12) and _origin("c12.txt") == "c12\n"
            and len(_reqs("c12")) == 2 and revs_before < revs_mid,
            c12e[-700:] + repr(e12e),
        )
        gate_mode.write_text("forward", encoding="utf-8")

        # ------------------------------------------------------------ 12. 'already on base' (in-turn): session + turn record
        tip13 = _base_push({"f1.txt": "one\nbase-two-1\nchat-two\nthree\nsame-line\n"}, "base: the chat's own change")
        lander.force["c13"] = 1
        msg13 = "NOOP"
        # The chat makes exactly the change the base already has: f1 gets 'same-line'.
        (bins / "agy").write_text(
            (bins / "agy").read_text(encoding="utf-8").replace(
                "emit('Executed.', 'rfl-exec')\n",
                "if 'NOOP' in req:\n"
                "    p = Path('f1.txt'); t = p.read_text(encoding='utf-8')\n"
                "    if 'same-line' not in t: p.write_text(t + 'same-line\\n', encoding='utf-8')\n"
                "emit('Executed.', 'rfl-exec')\n",
            ),
            encoding="utf-8",
        )
        _r13, c13, e13, _ = _turn(orch, "tree", "c13", msg13)
        s13 = _session("c13")
        rec13 = _record("c13")
        check(
            "12a. everything already in the lander's base: landed on it, rebuild state cleared, the turn "
            "record says so (no land request for a rebuilt commit, no rebuild round after it)",
            "✓ Nothing left to land: everything this chat changed is already on v3.3" in c13
            and "Rebuild round" not in _r13
            and s13.get("last_land_status") == "landed" and s13.get("landed_sha") == tip13 and s13.get("fork_sha") == tip13
            and not s13.get("refork_state") and not s13.get("refork_tip") and len(_reqs("c13")) == 1
            and rec13.get("landed_already") == tip13 and not rec13.get("land_head") and _head("c13") == tip13,
            c13[-600:] + repr(e13) + repr({k: s13.get(k) for k in ("last_land_status", "landed_sha", "refork_state")})
            + repr({k: rec13.get(k) for k in ("landed_already", "land_head", "land_queued")}),
        )
        orch.turn_states.update("c13", final_text="")
        _r13b, c13b, _e13b, _ = _turn(orch, "tree", "c13", msg13)
        check(
            "12b. a retry of that message says everything was already on the base",
            "already ran to the end" in c13b and "already on the base" in c13b and "handed to the lander" not in c13b,
            c13b[-400:],
        )

        # ------------------------------------------------------------ 13. a writing single model gets the note
        head14, tip14 = _conflicted("c-solo", 15)
        execs_before = len(_lines(exec_log))
        r14, c14, e14, _ = _turn(orch, "solo", "c-solo", "FEATURE=c_solo_b", history=["SWAP=f15.txt:two:chat-two FEATURE=c_solo"])
        new_execs = _lines(exec_log)[execs_before:]
        p14 = new_execs[0]["prompt"] if new_execs else ""
        f14 = _g(_wt("c-solo"), "show", "HEAD:f15.txt").stdout
        check(
            "13. a writing single model on a branch left in conflict rebuilds first and is told about the "
            "rebuild (the conflicted file and the old head's sha), then its commit holds both sides",
            "↻ Rebuilt hermes/c-solo" in c14 and len(new_execs) == 1 and "Note from the harness" in p14
            and "f15.txt" in p14 and head14 in p14 and f14 == "one\nbase-two-15\nchat-two\nthree\n"
            and _g(_wt("c-solo"), "rev-parse", "HEAD^").stdout.strip() == tip14,
            r14[-300:] + c14[-500:] + repr(e14) + repr(f14) + p14[-600:],
        )

        # ------------------------------------------------------------ round-3 sections: more files on the base
        _base_push({f"f{n}.txt": "one\ntwo\nthree\n" for n in range(16, 31)}, "base: f16..f30")
        _g(main_repo, "fetch", "--quiet", "origin", "+refs/heads/v3.3:refs/remotes/origin/v3.3")

        def _rebuild_stage(sid: str, mode: str):
            """A `_run_stage_attempts` patch hook: True while chat ``sid`` runs its rebuild round's
            ``mode`` stage (the turn record names the stage)."""
            def _is(self, stage) -> bool:
                rec = self.turn_states.load(sid)
                return stage.mode == mode and str(rec.get("stage_name") or "").startswith("Rebuild on")
            return _is

        def _staged(sid: str, path: str) -> bool:
            return bool(_g(_wt(sid), "ls-files", "--", path).stdout.strip())

        # ------------------------------------------------------------ 14. a failed round's write-guard blockers outlive it
        _base_push({**_two(16, "base-two-16"), "basefeat16.txt": "base feature\n"}, "base: f16 + a feature file")
        in_review16 = _rebuild_stage("c16", "review")
        seen16: dict[str, object] = {}

        def _attempts16(self, stage, **kw):
            if in_review16(self, stage):
                seen16["rec"] = dict(self.turn_states.load("c16"))
                return {"succeeded": False, "error": "reviewer CLI crashed"}
            return (yield from real_attempts(self, stage, **kw))

        msg16 = "SWAP=f16.txt:two:chat-two FEATURE=c16 DETACH"
        orch._run_stage_attempts = types.MethodType(_attempts16, orch)
        try:
            _r16, c16, e16, _ = _turn(orch, "tree", "c16", msg16)
        finally:
            del orch._run_stage_attempts
        s16 = _session("c16")
        rec16 = _record("c16")
        foreign = "switched the chat worktree to detached"
        check(
            "14a. the round's Executor left another commit's files (the base's feature file deleted) and its "
            "Reviewer failed: nothing committed, and the write guard's blocker is on the turn record and the "
            "chat's pending land blockers (not only in memory)",
            "Reviewing the rebuilt branch failed" in c16 and len(_reqs("c16")) == 1
            and not (_wt("c16") / "basefeat16.txt").exists() and rec16.get("status") == TURN_DONE
            and any(foreign in b for b in rec16.get("land_blockers") or [])
            and any(foreign in b for b in json.loads(s16.get("land_blockers") or "[]"))
            and any(foreign in b for b in (seen16.get("rec") or {}).get("land_blockers") or []),
            c16[-700:] + repr(e16) + repr(s16.get("land_blockers")) + repr(rec16.get("land_blockers")),
        )
        revs_before = len(_lines(rev_log))
        _r16b, c16b, e16b, _ = _turn(orch, "tree", "c16", "continue", history=[msg16])
        new_revs = _lines(rev_log)[revs_before:]
        check(
            "14b. `continue` runs the tree on it; its Reviewer is told about the foreign checkout (and fails "
            "it), so the base's feature file is not deleted on the base",
            "✓ Landed" not in c16b and len(new_revs) == 1 and foreign in new_revs[0]["prompt"]
            and _origin("basefeat16.txt") == "base feature\n" and len(_reqs("c16")) == 2
            and _reqs("c16")[-1]["verdict"] == "FAIL",
            c16b[-700:] + repr(e16b) + repr([r["prompt"][-500:] for r in new_revs]),
        )

        # ------------------------------------------------------------ 15. hard kill during the round's Reviewer
        _base_push({**_two(17, "base-two-17"), "basefeat17.txt": "base feature\n"}, "base: f17 + a feature file")
        in_review17 = _rebuild_stage("c17", "review")
        seen17: dict[str, object] = {}

        def _attempts17(self, stage, **kw):
            if in_review17(self, stage) and "rec" not in seen17:
                seen17["rec"] = dict(self.turn_states.load("c17"))
                seen17["record_file"] = self.turn_states.path_for("c17").read_text(encoding="utf-8")
                seen17["sessions_file"] = cfg.sessions_state_path.read_text(encoding="utf-8")
                raise _Killed()
            return (yield from real_attempts(self, stage, **kw))

        msg17 = "SWAP=f17.txt:two:chat-two FEATURE=c17 DETACH"
        orch._run_stage_attempts = types.MethodType(_attempts17, orch)
        try:
            _r17, c17, _e17, k17 = _turn(orch, "tree", "c17", msg17)
        finally:
            del orch._run_stage_attempts
        if "record_file" in seen17:
            # A real SIGKILL runs no `finally`: both stores stay as they were at the kill.
            orch.turn_states.path_for("c17").write_text(str(seen17["record_file"]), encoding="utf-8")
            cfg.sessions_state_path.write_text(str(seen17["sessions_file"]), encoding="utf-8")
        rec17 = seen17.get("rec") or {}
        check(
            "15a. the round's Reviewer runs under a RUNNING record that already holds the Executor's "
            "write-guard blocker",
            k17 and rec17.get("status") == TURN_RUNNING and rec17.get("stage_name") == "Rebuild on v3.3 · Reviewer"
            and any(foreign in b for b in rec17.get("land_blockers") or []),
            repr({k: rec17.get(k) for k in ("status", "stage_name", "land_blockers")}),
        )
        orch = _new_orch()
        r17b, c17b, e17b, _ = _turn(orch, "tree", "c17", "continue", history=[msg17])
        check(
            "15b. after the restart `continue` resumes the round's Reviewer with that blocker restored: the "
            "commit is forced to FAIL and the base's feature file is not deleted on the base",
            "Resuming the last task from Stage 3/3 · Reviewer" in r17b and "Verdict forced to FAIL" in c17b
            and foreign in c17b and "✓ Landed" not in c17b and _origin("basefeat17.txt") == "base feature\n"
            and len(_reqs("c17")) == 2 and _reqs("c17")[-1]["verdict"] == "FAIL",
            r17b[-400:] + c17b[-700:] + repr(e17b),
        )

        # ------------------------------------------------------------ 16. graceful restart during a round: interrupted, resumed
        _base_push(_two(18, "base-two-18"), "base: f18")
        in_exec18 = _rebuild_stage("c18", "exec")
        cancel18 = threading.Event()
        seen18: dict[str, object] = {}

        def _attempts18(self, stage, **kw):
            if in_exec18(self, stage) and "done" not in seen18:
                seen18["done"] = True
                (_wt("c18") / "half18.txt").write_text("half-written resolution\n", encoding="utf-8")
                self.begin_shutdown()  # what TurnManager.shutdown does on SIGTERM (deploy) ...
                cancel18.set()  # ... then it cancels every running turn
                return {"cancelled": True}
            return (yield from real_attempts(self, stage, **kw))

        msg18 = "SWAP=f18.txt:two:chat-two FEATURE=c18"
        orch._run_stage_attempts = types.MethodType(_attempts18, orch)
        try:
            _r18, c18, _e18, _ = _turn(orch, "tree", "c18", msg18, cancel=cancel18)
        finally:
            del orch._run_stage_attempts
        rec18 = _record("c18")
        check(
            "16a. a graceful restart during the round's Executor records the turn interrupted at that stage "
            "(resumable), with the half-written edits undone",
            seen18.get("done") and rec18.get("status") == TURN_INTERRUPTED
            and rec18.get("stage_name") == "Rebuild on v3.3 · Executor" and rec18.get("next_idx") == 1
            and not (_wt("c18") / "half18.txt").exists() and "<<<<<<<" in (_wt("c18") / "f18.txt").read_text(encoding="utf-8")
            and len(_reqs("c18")) == 1,
            c18[-500:] + repr({k: rec18.get(k) for k in ("status", "stage_name", "next_idx")}),
        )
        orch = _new_orch()
        r18b, c18b, e18b, _ = _turn(orch, "tree", "c18", msg18)
        check(
            "16b. the client's retry of the same message after the restart resumes the round's Executor "
            "(not 'already ran') and lands both sides",
            "Resuming the last task from Stage 2/3 · Executor" in r18b and "already ran" not in c18b
            and "Already answered" not in c18b and "✓ Landed on v3.3" in c18b and _both_sides(18)
            and _origin("c18.txt") == "c18\n" and _origin("half18.txt") == "",
            r18b[-400:] + c18b[-600:] + repr(e18b),
        )

        # ------------------------------------------------------------ 17. Stop during the round's Executor
        _base_push(_two(19, "base-two-19"), "base: f19")
        in_exec19 = _rebuild_stage("c19", "exec")
        cancel19 = threading.Event()
        seen19: dict[str, object] = {}

        def _attempts19(self, stage, **kw):
            if in_exec19(self, stage) and "done" not in seen19:
                seen19["done"] = True
                wt19 = _wt("c19")
                (wt19 / "half19.txt").write_text("half-written resolution\n", encoding="utf-8")
                f19 = wt19 / "f19.txt"
                f19.write_text(f19.read_text(encoding="utf-8").replace("<<<<<<<", "half", 1), encoding="utf-8")
                cancel19.set()  # Stop pressed
                return {"cancelled": True}
            return (yield from real_attempts(self, stage, **kw))

        msg19 = "SWAP=f19.txt:two:chat-two FEATURE=c19"
        orch._run_stage_attempts = types.MethodType(_attempts19, orch)
        try:
            _r19, c19, _e19, _ = _turn(orch, "tree", "c19", msg19, cancel=cancel19)
        finally:
            del orch._run_stage_attempts
        s19 = _session("c19")
        f19_now = (_wt("c19") / "f19.txt").read_text(encoding="utf-8")
        check(
            "17a. Stop during the round's Executor undoes its half-written edits: the worktree is back at the "
            "rebuilt state (markers in place), the record is done and the rebuild stays pending",
            seen19.get("done") and not (_wt("c19") / "half19.txt").exists() and "<<<<<<<" in f19_now
            and "half" not in f19_now and _record("c19").get("status") == TURN_DONE
            and s19.get("refork_state") == "applied" and s19.get("last_land_status") == "reforked"
            and len(_reqs("c19")) == 1,
            c19[-500:] + repr(f19_now) + repr({k: s19.get(k) for k in ("refork_state", "last_land_status")}),
        )
        _r19b, c19b, e19b, _ = _turn(orch, "tree", "c19", "continue", history=[msg19])
        check(
            "17b. `continue` then runs the tree on the rebuilt work and lands it, without the half-written file",
            "✓ Landed on v3.3" in c19b and _both_sides(19) and _origin("c19.txt") == "c19\n" and _origin("half19.txt") == "",
            c19b[-600:] + repr(e19b),
        )

        # ------------------------------------------------------------ 18. Stop during the round's Reviewer
        _base_push(_two(20, "base-two-20"), "base: f20")
        in_review20 = _rebuild_stage("c20", "review")
        cancel20 = threading.Event()
        seen20: dict[str, object] = {}

        def _attempts20(self, stage, **kw):
            if in_review20(self, stage) and "done" not in seen20:
                seen20["done"] = True
                (_wt("c20") / "half20.txt").write_text("half-written review fix\n", encoding="utf-8")
                cancel20.set()  # Stop pressed
                return {"cancelled": True}
            return (yield from real_attempts(self, stage, **kw))

        msg20 = "SWAP=f20.txt:two:chat-two FEATURE=c20"
        orch._run_stage_attempts = types.MethodType(_attempts20, orch)
        try:
            _r20, c20, _e20, _ = _turn(orch, "tree", "c20", msg20, cancel=cancel20)
        finally:
            del orch._run_stage_attempts
        s20 = _session("c20")
        f20_now = (_wt("c20") / "f20.txt").read_text(encoding="utf-8")
        check(
            "18a. Stop during the round's Reviewer undoes the Reviewer's half-written edits (the Executor's "
            "resolution stays), the record is done and the rebuild stays pending",
            seen20.get("done") and not (_wt("c20") / "half20.txt").exists()
            and f20_now == "one\nbase-two-20\nchat-two\nthree\n" and _record("c20").get("status") == TURN_DONE
            and s20.get("refork_state") == "applied" and s20.get("last_land_status") == "reforked"
            and len(_reqs("c20")) == 1,
            c20[-500:] + repr(f20_now) + repr({k: s20.get(k) for k in ("refork_state", "last_land_status")}),
        )
        _r20b, c20b, e20b, _ = _turn(orch, "tree", "c20", "continue", history=[msg20])
        check(
            "18b. `continue` then lands the rebuilt work without the half-written file",
            "✓ Landed on v3.3" in c20b and _both_sides(20) and _origin("c20.txt") == "c20\n" and _origin("half20.txt") == "",
            c20b[-600:] + repr(e20b),
        )

        # ------------------------------------------------------------ 19. hard kill in an 'already on base' rebuild
        tip21 = _base_push({"k21.txt": "k21\n"}, "base: the chat's own new file")
        lander.force["c21"] = 1
        real_finish_already = HarnessOrchestrator._refork_finish_already
        seen21: dict[str, object] = {}

        def _kill_finish_already(self, turn, record, *, in_turn):
            if turn.session_id == "c21" and "done" not in seen21:
                seen21["done"] = True
                raise _Killed()
            return (yield from real_finish_already(self, turn, record, in_turn=in_turn))

        with _patched(HarnessOrchestrator, "_refork_finish_already", _kill_finish_already):
            _r21, c21, _e21, k21 = _turn(orch, "tree", "c21", "FEATURE=k21")
        s21 = _session("c21")
        check(
            "19a. a kill right after an 'already on base' rebuild reset the branch onto the base leaves "
            "refork_state 'applying' with HEAD on the base",
            k21 and seen21.get("done") and s21.get("refork_state") == "applying" and s21.get("refork_tip") == tip21
            and _head("c21") == tip21 and len(_reqs("c21")) == 1,
            c21[-500:] + repr({k: s21.get(k) for k in ("refork_state", "refork_tip", "last_land_status")}),
        )
        orch = _new_orch()
        _r21b, c21b, e21b, _ = _turn(orch, "ro", "c21", "hello")
        s21b = _session("c21")
        check(
            "19b. the next attach (even a read-only turn) finishes it as 'already on base': landed on that "
            "base, no rebuild state, never 'rebuilt_empty'",
            "Nothing left to land" in c21b and s21b.get("last_land_status") == "landed"
            and s21b.get("landed_sha") == tip21 and s21b.get("fork_sha") == tip21
            and not any(s21b.get(k) for k in ("refork_state", "refork_tip", "refork_head", "refork_tree", "refork_backup_sha")),
            c21b[-500:] + repr(e21b) + repr({k: s21b.get(k) for k in ("last_land_status", "landed_sha", "refork_state")}),
        )
        _r21c, c21c, e21c, _ = _turn(orch, "tree", "c21", "FEATURE=k21b")
        check(
            "19c. the chat's next change lands normally",
            "✓ Landed on v3.3" in c21c and "Nothing left to commit after the rebuild" not in c21c
            and _origin("k21b.txt") == "k21b\n" and _session("c21").get("last_land_status") == "landed",
            c21c[-500:] + repr(e21c),
        )

        # ------------------------------------------------------------ 20. ignored rebuilt files: only what a Reviewer saw
        _base_push({".gitignore": "logs/\ntmpd/\nign4/\n", **_two(23, "base-two-23")}, "base: ignore ign4/ and f23")
        in_exec23 = _rebuild_stage("c23", "exec")
        seen23: dict[str, object] = {}

        def _attempts23(self, stage, **kw):
            if in_exec23(self, stage) and "done" not in seen23:
                seen23["done"] = True
                (_wt("c23") / "half23.txt").write_text("half\n", encoding="utf-8")
                return {"succeeded": False, "error": "executor CLI crashed"}
            return (yield from real_attempts(self, stage, **kw))

        msg23 = "SWAP=f23.txt:two:chat-two IGN=ign4/q FEATURE=c23"
        orch._run_stage_attempts = types.MethodType(_attempts23, orch)
        try:
            _r23, c23, _e23, _ = _turn(orch, "tree", "c23", msg23)
        finally:
            del orch._run_stage_attempts
        check(
            "20a. the round's failed Executor is undone, which takes the ignored rebuilt file out of the index "
            "(it stays on disk)",
            "Resolving the rebuild conflicts failed" in c23 and (_wt("c23") / "ign4" / "q.txt").is_file()
            and not _staged("c23", "ign4/q.txt") and not (_wt("c23") / "half23.txt").exists(),
            c23[-500:] + repr(_g(_wt("c23"), "status", "--short").stdout),
        )
        real_stream = HarnessOrchestrator._stream_stage
        boom23: dict[str, str] = {}

        def _stream23(self, cand, prompt, cwd, **kw):
            if cand.mode == "review" and Path(cwd) == _wt("c23") and "first" not in boom23:
                boom23["first"] = prompt
                raise RuntimeError("reviewer stream broke")  # the pipeline retries the stage (index reset)
            return real_stream(self, cand, prompt, cwd, **kw)

        revs_before = len(_lines(rev_log))
        orch._stream_stage = types.MethodType(_stream23, orch)
        try:
            _r23b, c23b, e23b, _ = _turn(orch, "tree", "c23", "continue", history=[msg23])
        finally:
            del orch._stream_stage
        new_revs = _lines(rev_log)[revs_before:]
        check(
            "20b. `continue`: the file is staged again before the Reviewer runs, survives the retry of a "
            "failed Reviewer attempt, the Reviewer that passes is shown it, and it lands",
            "✓ Landed on v3.3" in c23b and "ign4/q.txt" in boom23.get("first", "") and len(new_revs) == 1
            and "ign4/q.txt" in new_revs[0]["prompt"] and _origin("ign4/q.txt") == "ign q\n" and _both_sides(23),
            c23b[-600:] + repr(e23b) + repr([r["prompt"][-700:] for r in new_revs]),
        )

        _base_push({".gitignore": "logs/\ntmpd/\nign4/\nign5/\n", **_two(24, "base-two-24")}, "base: ignore ign5/ and f24")
        real_cal = HarnessOrchestrator._commit_and_land
        calls24: list[str] = []

        def _cal24(self, turn, model, messages, cancel_event):
            calls24.append(turn.session_id)
            if turn.session_id == "c24" and calls24.count("c24") == 2:
                # After the round's Reviewer: the file leaves the index and changes (nobody sees it).
                _g(_wt("c24"), "rm", "-q", "--cached", "--", "ign5/q.txt")
                (_wt("c24") / "ign5" / "q.txt").write_text("changed after review\n", encoding="utf-8")
            return (yield from real_cal(self, turn, model, messages, cancel_event))

        msg24 = "SWAP=f24.txt:two:chat-two IGN=ign5/q FEATURE=c24"
        orch._commit_and_land = types.MethodType(_cal24, orch)
        try:
            _r24, c24, e24, _ = _turn(orch, "tree", "c24", msg24)
        finally:
            del orch._commit_and_land
        check(
            "20c. at the commit an ignored rebuilt file that changed after the Reviewer saw it is committed "
            "(not lost) but forces FAIL: nothing lands",
            "↻ Rebuilt hermes/c24" in c24 and "Verdict forced to FAIL" in c24 and "no Reviewer saw them" in c24
            and "ign5/q.txt" in c24 and "✓ Landed" not in c24 and _origin("ign5/q.txt") == ""
            and len(_reqs("c24")) == 2 and _reqs("c24")[-1]["verdict"] == "FAIL"
            and _g(_wt("c24"), "show", "HEAD:ign5/q.txt").stdout == "changed after review\n",
            c24[-800:] + repr(e24),
        )
        revs_before = len(_lines(rev_log))
        _r24b, c24b, e24b, _ = _turn(orch, "tree", "c24", "FEATURE=c24b", history=[msg24])
        new_revs = _lines(rev_log)[revs_before:]
        check(
            "20d. the next turn's Reviewer is told and sees the file in the change; it passes and it lands",
            "✓ Landed on v3.3" in c24b and len(new_revs) == 1 and "no Reviewer saw them" in new_revs[0]["prompt"]
            and "ign5/q.txt" in new_revs[0]["prompt"] and _origin("ign5/q.txt") == "changed after review\n"
            and _both_sides(24) and _origin("c24b.txt") == "c24b\n",
            c24b[-600:] + repr(e24b),
        )

        # ------------------------------------------------------------ 22. a Reviewer's own edit of an ignored rebuilt file
        # The test gate's restore resets the index, so at the commit the file is out of it again:
        # it goes in as the Reviewer left it (its edit is what it vouches for), never forcing FAIL.
        _base_push({".gitignore": "logs/\ntmpd/\nign4/\nign5/\nign6/\n", **_two(25, "base-two-25")}, "base: ignore ign6/ and f25")
        msg25 = "SWAP=f25.txt:two:chat-two IGN=ign6/q FEATURE=c25"
        old_rounds = cfg.refork_rounds
        cfg.refork_rounds = 0
        try:
            _r25, c25, _e25, _ = _turn(orch, "tree", "c25", msg25)
        finally:
            cfg.refork_rounds = old_rounds
        cfg.test_commands = ["true"]
        try:
            _r25b, c25b, e25b, _ = _turn(orch, "tree", "c25", "FEATURE=c25b REVEDIT=ign6/q", history=[msg25])
        finally:
            cfg.test_commands = []
        check(
            "22a. the main pipeline's Reviewer edits an ignored rebuilt file, the test gate resets the index: "
            "the file is committed as the Reviewer left it without forcing FAIL, and it lands",
            "⚠ Conflict with v3.3" in c25 and "↻ Rebuilt hermes/c25" in c25b and "✓ Landed on v3.3" in c25b
            and "no Reviewer saw them" not in c25b and _origin("ign6/q.txt") == "ign q\nreviewed\n"
            and _both_sides(25) and _origin("c25b.txt") == "c25b\n",
            c25b[-700:] + repr(e25b) + repr(_origin("ign6/q.txt")),
        )

        _base_push({".gitignore": "logs/\ntmpd/\nign4/\nign5/\nign6/\nign9/\n", **_two(28, "base-two-28")}, "base: ignore ign9/ and f28")
        cfg.test_commands = ["true"]
        try:
            _r28, c28, e28, _ = _turn(orch, "tree", "c28", "SWAP=f28.txt:two:chat-two IGN=ign9/q FEATURE=c28 REVEDIT=ign9/q")
        finally:
            cfg.test_commands = []
        check(
            "22b. the same in an in-turn rebuild round: the round's Reviewer edit of the ignored rebuilt file "
            "lands as it left it",
            "↻ Rebuilt hermes/c28" in c28 and "✓ Landed on v3.3" in c28 and "no Reviewer saw them" not in c28
            # (the round's Executor writes the file afresh from the task; the round's Reviewer appends)
            and _origin("ign9/q.txt") == "ign q\nreviewed\n" and _both_sides(28),
            c28[-700:] + repr(e28) + repr(_origin("ign9/q.txt")),
        )

        # ------------------------------------------------------------ 23. a resumed REVIEWED commit keeps what the Reviewer saw
        _base_push({".gitignore": "logs/\ntmpd/\nign4/\nign5/\nign6/\nign9/\nign7/\n", **_two(26, "base-two-26")}, "base: ignore ign7/ and f26")
        msg26 = "SWAP=f26.txt:two:chat-two IGN=ign7/q FEATURE=c26"
        cfg.refork_rounds = 0
        try:
            _r26, c26, _e26, _ = _turn(orch, "tree", "c26", msg26)
        finally:
            cfg.refork_rounds = old_rounds
        real_cal26 = HarnessOrchestrator._commit_and_land
        seen26: dict[str, object] = {}

        def _cal26(self, turn, model, messages, cancel_event):
            if turn.session_id == "c26" and "rec" not in seen26:
                seen26["rec"] = dict(self.turn_states.load("c26"))
                seen26["record_file"] = self.turn_states.path_for("c26").read_text(encoding="utf-8")
                seen26["sessions_file"] = cfg.sessions_state_path.read_text(encoding="utf-8")
                seen26["staged"] = _staged("c26", "ign7/q.txt")
                raise _Killed()  # killed after the review and the test gate, before the commit
            return (yield from real_cal26(self, turn, model, messages, cancel_event))

        msg26b = "FEATURE=c26b"
        cfg.test_commands = ["true"]
        try:
            with _patched(HarnessOrchestrator, "_commit_and_land", _cal26):
                _r26b, c26b, _e26b, k26 = _turn(orch, "tree", "c26", msg26b, history=[msg26])
            if "record_file" in seen26:
                # A real SIGKILL runs no `finally`: both stores stay as they were at the kill.
                orch.turn_states.path_for("c26").write_text(str(seen26["record_file"]), encoding="utf-8")
                cfg.sessions_state_path.write_text(str(seen26["sessions_file"]), encoding="utf-8")
            rec26 = seen26.get("rec") or {}
            check(
                "23a. killed between the review (and the test gate that reset the index) and the commit: the "
                "REVIEWED record keeps what the Reviewer was shown of the ignored rebuilt file",
                k26 and rec26.get("status") == TURN_REVIEWED and "ign7/q.txt" in (rec26.get("refork_seen") or {})
                and seen26.get("staged") is False and "↻ Rebuilt hermes/c26" in c26b,
                c26b[-500:] + repr({k: rec26.get(k) for k in ("status", "refork_seen")}) + repr(seen26.get("staged")),
            )
            orch = _new_orch()
            r26c, c26c, e26c, _ = _turn(orch, "tree", "c26", msg26b, history=[msg26])
        finally:
            cfg.test_commands = []
        check(
            "23b. the retry after the restart commits the reviewed turn: the ignored file goes in as the "
            "Reviewer saw it, without forcing FAIL, and it lands",
            "✓ Landed on v3.3" in c26c and "no Reviewer saw them" not in r26c + c26c
            and _origin("ign7/q.txt") == "ign q\n" and _both_sides(26) and _origin("c26b.txt") == "c26b\n",
            r26c[-400:] + c26c[-600:] + repr(e26c),
        )

        # ------------------------------------------------------------ 24. a failed test-fix round's edit of an ignored rebuilt file is undone
        _base_push({".gitignore": "logs/\ntmpd/\nign4/\nign5/\nign6/\nign9/\nign7/\nign8/\n", **_two(27, "base-two-27")}, "base: ignore ign8/ and f27")
        msg27 = "SWAP=f27.txt:two:chat-two IGN=ign8/q FEATURE=c27"
        cfg.refork_rounds = 0
        try:
            _r27, c27, _e27, _ = _turn(orch, "tree", "c27", msg27)
        finally:
            cfg.refork_rounds = old_rounds
        reviews27: list[int] = []

        def _attempts27(self, stage, **kw):
            if stage.mode == "review" and "FEATURE=c27b" in str(self.turn_states.load("c27").get("prompt_plain") or ""):
                reviews27.append(1)
                if len(reviews27) == 2:  # the test-fix round: is prompted, edits the file, then its CLI dies
                    kw["build_prompt"](stage, False, False)
                    q = _wt("c27") / "ign8" / "q.txt"
                    q.write_text(q.read_text(encoding="utf-8") + "half fix\n", encoding="utf-8")
                    return {"succeeded": False, "error": "fix round CLI crashed"}
            return (yield from real_attempts(self, stage, **kw))

        cfg.test_commands = ["test ! -e c27b.txt"]  # passes on the base, fails with this turn's file
        orch._run_stage_attempts = types.MethodType(_attempts27, orch)
        try:
            _r27b, c27b, e27b, _ = _turn(orch, "tree", "c27", "FEATURE=c27b", history=[msg27])
        finally:
            del orch._run_stage_attempts
            cfg.test_commands = []
        check(
            "24. a test-fix round that edits an ignored rebuilt file and then fails is undone there too: "
            "the commit (FAIL, not landed) and the worktree hold the file as the Reviewer passed it",
            "↻ Rebuilt hermes/c27" in c27b and len(reviews27) == 2 and "fix round did not finish" in c27b
            and "✓ Landed" not in c27b and _origin("ign8/q.txt") == ""
            and _g(_wt("c27"), "show", "HEAD:ign8/q.txt").stdout == "ign q\n"
            and (_wt("c27") / "ign8" / "q.txt").read_text(encoding="utf-8") == "ign q\n",
            c27b[-700:] + repr(e27b) + repr(_g(_wt("c27"), "show", "HEAD:ign8/q.txt").stdout),
        )

        # ------------------------------------------------------------ 25. a round cut before any stage started is not 'interrupted'
        _base_push(_two(29, "base-two-29"), "base: f29")
        real_branch29 = HarnessOrchestrator._refork_branch
        real_snapshot29 = HarnessOrchestrator._snapshot
        real_round29 = HarnessOrchestrator._resolve_round
        armed29: dict[str, object] = {}

        def _branch29(self, turn, *, in_turn, **kw):
            info = yield from real_branch29(self, turn, in_turn=in_turn, **kw)
            if turn.session_id == "c29" and in_turn and "armed" not in armed29:
                armed29["armed"] = True
            return info

        def _snapshot29(self, cwd):
            if armed29.get("armed") and "fired" not in armed29 and Path(cwd) == _wt("c29"):
                armed29["fired"] = True
                self.begin_shutdown()  # a deploy starts ...
                raise RuntimeError("snapshot failed")  # ... while the round sets up its first stage
            return real_snapshot29(self, cwd)

        def _round29(self, turn, model, cancel_event, info, round_no):
            ok = yield from real_round29(self, turn, model, cancel_event, info, round_no)
            if turn.session_id == "c29":
                armed29["rec"] = dict(self.turn_states.load("c29"))
            return ok

        orch._refork_branch = types.MethodType(_branch29, orch)
        orch._snapshot = types.MethodType(_snapshot29, orch)
        orch._resolve_round = types.MethodType(_round29, orch)
        try:
            _r29, c29, e29, _ = _turn(orch, "tree", "c29", "SWAP=f29.txt:two:chat-two FEATURE=c29")
        finally:
            del orch._refork_branch, orch._snapshot, orch._resolve_round
        rec29 = armed29.get("rec") or {}
        check(
            "25. a deploy that cuts a rebuild round before any of its stages started leaves the round's "
            "record done (nothing to resume there), not interrupted at a stage it never ran",
            armed29.get("fired") and "The rebuild round stopped on a harness error" in c29
            and rec29.get("status") == TURN_DONE and not str(rec29.get("stage_name") or "").startswith("Rebuild on"),
            c29[-500:] + repr(e29) + repr({k: rec29.get(k) for k in ("status", "stage_name", "next_idx")}),
        )
        orch = _new_orch()  # that harness was shutting down

        # ------------------------------------------------------------ 26. hard kill during the round's commit
        _base_push({**_two(30, "base-two-30"), "basefeat30.txt": "base feature\n"}, "base: f30 + a feature file")
        commits30: list[int] = []
        seen30: dict[str, object] = {}
        real_cl = HarnessOrchestrator._commit_and_land

        def _cl30(self, turn, *a, **kw):
            if turn.session_id == "c30":
                commits30.append(1)
                if len(commits30) == 2:  # the rebuild round's commit: killed before it commits
                    seen30["record_file"] = self.turn_states.path_for("c30").read_text(encoding="utf-8")
                    seen30["sessions_file"] = cfg.sessions_state_path.read_text(encoding="utf-8")
                    raise _Killed()
            return (yield from real_cl(self, turn, *a, **kw))

        msg30 = "SWAP=f30.txt:two:chat-two FEATURE=c30 DETACH"
        with _patched(HarnessOrchestrator, "_commit_and_land", _cl30):
            _r30, c30, _e30, k30 = _turn(orch, "tree", "c30", msg30)
        if "record_file" in seen30:
            orch.turn_states.path_for("c30").write_text(str(seen30["record_file"]), encoding="utf-8")
            cfg.sessions_state_path.write_text(str(seen30["sessions_file"]), encoding="utf-8")
        orch = _new_orch()
        s30 = _session("c30")
        check(
            "26a. a kill after the round finished but before its commit: the round's write-guard blocker "
            "is already in the chat's pending land blockers (not only in a DONE record)",
            k30 and len(commits30) == 2
            and any("switched the chat worktree to detached" in b for b in json.loads(s30.get("land_blockers") or "[]")),
            c30[-600:] + repr(s30.get("land_blockers")),
        )
        revs_before30 = len(_lines(rev_log))
        _r30b, c30b, e30b, _ = _turn(orch, "tree", "c30", "continue", history=[msg30])
        new_revs30 = _lines(rev_log)[revs_before30:]
        check(
            "26b. `continue` after that kill: the Reviewer is told about the foreign checkout and nothing of "
            "it lands (the base's feature file stays on the base)",
            "✓ Landed" not in c30b and _origin("basefeat30.txt") == "base feature\n"
            and any("switched the chat worktree to detached" in r["prompt"] for r in new_revs30),
            c30b[-700:] + repr(e30b) + repr([r["prompt"][-400:] for r in new_revs30]),
        )

        # ------------------------------------------------------------ 21. a late 'landed' answer, absorbed as superseded
        # (last: the lander thread waits for `release` while it holds a request)
        _base_push(_two(22, "base-two-22"), "base: f22")
        lander.hold["c22"] = 1  # answer the first request (the conflict), hold the rebuilt commit's
        msg22 = "SWAP=f22.txt:two:chat-two FEATURE=c22"
        old_wait = cfg.land_wait_s
        cfg.land_wait_s = 3.0
        try:
            _r22, c22, e22, _ = _turn(orch, "tree", "c22", msg22)
        finally:
            cfg.land_wait_s = old_wait
        s22 = _session("c22")
        r1 = _reqs("c22")[1]["head_sha"] if len(_reqs("c22")) > 1 else "-"
        check(
            "21a. the round's rebuilt commit is queued and the lander does not answer in time",
            "↻ Rebuilt hermes/c22" in c22 and "Landing queued" in c22 and s22.get("last_land_status") == "queued"
            and s22.get("head_sha") == r1 and s22.get("refork_tip") and s22.get("refork_state") == "applied",
            c22[-600:] + repr(e22) + repr({k: s22.get(k) for k in ("last_land_status", "refork_state")}),
        )
        real_wait = HarnessOrchestrator._wait_for_land_result

        def _wait22(self, res_path, head_sha, deadline, cancel_event, box, **kw):
            if head_sha == r1:
                lander.release.set()  # the rebuilt commit's answer arrives while the next commit waits
            return (yield from real_wait(self, res_path, head_sha, deadline, cancel_event, box, **kw))

        with _patched(HarnessOrchestrator, "_wait_for_land_result", _wait22):
            r22b, c22b, e22b, _ = _turn(orch, "solo", "c22", "FEATURE=c22solo", history=[msg22])
        s22b = _session("c22")
        check(
            "21b. the next turn's commit absorbs that 'landed' answer as superseded: the rebuild state is "
            "cleared (no stale rebuild note, no forced single Executor)",
            "Previous turn: ✓ Landed on v3.3" in r22b and _both_sides(22) and _origin("c22.txt") == "c22\n"
            and not any(s22b.get(k) for k in ("refork_state", "refork_tip", "refork_head", "refork_tree"))
            and s22b.get("fork_sha") == r1 and len(_reqs("c22")) == 3,
            r22b[-500:] + c22b[-500:] + repr(e22b)
            + repr({k: s22b.get(k) for k in ("refork_state", "refork_tip", "fork_sha", "last_land_status")}),
        )
    finally:
        lander.close()


failed = [r for r in results if not r[1]]
print(f"\n{len(results) - len(failed)}/{len(results)} refork lifecycle checks passed.")
sys.exit(1 if failed else 0)
