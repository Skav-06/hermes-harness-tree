#!/usr/bin/env python3
"""Rebuild after a land conflict: lifecycle and crash safety (round-2 findings).

Covers the session refork_state machine (backup sha, "applying" -> "applied", roll forward /
roll back / stuck at the next attach, every rollback checked), rebuild-round stages under a
RUNNING turn record (restart undo, `continue` resumes them), the review-shape rule (in-turn
resolve only for exactly one single-branch review stage), 'rebuilt_empty', ignored files the
rebuilt tree holds, the 'already on base' turn record, hook placement (the attach-time rebuild
only before writing stages, never for gate answers, read-only turns or a resumed REVIEWED
commit) and the routing / notes of a pending rebuild (`continue`, `status`, retries, gate).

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
import time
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


class _ContractLander:
    """Host lander stand-in (real git), answering per the contract: a conflict carries
    reason "merge", base_sha (the origin/<base> it compared against), from_sha (the request's
    fork) and refreshed (it fetched into the shared repo first)."""

    def __init__(self, queue_dir: Path, repo: Path, tmp_root: Path) -> None:
        self.queue_dir = queue_dir
        self.repo = repo
        self.tmp_root = tmp_root
        self.seen: list[dict] = []
        self.force: dict[str, int] = {}  # session -> conflicts to force for PASS requests
        self.last: dict[str, tuple[str, str]] = {}  # session -> (base_sha, from_sha) of its last conflict
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "_ContractLander":
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def _loop(self) -> None:
        while not self._stop.is_set():
            for req_path in sorted(self.queue_dir.glob("*.request.json")) if self.queue_dir.is_dir() else []:
                req = landing.read_json(req_path)
                if req is None:
                    continue
                self.seen.append(req)
                result = self._process(req)
                landing.write_json_atomic(self.queue_dir / f"{req['session']}.result.json", result)
                current = landing.read_json(req_path)
                if current is not None and current.get("head_sha") == req.get("head_sha"):
                    req_path.unlink()
            time.sleep(0.05)

    def _push_branch(self, req: dict) -> str:
        ref = f"refs/heads/hermes/{req['session']}"
        _g(self.repo, "push", "--force", "origin", f"{req['head_sha']}:{ref}")
        return ref

    def _conflict(self, req: dict, message: str) -> dict:
        _g(self.repo, "fetch", "origin", req["base"])
        base_sha = _g(self.repo, "rev-parse", f"refs/remotes/origin/{req['base']}").stdout.strip()
        self.last[req["session"]] = (base_sha, req["fork_sha"])
        return {
            "version": 1, "session": req["session"], "head_sha": req["head_sha"], "status": "conflict",
            "landed_sha": "", "pushed_ref": self._push_branch(req), "message": message,
            "finished": landing.iso_utc_now(), "reason": "merge", "base_sha": base_sha,
            "from_sha": req["fork_sha"], "refreshed": True,
        }

    def _process(self, req: dict) -> dict:
        out = {
            "version": 1, "session": req["session"], "head_sha": req["head_sha"], "status": "error",
            "landed_sha": "", "pushed_ref": "", "message": "", "finished": landing.iso_utc_now(),
        }
        base = req["base"]
        if req["mode"] != "auto" or req["verdict"] != "PASS":
            out.update(status="branch_pushed", pushed_ref=self._push_branch(req), message="branch only")
            return out
        if self.force.get(req["session"], 0) > 0:
            self.force[req["session"]] -= 1
            return self._conflict(req, "forced conflict")
        _g(self.repo, "fetch", "origin", base)
        tmp = self.tmp_root / f"{req['session']}-{os.urandom(3).hex()}"
        _g(self.repo, "worktree", "add", "--detach", str(tmp), f"origin/{base}")
        try:
            diff = _g(self.repo, "diff", "--binary", req["fork_sha"], req["head_sha"]).stdout
            applied = _g(tmp, "apply", "--3way", "--index", "--whitespace=nowarn", input_text=diff)
            if applied.returncode != 0:
                return self._conflict(req, applied.stderr.strip()[:300])
            msg = _g(self.repo, "log", "-1", "--format=%B", req["head_sha"]).stdout
            _g(tmp, "commit", "--quiet", "--file=-", input_text=msg, env=_LANDER_ID)
            pushed = _g(tmp, "push", "origin", f"HEAD:refs/heads/{base}")
            if pushed.returncode != 0:
                return self._conflict(req, pushed.stderr.strip()[:300])
            landed = _g(tmp, "rev-parse", "HEAD").stdout.strip()
            _g(self.repo, "fetch", "origin", base)
            out.update(status="landed", landed_sha=landed, pushed_ref=f"refs/heads/{base}", message="ok")
            return out
        finally:
            _g(self.repo, "worktree", "remove", "--force", str(tmp))


# ---------------------------------------------------------------- stand-ins for builder A's part
# The plan (eligibility + merge-tree --merge-base) is builder A's `_refork_plan`. Until that is
# merged, this test installs a spec-faithful stand-in on its own orchestrator instances only.

_A_PRESENT = hasattr(HarnessOrchestrator, "_refork_plan")
_LANDER: _ContractLander | None = None


def _shim_plan(self: HarnessOrchestrator, turn, *, in_turn: bool = False):
    del in_turn
    record = self.sessions.get(turn.session_id)
    if record.get("last_land_status") != "conflict":
        return None
    wt = turn.worktree_path
    if landing.current_branch(wt) != turn.branch:
        return None
    dirty = landing.dirty_paths(wt)
    head = landing.rev_parse(wt, "HEAD")
    if dirty is None or dirty or not head or head != record.get("land_head", ""):
        return None
    last = _LANDER.last.get(turn.slug, ("", "")) if _LANDER else ("", "")
    base = record.get("land_base_sha") or last[0]
    frm = record.get("land_from_sha") or last[1]
    if not base or not frm or not landing.rev_parse(wt, base):
        return None
    if landing.is_ancestor(wt, head, base) or not landing.is_ancestor(wt, frm, head) or base == frm:
        return None
    if record.get("refork_last") == f"{head}:{base}":
        return None
    proc = landing.run_git(
        wt, "-c", "merge.conflictStyle=diff3", "merge-tree", "--write-tree", "--name-only",
        "--no-messages", "-z", f"--merge-base={frm}", base, head,
    )
    parts = proc.stdout.split("\0")
    tree = parts[0].strip() if parts else ""
    if proc.returncode not in (0, 1) or not tree:
        return None
    conflicts = [p for p in parts[1:] if p] if proc.returncode == 1 else []
    text: list[str] = []
    other: list[dict] = []
    for path in conflicts:
        blob = subprocess.run(["git", "cat-file", "-p", f"{tree}:{path}"], cwd=str(wt), capture_output=True).stdout
        if b"\n<<<<<<<" in b"\n" + blob:
            text.append(path)
        else:
            other.append({"path": path, "kind": "binary"})
    yield from ()
    return {
        "head": head, "base": base, "from": frm, "tree": tree, "conflicts": text, "other": other,
        "already": not conflicts and tree == landing.tree_of(wt, base),
        "label": f"origin/{turn.base_branch}",
    }


def _shim_branch(self: HarnessOrchestrator, turn, *, in_turn: bool):
    plan = yield from self._refork_plan(turn, in_turn=in_turn)
    if not plan:
        return None
    return (yield from self._refork_apply(turn, plan, in_turn))


def _install_a(orch: HarnessOrchestrator) -> HarnessOrchestrator:
    if not _A_PRESENT:
        orch._refork_plan = types.MethodType(_shim_plan, orch)
        orch._refork_branch = types.MethodType(_shim_branch, orch)
    return orch


class _Killed(BaseException):
    """A hard kill (SIGKILL / OOM) at an exact point: unwinds without running `except Exception`."""


def _turn(orch: HarnessOrchestrator, model: str, session: str, text: str, *, history: list[str] | None = None,
          chat_role: str = "") -> tuple[str, str, list[str], bool]:
    """One request; ``history`` = earlier user messages (each followed by an assistant reply)."""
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
        for delta in orch.run_stream(model, messages, session_id=session, chat_role=chat_role):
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
        "for f in subprocess.run(['git', 'ls-files'], capture_output=True, text=True).stdout.split():\n"
        "    p = Path(f)\n"
        "    try:\n"
        "        text = p.read_text(encoding='utf-8')\n"
        "    except (OSError, UnicodeDecodeError):\n"
        "        continue\n"
        "    if '\\n<<<<<<<' in '\\n' + text:\n"
        "        resolve(p)\n"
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
        "emit('Executed.', 'rfl-exec')\n",
        encoding="utf-8",
    )
    (bins / "claude").write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        f"with open({str(rev_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'prompt': prompt}) + '\\n')\n"
        "out = 'Reviewed.\\nHARNESS_REVIEW: PASS'\n"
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
        },
        single_models={"ro": StageConfig(name="Read only", provider="codex", model="gpt-6.3-astra", effort="low", mode="plan", sandbox="read-only")},
    )

    def _new_orch() -> HarnessOrchestrator:
        """A fresh harness process on the same state (a restart)."""
        return _install_a(HarnessOrchestrator(
            cfg,
            AccountPool(cfg.state_dir / "accounts.json", auth_root=cfg.state_dir / "auth"),
            SessionStore(cfg.sessions_state_path),
        ))

    orch = _new_orch()
    wt_root = cfg.resolved_worktree_root
    lander = _ContractLander(cfg.land_queue_dir, main_repo, td_p / "land-tmp").start()
    _LANDER = lander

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

        if _A_PRESENT:
            check(
                "1c. landing clears the whole rebuild state (refork_state and refork_last too)",
                not any(s1b.get(k) for k in ("refork_state", "refork_head", "refork_last", "refork_backup_sha")),
                repr({k: s1b.get(k) for k in ("refork_state", "refork_last")}),
            )
        else:
            print("SKIP  1c. landing clears every refork_* field (builder A's _apply_land_result)")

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
            "record says so (no land request for a rebuilt commit)",
            "✓ Nothing left to land: everything this chat changed is already on v3.3" in c13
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
    finally:
        lander.close()


failed = [r for r in results if not r[1]]
print(f"\n{len(results) - len(failed)}/{len(results)} refork lifecycle checks passed"
      + ("" if _A_PRESENT else " (builder A's _refork_plan not present: spec stand-in used)") + ".")
sys.exit(1 if failed else 0)
