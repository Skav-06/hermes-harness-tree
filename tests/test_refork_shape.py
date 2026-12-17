#!/usr/bin/env python3
"""Rebuild after a land conflict: the in-turn review-shape guard and the rebuild round's test gate.

Round-2 review findings #12 and #13:

* #12 The in-turn rebuild round (``_resolve_round``) only runs for a pipeline whose review is
  exactly one single-branch review stage. A review stage with parallel reviewer branches (all
  must PASS) is not reproduced by that round (it runs one non-parallel stage), so the rebuilt
  work is deferred to the next full-tree turn, where every reviewer branch runs. A parallel
  exec stage is cut down to its first branch: exactly one Executor resolves the conflicts.
* #13 The rebuild round's harness test gate handles the files its test commands write exactly
  like the main test gate: they are dropped (snapshot before, restore after), never committed
  under the Reviewer's PASS, never landed or pushed, gone from the worktree, on pass, on fail
  and on a stop during the gate. A chat file under a path the newest base ignores survives a
  test command that cleans that directory.

Real git everywhere (bare origin, the harness's shared clone, chat worktrees), fake CLIs and the
contract lander (tests/fake_lander.py). Nothing outside temporary directories is touched.

Run: ``python3 tests/test_refork_shape.py``.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness_tree.accounts import AccountPool  # noqa: E402
from harness_tree.config import HarnessConfig, StageConfig  # noqa: E402
from harness_tree.pipeline import (  # noqa: E402
    TURN_DONE,
    HarnessOrchestrator,
    SessionStore,
    _chat_slug,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_lander import ContractLander  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {detail}"), flush=True)


def _g(cwd: Path, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    full_env = dict(os.environ)
    full_env["GIT_TERMINAL_PROMPT"] = "0"
    if env:
        full_env.update(env)
    try:
        return subprocess.run(
            ["git", "-c", "commit.gpgsign=false", *args],
            cwd=str(cwd),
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

_NOTE = "Note from the harness"  # the rebuild note's opening words (_refork_note)


def _turn(
    orch: HarnessOrchestrator,
    model: str,
    session: str,
    text: str,
    *,
    history: list[str] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[str, str, list[str]]:
    """One request; ``history`` = earlier user messages (each followed by an assistant reply)."""
    messages: list[dict] = []
    for old in history or []:
        messages.append({"role": "user", "content": old})
        messages.append({"role": "assistant", "content": "ok"})
    messages.append({"role": "user", "content": text})
    reasoning: list[str] = []
    content: list[str] = []
    errors: list[str] = []
    for delta in orch.run_stream(model, messages, session_id=session, cancel_event=cancel_event):
        if delta.reasoning:
            reasoning.append(delta.reasoning)
        if delta.content:
            content.append(delta.content)
        if delta.is_error:
            errors.append(delta.error_text)
    return "".join(reasoning), "".join(content), errors


with tempfile.TemporaryDirectory(prefix="htree_rfs_") as td:
    td_p = Path(td)
    origin = td_p / "origin.git"
    _g(td_p, "init", "--quiet", "--bare", "-b", "v3.3", str(origin))
    seed = td_p / "seed"
    _g(td_p, "clone", "--quiet", str(origin), str(seed))
    for n in range(1, 10):
        (seed / f"f{n}.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    (seed / "snap.txt").write_text("snapshot v1\n", encoding="utf-8")  # a tracked file the test gate rewrites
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
    exec_log = td_p / "exec.jsonl"
    rev_log = td_p / "rev.jsonl"
    gate_log = td_p / "gate.jsonl"
    gate_fail_on = td_p / "gate_fail_on"  # a sha: the test command fails when HEAD is that commit
    gate_clean = td_p / "gate_clean"  # exists: the test command also deletes logs/ (a cleanup)
    gate_ign = td_p / "gate_ign"  # {"append": path, "delete": path}: a test log written, a file cleaned
    (bins / "codex").write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'rfs-plan'}), flush=True)\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': 'Plan: do it.'}}), flush=True)\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 5, 'output_tokens': 5}}), flush=True)\n",
        encoding="utf-8",
    )
    # Executor: logs model / parallel branch / HEAD, resolves conflict markers (both sides kept),
    # SWAP=<file>:<old>:<new> (not in branch 'Exec B'), FEATURE=<name> (branch 'Exec B' writes
    # <name>_b.txt, everyone else <name>.txt), LOG=<name> (logs/<name>.txt), IGN=<dir>/<name>
    # (<dir>/<name>.txt), STRICT (strict.txt).
    (bins / "agy").write_text(
        "#!/usr/bin/env python3\n"
        "import json, re, subprocess, sys\n"
        "from pathlib import Path\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "model = sys.argv[sys.argv.index('--model') + 1]\n"
        "def emit(text, cid):\n"
        "    print(json.dumps({'event': 'init', 'init': {'conversation_id': cid}}), flush=True)\n"
        "    print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'text_delta': text}}), flush=True)\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'conversation_id': cid}}), flush=True)\n"
        "if '--mode' in sys.argv:\n"
        "    emit('[FORWARD_TO_TREE]', 'rfs-gate')\n"
        "    sys.exit(0)\n"
        "req = prompt.split('User Request:')[-1]\n"
        "bm = re.search(r\"parallel branch '([^']+)'\", prompt)\n"
        "branch = bm.group(1) if bm else ''\n"
        "head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()\n"
        f"with open({str(exec_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'model': model, 'branch': branch, 'head': head, 'cwd': str(Path.cwd()),\n"
        "                         'note': " + repr(_NOTE) + " in prompt, 'prompt': prompt}) + '\\n')\n"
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
        "        if mode != 'base':\n"
        "            out.append(line)\n"
        "    path.write_text('\\n'.join(out), encoding='utf-8')\n"
        "for f in subprocess.run(['git', 'ls-files'], capture_output=True, text=True).stdout.split():\n"
        "    p = Path(f)\n"
        "    try:\n"
        "        text = p.read_text(encoding='utf-8')\n"
        "    except (OSError, UnicodeDecodeError):\n"
        "        continue\n"
        "    if '\\n<<<<<<<' in '\\n' + text:\n"
        "        resolve(p)\n"
        "if branch != 'Exec B':\n"
        "    for sw in re.finditer(r'SWAP=([\\w.]+):([\\w-]+):([\\w-]+)', req):\n"
        "        p = Path(sw.group(1))\n"
        "        lines = p.read_text(encoding='utf-8').split('\\n')\n"
        "        p.write_text('\\n'.join(sw.group(3) if l == sw.group(2) else l for l in lines), encoding='utf-8')\n"
        "for m in re.finditer(r'FEATURE=(\\w+)', req):\n"
        "    name = m.group(1) + ('_b' if branch == 'Exec B' else '')\n"
        "    Path(name + '.txt').write_text(name + '\\n', encoding='utf-8')\n"
        "for m in re.finditer(r'LOG=(\\w+)', req):\n"
        "    Path('logs').mkdir(exist_ok=True)\n"
        "    Path('logs', m.group(1) + '.txt').write_text('log ' + m.group(1) + '\\n', encoding='utf-8')\n"
        "for m in re.finditer(r'IGN=(\\w+)/(\\w+)', req):\n"
        "    Path(m.group(1)).mkdir(exist_ok=True)\n"
        "    Path(m.group(1), m.group(2) + '.txt').write_text('ign ' + m.group(2) + '\\n', encoding='utf-8')\n"
        "if 'STRICT' in req:\n"
        "    Path('strict.txt').write_text('strict\\n', encoding='utf-8')\n"
        "emit('Executed.', 'rfs-exec')\n",
        encoding="utf-8",
    )
    # Reviewer: logs model / parallel branch / rebuild note; PASS, except model 'sonnet' (the
    # strict reviewer) FAILs rebuilt work (rebuild note in its prompt) when strict.txt is there,
    # and model 'opus-flaky' crashes on rebuilt work (its stage falls back to claude/opus).
    # UNSTAGE in the request: the Reviewer runs `git reset` (takes everything out of the index).
    (bins / "claude").write_text(
        "#!/usr/bin/env python3\n"
        "import json, re, subprocess, sys\n"
        "from pathlib import Path\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "model = sys.argv[sys.argv.index('--model') + 1]\n"
        "bm = re.search(r\"parallel branch '([^']+)'\", prompt)\n"
        "note = " + repr(_NOTE) + " in prompt\n"
        f"with open({str(rev_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'model': model, 'branch': bm.group(1) if bm else '', 'note': note,\n"
        "                         'cwd': str(Path.cwd()), 'prompt': prompt}) + '\\n')\n"
        "if model == 'opus-flaky' and note:\n"
        "    sys.stderr.write('reviewer crashed\\n')\n"
        "    sys.exit(3)\n"
        "if 'UNSTAGE' in prompt.split('User Request:')[-1]:\n"
        "    subprocess.run(['git', 'reset', '-q'])\n"
        "strict = model == 'sonnet' and note and Path('strict.txt').exists()\n"
        "out = 'Reviewed.\\nHARNESS_REVIEW: ' + ('FAIL - the rebuilt strict work is not acceptable' if strict else 'PASS')\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 'rfs-rev'}), flush=True)\n"
        "print(json.dumps({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': out}}}), flush=True)\n"
        "print(json.dumps({'type': 'result', 'session_id': 'rfs-rev', 'is_error': False, 'result': out}), flush=True)\n",
        encoding="utf-8",
    )
    for fake in bins.iterdir():
        fake.chmod(0o755)

    # The harness test command: writes an untracked file, a file in a new directory and rewrites a
    # tracked file (coverage output, generated code, updated snapshots), optionally cleans logs/
    # or appends to / deletes the files gate_ign names, logs where it ran, and fails when HEAD is
    # the commit named in gate_fail_on.
    gate_py = td_p / "gate.py"
    gate_py.write_text(
        "import json, os, shutil, subprocess, sys\n"
        "from pathlib import Path\n"
        "head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()\n"
        "Path('test-artifact.txt').write_text('artifact\\n', encoding='utf-8')\n"
        "Path('gen').mkdir(exist_ok=True)\n"
        "Path('gen', 'out.txt').write_text('generated\\n', encoding='utf-8')\n"
        "snap = Path('snap.txt')\n"
        "if snap.exists():\n"
        "    snap.write_text(snap.read_text(encoding='utf-8') + 'updated by the test run\\n', encoding='utf-8')\n"
        f"if Path({str(gate_clean)!r}).exists():\n"
        "    shutil.rmtree('logs', ignore_errors=True)\n"
        f"ign = Path({str(gate_ign)!r})\n"
        "if ign.exists():\n"
        "    todo = json.loads(ign.read_text(encoding='utf-8'))\n"
        "    target = Path(todo['append'])\n"
        "    if target.exists():\n"
        "        target.write_text(target.read_text(encoding='utf-8') + 'test log line\\n', encoding='utf-8')\n"
        "    Path(todo['delete']).unlink(missing_ok=True)\n"
        f"fail_on = Path({str(gate_fail_on)!r})\n"
        "failing = fail_on.exists() and fail_on.read_text(encoding='utf-8').strip() == head\n"
        f"with open({str(gate_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'head': head, 'cwd': os.getcwd(), 'failing': failing}) + '\\n')\n"
        "sys.exit(1 if failing else 0)\n",
        encoding="utf-8",
    )
    gate_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(gate_py))}"

    planner = StageConfig(name="Planner", provider="codex", model="gpt-6.3-astra", effort="xhigh", mode="plan", sandbox="read-only")
    executor = StageConfig(name="Executor", provider="agy", model="gemini-4-neon-xhigh", effort="xhigh", mode="exec", sandbox="workspace-write")
    reviewer = StageConfig(name="Reviewer", provider="claude", model="opus", effort="max", mode="review", sandbox="workspace-write")
    # One review stage with two parallel reviewers (all must PASS). The group's own fields are
    # what a non-parallel run of the stage would use: Reviewer A's model.
    reviewers = StageConfig(
        name="Reviewers", provider="claude", model="opus", effort="max", mode="review", sandbox="workspace-write",
        branches=[
            StageConfig(name="Rev A", provider="claude", model="opus", effort="max", mode="review", sandbox="workspace-write"),
            StageConfig(name="Rev B", provider="claude", model="sonnet", effort="max", mode="review", sandbox="workspace-write"),
        ],
    )
    # One exec stage with two parallel Executors; the group names a model of its own, so a run
    # of the group itself (instead of its first branch) is visible on the CLI's command line.
    builders = StageConfig(
        name="Builders", provider="agy", model="gemini-4-neon-group", effort="xhigh", mode="exec", sandbox="workspace-write",
        branches=[
            StageConfig(name="Exec A", provider="agy", model="gemini-4-neon-a", effort="xhigh", mode="exec", sandbox="workspace-write"),
            StageConfig(name="Exec B", provider="agy", model="gemini-4-neon-b", effort="xhigh", mode="exec", sandbox="workspace-write"),
        ],
    )
    # A Reviewer whose provider crashes on the rebuilt work: the stage falls back to claude/opus,
    # and that retry starts from the stage's start state (restore_worktree_state resets the index).
    reviewer_fb = StageConfig(
        name="Reviewer", provider="claude", model="opus-flaky", effort="max", mode="review", sandbox="workspace-write",
        fallback_providers=[{"provider": "claude", "model": "opus"}],
    )
    cfg = HarnessConfig(
        readonly_sandbox="off",
        workspace_dir=main_repo,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="auto",
        land_wait_s=30.0,
        refork_rounds=2,
        cli_commands={name: str(bins / name) for name in ("codex", "agy", "claude")},
        pipelines={
            "tree": [planner, executor, reviewer],
            "par-rev": [planner, executor, reviewers],
            "par-exec": [planner, builders, reviewer],
            "fb-tree": [planner, executor, reviewer_fb],
        },
    )

    orch = HarnessOrchestrator(
        cfg,
        AccountPool(cfg.state_dir / "accounts.json", auth_root=cfg.state_dir / "auth"),
        SessionStore(cfg.sessions_state_path),
    )
    wt_root = cfg.resolved_worktree_root
    lander = ContractLander(cfg.land_queue_dir, main_repo, td_p / "land-tmp").start()

    def _wt(sid: str) -> Path:
        return wt_root / _chat_slug(sid)

    def _reqs(sid: str) -> list[dict]:
        return [req for req in lander.seen if req.get("session") == _chat_slug(sid)]

    def _show(ref: str, path: str) -> subprocess.CompletedProcess:
        return _g(origin, "show", f"{ref}:{path}")

    def _origin(path: str) -> str:
        return _show("v3.3", path).stdout

    def _lines(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _head(sid: str) -> str:
        return _g(_wt(sid), "rev-parse", "HEAD").stdout.strip()

    def _both(n: int) -> str:
        return f"one\nbase-two-{n}\nchat-two\nthree\n"

    def _gate_files_absent(ref_or_wt: str | Path) -> list[str]:
        """What of the test command's writes is in a commit (origin ref) or a worktree ([] = none)."""
        found: list[str] = []
        if isinstance(ref_or_wt, Path):
            for rel in ("test-artifact.txt", "gen/out.txt"):
                if (ref_or_wt / rel).exists():
                    found.append(rel)
            snap = ref_or_wt / "snap.txt"
            if not snap.is_file() or snap.read_text(encoding="utf-8") != "snapshot v1\n":
                found.append("snap.txt changed")
            return found
        for rel in ("test-artifact.txt", "gen/out.txt"):
            if _show(ref_or_wt, rel).returncode == 0:
                found.append(rel)
        if _show(ref_or_wt, "snap.txt").stdout != "snapshot v1\n":
            found.append("snap.txt changed")
        return found

    def _commit_has(sha: str, path: str) -> bool:
        return _g(main_repo, "cat-file", "-e", f"{sha}:{path}").returncode == 0

    real_attempts = HarnessOrchestrator._run_stage_attempts

    try:
        # ------------------------------------------------------------ A. parallel reviewers: deferred, then all run
        tip_a = _base_push(_two(1, "base-two-1"), "base: f1")
        msg_a = "SWAP=f1.txt:two:chat-two FEATURE=s_rev"
        revs0 = len(_lines(rev_log))
        execs0 = len(_lines(exec_log))
        ra, ca, ea = _turn(orch, "par-rev", "s-rev", msg_a)
        sa = orch.sessions.get("s-rev")
        new_revs = _lines(rev_log)[revs0:]
        new_execs = _lines(exec_log)[execs0:]
        check(
            "A1. one review stage with 2 parallel reviewers: the conflicted work is rebuilt but not resolved "
            "or reviewed in-turn (no Executor or Reviewer after the rebuild, no second land request, "
            "nothing landed): it waits for the next full-tree turn",
            "↻ Rebuilt hermes/s-rev" in ca and "2 parallel reviewers" in ra and "runs with the next full-tree turn" in ra
            and len(_reqs("s-rev")) == 1 and sa.get("last_land_status") == "reforked" and sa.get("refork_state") == "applied"
            and sa.get("refork_tip") == tip_a and _head("s-rev") == tip_a
            and len(new_execs) == 1 and sorted(r["branch"] for r in new_revs) == ["Rev A", "Rev B"]
            and "<<<<<<<" in (_wt("s-rev") / "f1.txt").read_text(encoding="utf-8")
            and _origin("f1.txt") == "one\nbase-two-1\nthree\n" and _origin("s_rev.txt") == ""
            and orch.turn_states.load("s-rev").get("status") == TURN_DONE,
            ra[-500:] + ca[-700:] + repr(ea) + repr([(r["branch"], r["model"]) for r in new_revs])
            + repr(len(new_execs)) + repr({k: sa.get(k) for k in ("last_land_status", "refork_state")})
            + repr(len(_reqs("s-rev"))),
        )
        revs1 = len(_lines(rev_log))
        ra2, ca2, ea2 = _turn(orch, "par-rev", "s-rev", "continue", history=[msg_a])
        sa2 = orch.sessions.get("s-rev")
        cont_revs = _lines(rev_log)[revs1:]
        check(
            "A2. `continue` runs the full tree on the rebuilt branch: both parallel reviewers (Rev A opus, "
            "Rev B sonnet) review it, each told about the rebuild, then it lands with both sides",
            "✓ Landed on v3.3" in ca2
            and sorted((r["branch"], r["model"]) for r in cont_revs) == [("Rev A", "opus"), ("Rev B", "sonnet")]
            and all(r["note"] for r in cont_revs)
            and _origin("f1.txt") == _both(1) and _origin("s_rev.txt") == "s_rev\n" and len(_reqs("s-rev")) == 2
            and sa2.get("last_land_status") == "landed" and not sa2.get("refork_tip"),
            ra2[-400:] + ca2[-700:] + repr(ea2) + repr([(r["branch"], r["model"], r["note"]) for r in cont_revs]),
        )

        # The deferral is what keeps a reviewer that would FAIL the rebuilt work from being skipped.
        _base_push(_two(2, "base-two-2"), "base: f2")
        msg_s = "SWAP=f2.txt:two:chat-two FEATURE=s_strict STRICT"
        rs, cs, es = _turn(orch, "par-rev", "s-strict", msg_s)
        ss = orch.sessions.get("s-strict")
        revs2 = len(_lines(rev_log))
        rs2, cs2, es2 = _turn(orch, "par-rev", "s-strict", "continue", history=[msg_s])
        ss2 = orch.sessions.get("s-strict")
        strict_revs = _lines(rev_log)[revs2:]
        check(
            "A3. a parallel reviewer that FAILs the rebuilt work keeps it off the base: deferred in-turn, "
            "then Rev B's FAIL on `continue` pushes the branch instead of landing it",
            "↻ Rebuilt hermes/s-strict" in cs and len(_reqs("s-strict")) == 2 and ss.get("last_land_status") == "reforked"
            and sorted(r["branch"] for r in strict_revs) == ["Rev A", "Rev B"]
            and _reqs("s-strict")[-1]["verdict"] == "FAIL" and "✓ Landed on v3.3" not in cs2
            and ss2.get("last_land_status") == "branch_pushed"
            and _origin("f2.txt") == "one\nbase-two-2\nthree\n" and _origin("s_strict.txt") == "",
            cs[-500:] + rs2[-300:] + cs2[-600:] + repr(es2) + repr([r["branch"] for r in strict_revs])
            + repr([(q.get("verdict"), q.get("head_sha", "")[:7]) for q in _reqs("s-strict")])
            + repr({k: ss2.get(k) for k in ("last_land_status",)}),
        )

        # ------------------------------------------------------------ B. parallel exec stage: one Executor resolves
        tip_b = _base_push(_two(3, "base-two-3"), "base: f3")
        msg_b = "SWAP=f3.txt:two:chat-two FEATURE=s_exec"
        seen_b: list[dict] = []

        def _attempts_b(self, stage, **kw):
            rec = self.turn_states.load("s-exec")
            if str(rec.get("stage_name") or "").startswith("Rebuild on"):
                seen_b.append({"stage": stage.name, "branches": len(stage.branches), "record": rec.get("stage_name"),
                               "mode": stage.mode})
            return (yield from real_attempts(self, stage, **kw))

        orch._run_stage_attempts = types.MethodType(_attempts_b, orch)
        execs1 = len(_lines(exec_log))
        try:
            rb, cb, eb = _turn(orch, "par-exec", "s-exec", msg_b)
        finally:
            del orch._run_stage_attempts
        b_execs = _lines(exec_log)[execs1:]
        first = [e for e in b_execs if e["head"] != tip_b]
        rebuilt = [e for e in b_execs if e["head"] == tip_b]
        round_log = rb.split("Rebuild round 1", 1)[-1] if "Rebuild round 1" in rb else ""
        check(
            "B1. baseline: the turn's own exec stage ran its two Executors in parallel",
            sorted((e["branch"], e["model"]) for e in first) == [("Exec A", "gemini-4-neon-a"), ("Exec B", "gemini-4-neon-b")],
            repr([(e["branch"], e["model"], e["head"][:7]) for e in b_execs]),
        )
        check(
            "B2. in the in-turn rebuild round exactly one Executor resolves the conflicts: the exec stage's "
            "first branch (Exec A, its model, its name on the RUNNING record), not the group and not both",
            "↻ Rebuilt hermes/s-exec" in cb and len(rebuilt) == 1 and rebuilt[0]["model"] == "gemini-4-neon-a"
            and rebuilt[0]["branch"] == "" and rebuilt[0]["note"] and rebuilt[0]["cwd"] == str(_wt("s-exec"))
            and [s for s in seen_b if s["mode"] == "exec"] == [
                {"stage": "Exec A", "branches": 0, "record": "Rebuild on v3.3 · Exec A", "mode": "exec"}
            ]
            and "parallel branches" not in round_log,
            rb[-600:] + repr([(e["branch"], e["model"], e["head"][:7]) for e in rebuilt]) + repr(seen_b),
        )
        check(
            "B3. ...then the single Reviewer passes it and it lands in the same turn with both sides "
            "(Exec B's file from the parallel stage included)",
            "✓ Landed on v3.3" in cb and len(_reqs("s-exec")) == 2 and _origin("f3.txt") == _both(3)
            and _origin("s_exec.txt") == "s_exec\n" and _origin("s_exec_b.txt") == "s_exec_b\n"
            and [s["stage"] for s in seen_b if s["mode"] == "review"] == ["Reviewer"],
            cb[-600:] + repr(eb) + repr(_g(origin, "ls-tree", "--name-only", "v3.3").stdout),
        )

        # ------------------------------------------------------------ C. rebuild-round test gate passes
        cfg.test_commands = [gate_cmd]
        try:
            tip_c = _base_push(_two(4, "base-two-4"), "base: f4")
            gates0 = len(_lines(gate_log))
            rc_, cc, ec = _turn(orch, "tree", "s-gate", "SWAP=f4.txt:two:chat-two FEATURE=s_gate")
            c_gates = _lines(gate_log)[gates0:]
            reqs_c = _reqs("s-gate")
            rebuilt_c = reqs_c[-1]["head_sha"] if len(reqs_c) == 2 else ""
            check(
                "C1. the rebuild round's test gate ran on the rebuilt branch (after the main gate of the turn)",
                len(c_gates) == 2 and c_gates[0]["head"] != tip_c and c_gates[1]["head"] == tip_c
                and all(g["cwd"] == str(_wt("s-gate")) for g in c_gates)
                and "✓ Harness test gate passed on the rebuilt branch" in cc,
                repr([(g["head"][:7], g["cwd"]) for g in c_gates]) + cc[-500:],
            )
            check(
                "C2. files that test run wrote (an untracked file, a new directory, a rewritten tracked file) "
                "are in neither the rebuilt commit nor v3.3, and gone from the worktree; the rebuilt work lands",
                "✓ Landed on v3.3" in cc and bool(rebuilt_c) and _origin("f4.txt") == _both(4) and _origin("s_gate.txt") == "s_gate\n"
                and not _commit_has(rebuilt_c, "test-artifact.txt") and not _commit_has(rebuilt_c, "gen/out.txt")
                and _g(main_repo, "show", f"{rebuilt_c}:snap.txt").stdout == "snapshot v1\n"
                and _gate_files_absent("v3.3") == [] and _gate_files_absent(_wt("s-gate")) == []
                and _g(_wt("s-gate"), "status", "--porcelain").stdout.strip() == "",
                cc[-600:] + repr(ec) + repr(_gate_files_absent("v3.3")) + repr(_gate_files_absent(_wt("s-gate")))
                + repr(_g(_wt("s-gate"), "status", "--porcelain").stdout),
            )

            # ------------------------------------------------------------ D. rebuild-round test gate fails
            tip_d = _base_push(_two(5, "base-two-5"), "base: f5")
            gate_fail_on.write_text(tip_d + "\n", encoding="utf-8")  # fails on the rebuilt branch only
            gates1 = len(_lines(gate_log))
            rd, cd, ed = _turn(orch, "tree", "s-gfail", "SWAP=f5.txt:two:chat-two FEATURE=s_gfail")
            d_gates = [g for g in _lines(gate_log)[gates1:] if g["cwd"] == str(_wt("s-gfail"))]
            reqs_d = _reqs("s-gfail")
            pushed = f"hermes/{_chat_slug('s-gfail')}"
            sd = orch.sessions.get("s-gfail")
            check(
                "D1. the rebuild round's test gate fails on the rebuilt branch: the commit is FAIL and only "
                "pushed (not landed), with the gate failure as a blocker",
                len(d_gates) == 2 and not d_gates[0]["failing"] and d_gates[1]["failing"] and d_gates[1]["head"] == tip_d
                and "✗ Harness test gate failed on the rebuilt branch" in cd and len(reqs_d) == 2
                and reqs_d[-1]["verdict"] == "FAIL" and sd.get("last_land_status") == "branch_pushed"
                and "harness test gate failed after the rebuild" in str(sd.get("land_blockers") or "")
                and _origin("f5.txt") == "one\nbase-two-5\nthree\n" and _origin("s_gfail.txt") == "",
                cd[-600:] + repr(ed) + repr([(g["head"][:7], g["failing"]) for g in d_gates])
                + repr([q.get("verdict") for q in reqs_d]) + repr({k: sd.get(k) for k in ("last_land_status", "land_blockers")}),
            )
            check(
                "D2. ...and what that failing test run wrote is in neither the pushed rebuilt commit nor v3.3, "
                "and gone from the worktree",
                len(reqs_d) == 2 and _g(origin, "rev-parse", pushed).stdout.strip() == reqs_d[-1]["head_sha"]
                and _show(pushed, "f5.txt").stdout == _both(5) and _gate_files_absent(pushed) == []
                and _gate_files_absent("v3.3") == [] and _gate_files_absent(_wt("s-gfail")) == []
                and _g(_wt("s-gfail"), "status", "--porcelain").stdout.strip() == "",
                repr(_gate_files_absent(pushed)) + repr(_gate_files_absent(_wt("s-gfail")))
                + repr(_g(_wt("s-gfail"), "status", "--porcelain").stdout),
            )
            gate_fail_on.unlink()

            # ------------------------------------------------------------ E. stop during the rebuild-round test gate
            tip_e = _base_push(_two(6, "base-two-6"), "base: f6")
            stop = threading.Event()
            real_one = HarnessOrchestrator._run_one_test

            def _one_then_stop(self, cmd, cwd, env, timeout, cancel_event, *, quiet=False):
                item = yield from real_one(self, cmd, cwd, env, timeout, cancel_event, quiet=quiet)
                if Path(cwd) == _wt("s-gstop") and _g(Path(cwd), "rev-parse", "HEAD").stdout.strip() == tip_e:
                    stop.set()  # Stop pressed while the rebuild round's test command ran
                return item

            msg_e = "SWAP=f6.txt:two:chat-two FEATURE=s_gstop"
            orch._run_one_test = types.MethodType(_one_then_stop, orch)
            gates2 = len(_lines(gate_log))
            try:
                re_, ce, ee = _turn(orch, "tree", "s-gstop", msg_e, cancel_event=stop)
            finally:
                del orch._run_one_test
            e_gates = _lines(gate_log)[gates2:]
            se = orch.sessions.get("s-gstop")
            wt_e = _wt("s-gstop")
            dirty_e = sorted(_g(wt_e, "status", "--porcelain").stdout.split("\n"))
            check(
                "E1. a stop during the rebuild round's test gate commits nothing and drops what the test run "
                "wrote; the rebuilt work stays uncommitted on the base for the next message",
                stop.is_set() and len(e_gates) == 2 and e_gates[1]["head"] == tip_e and len(_reqs("s-gstop")) == 1
                and se.get("last_land_status") == "reforked" and _head("s-gstop") == tip_e
                and _gate_files_absent(wt_e) == [] and (wt_e / "f6.txt").read_text(encoding="utf-8") == _both(6)
                and (wt_e / "s_gstop.txt").is_file()
                and orch.turn_states.load("s-gstop").get("status") == TURN_DONE,
                re_[-400:] + ce[-500:] + repr(ee) + repr(dirty_e) + repr(_gate_files_absent(wt_e))
                + repr({k: se.get(k) for k in ("last_land_status", "refork_state")}) + repr(len(_reqs("s-gstop"))),
            )
            re2, ce2, ee2 = _turn(orch, "tree", "s-gstop", "continue", history=[msg_e])
            check(
                "E2. `continue` finishes it: it lands with both sides and none of the test runs' files",
                "✓ Landed on v3.3" in ce2 and _origin("f6.txt") == _both(6)
                and _origin("s_gstop.txt") == "s_gstop\n" and _gate_files_absent("v3.3") == []
                and _gate_files_absent(wt_e) == [],
                re2[-300:] + ce2[-600:] + repr(ee2) + repr(_gate_files_absent("v3.3")),
            )

            # ------------------------------------------------------------ F. a test cleanup vs a newly ignored chat file
            gate_clean.write_text("1\n", encoding="utf-8")
            tip_f = _base_push({".gitignore": "logs/\n", **_two(7, "base-two-7")}, "base: ignore logs/ and f7")
            gates3 = len(_lines(gate_log))
            rf, cf, ef = _turn(orch, "tree", "s-gign", "SWAP=f7.txt:two:chat-two LOG=r FEATURE=s_gign")
            f_gates = _lines(gate_log)[gates3:]
            check(
                "F. a test command that deletes logs/ in the rebuild round does not drop the chat's logs/r.txt "
                "(a path the newest base ignores): the gate's restore puts it back, it lands; the test run's "
                "own files do not",
                len(f_gates) == 2 and f_gates[1]["head"] == tip_f and "✓ Landed on v3.3" in cf
                and _origin("logs/r.txt") == "log r\n" and _origin("f7.txt") == _both(7) and _origin(".gitignore") == "logs/\n"
                and _gate_files_absent("v3.3") == [] and _gate_files_absent(_wt("s-gign")) == []
                and (_wt("s-gign") / "logs" / "r.txt").is_file(),
                rf[-400:] + cf[-600:] + repr(ef) + repr(_g(origin, "ls-tree", "-r", "--name-only", "v3.3").stdout),
            )
            gate_clean.unlink()

            # ------------------------------------------------------------ G. ... after the Reviewer stage retried
            gate_ign.write_text(json.dumps({"append": "out/g.txt", "delete": "out/h.txt"}), encoding="utf-8")
            tip_g = _base_push({".gitignore": "logs/\nout/\n", **_two(8, "base-two-8")}, "base: ignore out/ and f8")
            gates4 = len(_lines(gate_log))
            rg, cg, eg = _turn(orch, "fb-tree", "s-gfb", "SWAP=f8.txt:two:chat-two IGN=out/g IGN=out/h FEATURE=s_gfb UNSTAGE")
            g_gates = _lines(gate_log)[gates4:]
            round_g = rg.split("Rebuild round 1", 1)[-1] if "Rebuild round 1" in rg else ""
            check(
                "G. after the rebuild round's Reviewer fell back to another provider (that retry resets the "
                "index) and the Reviewer itself ran `git reset`, the round's test gate still neither commits what "
                "it wrote into the chat's files under a newly ignored path nor drops the file it deleted: both "
                "land as the chat wrote them",
                "falling back to claude / opus" in round_g and len(g_gates) == 2 and g_gates[1]["head"] == tip_g
                and "✓ Landed on v3.3" in cg and _origin("f8.txt") == _both(8)
                and _origin("out/g.txt") == "ign g\n" and _origin("out/h.txt") == "ign h\n"
                and _origin("s_gfb.txt") == "s_gfb\n" and _gate_files_absent("v3.3") == [],
                round_g[-700:] + cg[-500:] + repr(eg) + repr((_origin("out/g.txt"), _origin("out/h.txt")))
                + repr([(g["head"][:7]) for g in g_gates]),
            )

            # ------------------------------------------------------------ H. the same in the main gate of a later turn
            # A rebuild deferred to the next writing turn (no in-turn rounds): that turn's Reviewer
            # falls back too, and its main test gate must treat the rebuilt ignored files the same way.
            gate_ign.write_text(json.dumps({"append": "keep/g.txt", "delete": "keep/h.txt"}), encoding="utf-8")
            tip_h = _base_push({".gitignore": "logs/\nout/\nkeep/\n", **_two(9, "base-two-9")}, "base: ignore keep/ and f9")
            msg_h = "SWAP=f9.txt:two:chat-two IGN=keep/g IGN=keep/h FEATURE=s_gmain"
            cfg.refork_rounds = 0
            try:
                _rh, ch, eh = _turn(orch, "fb-tree", "s-gmain", msg_h)
            finally:
                cfg.refork_rounds = 2
            gates5 = len(_lines(gate_log))
            rh2, ch2, eh2 = _turn(orch, "fb-tree", "s-gmain", "FEATURE=s_gmain2 UNSTAGE", history=[msg_h])
            h_gates = _lines(gate_log)[gates5:]
            check(
                "H. the main test gate of the turn that finishes a deferred rebuild, after its Reviewer fell "
                "back to another provider and ran `git reset`, also keeps the test run out of the chat's files "
                "under a newly ignored path: both land as the chat wrote them",
                "⚠ Conflict with v3.3" in ch and len(_reqs("s-gmain")) == 2 and "↻ Rebuilt hermes/s-gmain" in ch2
                and "falling back to claude / opus" in rh2 and len(h_gates) == 1 and h_gates[0]["head"] == tip_h
                and "✓ Landed on v3.3" in ch2 and _origin("f9.txt") == _both(9)
                and _origin("keep/g.txt") == "ign g\n" and _origin("keep/h.txt") == "ign h\n"
                and _origin("s_gmain2.txt") == "s_gmain2\n" and _gate_files_absent("v3.3") == [],
                ch[-300:] + rh2[-700:] + ch2[-500:] + repr(eh2) + repr((_origin("keep/g.txt"), _origin("keep/h.txt")))
                + repr([g["head"][:7] for g in h_gates]) + repr(len(_reqs("s-gmain"))),
            )
        finally:
            cfg.test_commands = []
            gate_clean.unlink(missing_ok=True)
            gate_fail_on.unlink(missing_ok=True)
            gate_ign.unlink(missing_ok=True)
    finally:
        lander.close()


failed = [r for r in results if not r[1]]
print(f"\n{len(results) - len(failed)}/{len(results)} refork shape / test-gate checks passed.")
sys.exit(1 if failed else 0)
