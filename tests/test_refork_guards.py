#!/usr/bin/env python3
"""Rebuild after a land conflict: the lander contract, every eligibility guard, the exact merge
(the lander's base and ``from``, in a git that reads no repository config or attributes), the
per-side classification of conflicts, conflict-marker runs and the stop conditions of the loop.

Self-contained (real git repositories in a temp dir, no CLIs, no lander process): it calls
``_apply_land_result``, ``_refork_plan``, ``_refork_branch`` and ``_refork_rounds`` directly.
The functions of the rebuild that change the branch (``_refork_apply``, ``_resolve_round``) and
the commit/land step are replaced by recording fakes on the orchestrator instance. Section 4
runs the real ones (with a stage runner stand-in): crash recovery's 'already' decision and when
a resolution that left nothing may end as 'rebuilt_empty'.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness_tree import landing  # noqa: E402
from harness_tree.accounts import AccountPool  # noqa: E402
from harness_tree.config import HarnessConfig, StageConfig  # noqa: E402
from harness_tree.pipeline import HarnessOrchestrator, SessionStore, _ChatTurn  # noqa: E402
from harness_tree.projectors import StreamDelta  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {detail}"))


_ID = {
    "GIT_AUTHOR_NAME": "T",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "T",
    "GIT_COMMITTER_EMAIL": "t@example.com",
    "GIT_CONFIG_GLOBAL": os.devnull,
}


def g(cwd: Path, *args: str, input_text: str | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(_ID)
    return subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args],
        cwd=str(cwd),
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def sha(cwd: Path, rev: str) -> str:
    return g(cwd, "rev-parse", rev).stdout.strip()


def commit(cwd: Path, files: dict[str, Any], msg: str) -> str:
    """Write (str/bytes) or delete (None) files in ``cwd`` and commit them."""
    for path, data in files.items():
        target = cwd / path
        if data is None:
            g(cwd, "rm", "-q", "-r", "--", path)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            target.write_bytes(data)
        else:
            target.write_text(data, encoding="utf-8")
        g(cwd, "add", "--", path)
    g(cwd, "commit", "-q", "--allow-empty", "-m", msg)
    return sha(cwd, "HEAD")


def blob(cwd: Path, tree: str, path: str) -> str | None:
    proc = g(cwd, "cat-file", "-p", f"{tree}:{path}")
    return proc.stdout if proc.returncode == 0 else None


def drive(gen: Any) -> tuple[Any, str, str]:
    """Run a StreamDelta generator: (its return value, content, reasoning)."""
    content: list[str] = []
    reasoning: list[str] = []
    while True:
        try:
            delta = next(gen)
        except StopIteration as stop:
            return stop.value, "".join(content), "".join(reasoning)
        if isinstance(delta, StreamDelta):
            content.append(delta.content or "")
            reasoning.append(delta.reasoning or "")


def forge_commit_graph(repo: Path, commit_sha: str, *, parent1: int | None = None, parent2: int | None = None) -> bool:
    """Rewrite one commit's parent fields in the repository's commit-graph file (what an agent
    with write access to the object store can do). 0x70000000 = no parent."""
    path = repo / ".git" / "objects" / "info" / "commit-graph"
    data = bytearray(path.read_bytes())
    count = data[6]
    chunks: dict[bytes, int] = {}
    for k in range(count + 1):
        off = 8 + 12 * k
        chunks[bytes(data[off : off + 4])] = struct.unpack(">Q", bytes(data[off + 4 : off + 12]))[0]
    oidl, cdat = chunks.get(b"OIDL"), chunks.get(b"CDAT")
    if oidl is None or cdat is None:
        return False
    oids = [bytes(data[oidl + 20 * i : oidl + 20 * i + 20]) for i in range((cdat - oidl) // 20)]
    try:
        idx = oids.index(bytes.fromhex(commit_sha))
    except ValueError:
        return False
    entry = cdat + 36 * idx
    if parent1 is not None:
        data[entry + 20 : entry + 24] = struct.pack(">I", parent1)
    if parent2 is not None:
        data[entry + 24 : entry + 28] = struct.pack(">I", parent2)
    data[-20:] = hashlib.sha1(bytes(data[:-20])).digest()
    os.chmod(path, 0o644)
    path.write_bytes(bytes(data))
    return True


# ---------------------------------------------------------------- 1. landing helpers

with tempfile.TemporaryDirectory(prefix="rfg_unit_") as td:
    repo = Path(td)
    (repo / "m.txt").write_text("<<<<<<<<<<< a\nx\n===========\ny\n>>>>>>>>>>> b\n", encoding="utf-8")
    (repo / "crlf.txt").write_bytes(b"<<<<<<<\r\nx\r\n=======\r\ny\r\n>>>>>>>\r\n")
    (repo / "six.txt").write_text("<<<<<< a\nx\n>>>>>> b\n", encoding="utf-8")
    (repo / "mid.txt").write_text("a <<<<<<< b\nc >>>>>>> d\n", encoding="utf-8")
    check(
        "marker_files: runs of 7 or more (conflict-marker-size), bare CRLF markers; 6 or mid-line never",
        landing.marker_files(repo, ["m.txt", "crlf.txt", "six.txt", "mid.txt"]) == ["m.txt", "crlf.txt"],
        repr(landing.marker_files(repo, ["m.txt", "crlf.txt", "six.txt", "mid.txt"])),
    )
    g(repo, "init", "-q", "-b", "main")
    (repo / "keep.txt").write_text("k\n", encoding="utf-8")
    g(repo, "add", "keep.txt")
    g(repo, "commit", "-q", "-m", "init")
    (repo / "long.md").write_text("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< ours\na\n" + "=" * 32 + "\nb\n" + ">" * 32 + " theirs\n", encoding="utf-8")
    g(repo, "add", "long.md")
    check(
        "conflict_marker_paths: 32-character marker runs in staged lines are found",
        landing.conflict_marker_paths(repo) == ["long.md"],
        repr(landing.conflict_marker_paths(repo)),
    )
    check(
        "is_full_sha: 40 or 64 lowercase hex only",
        landing.is_full_sha("a" * 40) and landing.is_full_sha("b" * 64) and not landing.is_full_sha("a" * 39)
        and not landing.is_full_sha("A" * 40) and not landing.is_full_sha(None) and not landing.is_full_sha("a" * 41),
    )


# ---------------------------------------------------------------- 2. end to end on real repositories

with tempfile.TemporaryDirectory(prefix="rfg_") as td:
    td_p = Path(td)
    main_repo = td_p / "v3"
    g(td_p, "init", "-q", "-b", "v3.3", str(main_repo))
    fork = commit(
        main_repo,
        {"f.txt": "one\ntwo\nthree\n", "notes.txt": "n1\n", "bd.txt": "bd\n", "cd.txt": "cd\n", "img.bin": b"\x00\x01ORIG"},
        "init",
    )
    wt_root = td_p / "wt"
    wt_root.mkdir()
    stage = StageConfig(name="Reviewer", provider="claude", model="opus", effort="max", mode="review", sandbox="workspace-write")
    cfg = HarnessConfig(
        readonly_sandbox="off",
        workspace_dir=main_repo,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="auto",
        pipelines={"rf-tree": [stage]},
    )
    orch = HarnessOrchestrator(
        cfg,
        AccountPool(cfg.state_dir / "accounts.json", auth_root=cfg.state_dir / "auth"),
        SessionStore(cfg.sessions_state_path),
    )

    def base_commit(files: dict[str, Any], msg: str, parent: str) -> str:
        """A commit on the real base (a detached worktree: the shared repo's refs stay as they are)."""
        side = td_p / f"base-{os.urandom(3).hex()}"
        g(main_repo, "worktree", "add", "-q", "--detach", str(side), parent)
        try:
            return commit(side, files, msg)
        finally:
            g(main_repo, "worktree", "remove", "--force", str(side))

    def chat(slug: str, start: str) -> tuple[_ChatTurn, Path]:
        wt = wt_root / slug
        g(main_repo, "worktree", "add", "-q", "-b", f"hermes/{slug}", str(wt), start)
        turn = _ChatTurn(
            session_id=slug, slug=slug, branch=f"hermes/{slug}", worktree_path=wt, main_dir=main_repo, cwd=wt,
            base_branch="v3.3",
        )
        orch.sessions.update(
            slug, worktree=str(wt), branch=f"hermes/{slug}", base_branch="v3.3", fork_sha=start, head_sha="",
            last_land_status="",
        )
        return turn, wt

    def answer(slug: str, head: str, *, reason: Any = "merge", base: Any = "", from_: Any = "", status: str = "conflict",
               message: str = "does not merge cleanly into v3.3", refreshed: Any = True, **extra: Any) -> None:
        """The lander's answer for ``head`` (a contract result), applied as the harness does."""
        orch.sessions.update(slug, head_sha=head, last_land_status="queued", land_head=head)
        result: dict[str, Any] = {"status": status, "head_sha": head, "message": message, "landed_sha": ""}
        if reason is not None:
            result["reason"] = reason
        if base is not None:
            result["base_sha"] = base
        if from_ is not None:
            result["from_sha"] = from_
        if refreshed is not None:
            result["refreshed"] = refreshed
        result.update(extra)
        orch._apply_land_result(slug, result)

    def plan_for(turn: _ChatTurn) -> tuple[dict[str, Any] | None, str, str]:
        return drive(orch._refork_plan(turn))

    # The base moves: B2 changes line 2 of f.txt (every chat below conflicts on it).
    b2 = base_commit({"f.txt": "one\nbase-two\nthree\n"}, "base: line 2", fork)

    # -- 2a. the contract fields
    t_c, wt_c = chat("rc", fork)
    h_c = commit(wt_c, {"f.txt": "one\nchat-two\nthree\n", "c.txt": "chat\n"}, "chat")
    answer("rc", h_c, base=b2, from_=fork)
    rec = orch.sessions.get("rc")
    check(
        "a 'conflict' answer records reason, base_sha, from_sha and refreshed",
        rec.get("land_reason") == "merge" and rec.get("land_base_sha") == b2 and rec.get("land_from_sha") == fork
        and rec.get("land_refreshed") == "1" and rec.get("last_land_status") == "conflict",
        repr({k: rec.get(k) for k in ("land_reason", "land_base_sha", "land_from_sha", "land_refreshed")}),
    )
    answer("rc", h_c, reason="rebase", base=b2[:12], from_=fork.upper(), refreshed=False)
    rec = orch.sessions.get("rc")
    check(
        "unknown reasons and malformed SHAs are stored as empty (never rebuilt on)",
        rec.get("land_reason") == "" and rec.get("land_base_sha") == "" and rec.get("land_from_sha") == ""
        and rec.get("land_refreshed") == "",
        repr({k: rec.get(k) for k in ("land_reason", "land_base_sha", "land_from_sha", "land_refreshed")}),
    )
    answer("rc", h_c, base=b2, from_=fork)
    orch._apply_land_result("rc", {"status": "conflict", "head_sha": fork, "reason": "push", "base_sha": fork}, superseded=True)
    rec_sup = orch.sessions.get("rc")
    answer("rc", h_c, status="branch_pushed", reason=None, base=None, from_=None, refreshed=None)
    rec = orch.sessions.get("rc")
    check(
        "a superseded answer leaves them alone; any other status clears them",
        rec_sup.get("land_reason") == "merge" and rec_sup.get("land_base_sha") == b2
        and all(rec.get(k) == "" for k in ("land_reason", "land_base_sha", "land_from_sha", "land_refreshed")),
        repr(rec_sup.get("land_reason")) + repr(rec),
    )
    refork_state = {
        "refork_state": "applied", "refork_head": h_c, "refork_tip": b2, "refork_from": fork, "refork_tree": "t",
        "refork_backup": "refs/hermes-prefork/rc/1", "refork_backup_sha": h_c, "refork_conflicts": '["f.txt"]',
        "refork_other": "[]", "refork_last": f"{h_c}:{b2}",
    }
    orch.sessions.update("rc", **refork_state)
    answer("rc", h_c, status="landed", reason=None, base=None, from_=None, refreshed=None, landed_sha=b2)
    rec = orch.sessions.get("rc")
    check(
        "'landed' clears every refork_* field",
        all(rec.get(k, "") == "" for k in refork_state),
        repr({k: rec.get(k) for k in refork_state}),
    )
    orch.sessions.update("rc", **dict(refork_state, refork_state="applying"))
    answer("rc", h_c, status="landed", reason=None, base=None, from_=None, refreshed=None, landed_sha=b2)
    rec = orch.sessions.get("rc")
    check(
        "... but never while a rebuild is half applied (the next attach recovers it)",
        rec.get("refork_state") == "applying" and rec.get("refork_backup_sha") == h_c,
        repr(rec.get("refork_state")),
    )
    orch.sessions.update("rc", **{k: "" for k in refork_state})

    # -- 2b. the happy path: exactly the lander's squash, nothing touched
    answer("rc", h_c, base=b2, from_=fork)
    plan, content, _ = plan_for(t_c)
    tree = (plan or {}).get("tree", "")
    f_txt = blob(main_repo, tree, "f.txt") if tree else ""
    check(
        "a content conflict on a newer base gives a plan: the lander's base and from, markers in the tree",
        plan is not None and plan["head"] == h_c and plan["base"] == b2 and plan["from"] == fork
        and plan["conflicts"] == ["f.txt"] and plan["other"] == [] and plan["already"] is False
        and plan["label"] == "origin/v3.3" and "<<<<<<< " in (f_txt or "") and "chat-two" in (f_txt or "")
        and "base-two" in (f_txt or "") and blob(main_repo, tree, "c.txt") == "chat\n" and not content,
        repr(plan) + content,
    )
    check(
        "planning changes nothing: HEAD, the worktree and the refs stay",
        sha(wt_c, "HEAD") == h_c and not g(wt_c, "status", "--porcelain").stdout.strip()
        and not g(main_repo, "for-each-ref", "refs/hermes-prefork/").stdout.strip(),
    )
    # An agent repoints the shared repo's origin/v3.3 at the chat's own head: never used.
    g(main_repo, "update-ref", "refs/remotes/origin/v3.3", h_c)
    plan_ref, content_ref, _ = plan_for(t_c)
    check(
        "an agent-written refs/remotes/origin/v3.3 is ignored: the plan is the lander's base",
        plan_ref is not None and plan_ref["base"] == b2 and plan_ref["tree"] == tree and plan_ref["already"] is False,
        repr(plan_ref) + content_ref,
    )
    g(main_repo, "update-ref", "-d", "refs/remotes/origin/v3.3")

    # -- 2c. reasons other than a content conflict
    answer("rc", h_c, reason="held", base=b2, from_="", message="it contains v3.3 up to abc1234, newer than def5678")
    plan, content, reasoning = plan_for(t_c)
    check(
        "held: no rebuild, the lander's hold stands (redo in a new chat)",
        plan is None and "Not rebuilding hermes/rc: the lander held it (it contains v3.3 up to abc1234" in content
        and "redo the work in a new chat" in content,
        content,
    )
    answer("rc", h_c, reason="push", base=b2, from_=fork, message="push to v3.3 failed twice (protected branch)")
    plan, content, reasoning = plan_for(t_c)
    check(
        "push: no rebuild, the push failure is named",
        plan is None and "the lander could not push to v3.3: push to v3.3 failed twice (protected branch)" in content,
        content,
    )
    answer("rc", h_c, reason=None, base=None, from_=None, refreshed=None)
    plan, content, reasoning = plan_for(t_c)
    check(
        "an older lander (no reason): no rebuild, the answer stands (only a reasoning note)",
        plan is None and not content and "does not say why it conflicted" in reasoning,
        content + reasoning,
    )

    # -- 2d. malformed or unknown commits
    answer("rc", h_c, base="", from_=fork)
    plan, content, _ = plan_for(t_c)
    check("no base_sha in the answer: no rebuild", plan is None and "does not name the base commit" in content, content)
    missing = "0123456789abcdef" * 2 + "01234567"
    answer("rc", h_c, base=missing, from_=fork, refreshed=False)
    plan, content, _ = plan_for(t_c)
    check(
        "the lander's base is not in this repository yet: no rebuild, the next message retries",
        plan is None and f"the lander's base {missing[:7]} is not in this repository yet" in content
        and "your next message retries" in content,
        content,
    )
    answer("rc", h_c, base=b2, from_=b2)
    plan, content, _ = plan_for(t_c)
    check(
        "a from that is not in the chat's branch: no rebuild",
        plan is None and f"the lander compared from {b2[:7]}, which is not in this chat's branch" in content,
        content,
    )

    # -- 2e. the base never contains the chat's own unlanded commit (findings: 'already on base')
    on_head = base_commit({"z.txt": "z\n"}, "a base commit on top of the chat's head", h_c)
    answer("rc", h_c, base=on_head, from_=h_c)
    plan, content, _ = plan_for(t_c)
    check(
        "a base that contains the chat's head is refused (would mark it landed without the lander)",
        plan is None and f"v3.3 {on_head[:7]} contains this chat's unlanded commit {h_c[:7]}" in content,
        repr(plan) + content,
    )

    # -- 2f. the lander's hold rule, mirrored
    t_m, wt_m = chat("rm", fork)
    b1 = base_commit({"y.txt": "base-fix\n"}, "base: B1", fork)
    b_tip = base_commit({"zz.txt": "later\n"}, "base: after B1", b1)
    commit(wt_m, {"c.txt": "chat\n"}, "chat")
    g(wt_m, "merge", "-q", "-s", "ours", "--no-edit", b1)
    h_m = sha(wt_m, "HEAD")
    answer("rm", h_m, base=b_tip, from_=fork)
    plan, content, _ = plan_for(t_m)
    check(
        "a branch that merged a base commit with -s ours (drops it) is never rebuilt",
        plan is None and f"it holds v3.3 commits up to {b1[:7]}, newer than {fork[:7]}" in content
        and "redo the work in a new chat" in content,
        repr(plan) + content,
    )
    # The same branch with the merge's second parent hidden by a forged commit-graph.
    g(main_repo, "commit-graph", "write", "--reachable")
    forged = forge_commit_graph(main_repo, h_m, parent2=0x70000000)
    plan_cg, content_cg, _ = plan_for(t_m)
    # Git believes the forged parents. git 2.43's merge-base still reads the tip's own commit, so
    # there the lie shows in a commit-graph walk (rev-list --parents: one parent left) instead.
    hidden = (
        g(main_repo, "merge-base", "--is-ancestor", b1, h_m).returncode == 1
        or len(g(main_repo, "rev-list", "--parents", "-n", "1", h_m).stdout.split()) == 2
    )
    check(
        "... also when an agent forged the commit-graph to hide the merge (parents read from the commits)",
        forged and hidden and plan_cg is None and f"it holds v3.3 commits up to {b1[:7]}" in content_cg,
        f"forged={forged} hidden={hidden} {plan_cg!r} {content_cg}",
    )
    cg_file = main_repo / ".git" / "objects" / "info" / "commit-graph"
    cg_file.unlink(missing_ok=True)
    t_s, wt_s = chat("rs", fork)
    g(wt_s, "reset", "-q", "--soft", b1)  # HEAD on a newer base commit, the files still the fork's
    g(wt_s, "checkout", "-q", b1, "--", "y.txt")
    g(wt_s, "rm", "-q", "--cached", "y.txt")
    (wt_s / "y.txt").unlink()
    (wt_s / "s.txt").write_text("s\n", encoding="utf-8")
    g(wt_s, "add", "-A")
    g(wt_s, "commit", "-q", "-m", "chat on a newer base, B1's file missing")
    h_s = sha(wt_s, "HEAD")
    answer("rs", h_s, base=b_tip, from_=fork)
    plan, content, _ = plan_for(t_s)
    check(
        "a branch reset onto a newer base commit (its files lost B1's change) is never rebuilt",
        plan is None and f"it holds v3.3 commits up to {b1[:7]}" in content,
        repr(plan) + content,
    )

    # -- 2g. nothing to gain: the base did not move past `from`, or this pair was rebuilt
    answer("rc", h_c, base=fork, from_=fork, message="push to v3.3 failed twice")
    plan, content, _ = plan_for(t_c)
    check(
        "base == from (an unmoved tip): no pointless rebuild",
        plan is None and f"v3.3 {fork[:7]} has not moved past {fork[:7]}" in content,
        content,
    )
    t_o, wt_o = chat("ro", b2)
    h_o = commit(wt_o, {"o.txt": "o\n"}, "chat on B2")
    answer("ro", h_o, base=fork, from_=b2)
    plan, content, _ = plan_for(t_o)
    check(
        "a base older than from: no rebuild",
        plan is None and f"v3.3 {fork[:7]} has not moved past {b2[:7]}" in content,
        content,
    )
    answer("rc", h_c, base=b2, from_=fork)
    orch.sessions.update("rc", refork_last=f"{h_c}:{b2}")
    plan, content, _ = plan_for(t_c)
    orch.sessions.update("rc", refork_last="")
    check(
        "the same (head, base) pair is never rebuilt twice",
        plan is None and f"{h_c[:7]} was rebuilt on v3.3 {b2[:7]} already" in content,
        content,
    )
    # Not on the conflicted head, dirty, or another head queued: silent, nothing happens.
    (wt_c / "c.txt").write_text("dirty\n", encoding="utf-8")
    p_dirty, c_dirty, _ = plan_for(t_c)
    g(wt_c, "checkout", "-q", "--", "c.txt")
    landing.write_json_atomic(landing.request_path(cfg.land_queue_dir, "rc"), {"session": "rc", "head_sha": fork})
    p_queued, c_queued, _ = plan_for(t_c)
    landing.request_path(cfg.land_queue_dir, "rc").unlink()
    check(
        "uncommitted edits or another queued head of the chat: no rebuild",
        p_dirty is None and p_queued is None and not c_dirty and not c_queued,
        c_dirty + c_queued,
    )

    # -- 2h. the lander's `from` after a missed 'landed' answer (refs/landed): no replay of landed work
    t_l, wt_l = chat("rl", fork)
    h1 = commit(wt_l, {"x.txt": "x from H1\n"}, "H1: adds x")
    s1 = base_commit({"x.txt": "x from H1\n"}, "squash of H1", b2)
    r1 = base_commit({"x.txt": None}, "base reverts S1", s1)
    h2 = commit(wt_l, {"f.txt": "one\nchat-l-two\nthree\n"}, "H2")
    orch.sessions.update("rl", fork_sha=fork)  # the harness never saw H1's 'landed' answer
    answer("rl", h2, base=r1, from_=h1)
    plan, content, _ = plan_for(t_l)
    tree_l = (plan or {}).get("tree", "")
    check(
        "from = the chat's landed head: only H1..H2 is rebuilt, the base's revert of H1 stays",
        plan is not None and plan["from"] == h1 and plan["conflicts"] == ["f.txt"]
        and blob(main_repo, tree_l, "x.txt") is None and "chat-l-two" in (blob(main_repo, tree_l, "f.txt") or ""),
        repr(plan) + content,
    )
    orch.sessions.update("rl", fork_sha=h1)  # a late 'landed' answer set fork = the chat's own head
    plan2, content2, _ = plan_for(t_l)
    check(
        "a fork that is the chat's own landed head is no reason to refuse",
        plan2 is not None and plan2["tree"] == tree_l and not content2,
        repr(plan2) + content2,
    )

    # -- 2i. what other conflicts leave in the tree, per side
    b_k = base_commit({"bd.txt": None, "cd.txt": "cd base\n", "img.bin": b"\x00\x01BASE"}, "base: delete bd, change cd, img", b2)
    t_k, wt_k = chat("rk", fork)
    h_k = commit(wt_k, {"bd.txt": "bd chat\n", "cd.txt": None, "img.bin": b"\x00\x01CHAT", "f.txt": "one\nk-two\nthree\n"}, "chat k")
    answer("rk", h_k, base=b_k, from_=fork)
    plan, content, _ = plan_for(t_k)
    tree_k = (plan or {}).get("tree", "")
    check(
        "base deleted + chat changed / chat deleted + base changed / binary: each kind, as git left it",
        plan is not None and plan["conflicts"] == ["f.txt"]
        and plan["other"] == [
            {"path": "bd.txt", "kind": "base_deleted"},
            {"path": "cd.txt", "kind": "chat_deleted"},
            {"path": "img.bin", "kind": "binary"},
        ]
        and blob(main_repo, tree_k, "bd.txt") == "bd chat\n" and blob(main_repo, tree_k, "cd.txt") == "cd base\n"
        and g(main_repo, "cat-file", "blob", f"{tree_k}:img.bin").stdout == "\x00\x01BASE",
        repr(plan) + content,
    )
    b_d = base_commit({"dd": "a file\n"}, "base: file dd", b2)
    t_d, wt_d = chat("rd", fork)
    h_d = commit(wt_d, {"dd/x": "a dir\n", "f.txt": "one\nd-two\nthree\n"}, "chat: dir dd")
    answer("rd", h_d, base=b_d, from_=fork)
    plan, content, _ = plan_for(t_d)
    check(
        "a file/directory clash (git writes dd~<commit>) is not rebuilt",
        plan is None and "file/directory clash" in content and "dd~" in content,
        repr(plan) + content,
    )

    b_t = base_commit({"notes.txt": "a symlink target changed on the base\n"}, "base: notes text", b2)
    t_t, wt_t = chat("rt", fork)
    (wt_t / "notes.txt").unlink()
    (wt_t / "notes.txt").symlink_to("f.txt")
    g(wt_t, "add", "-A")
    g(wt_t, "commit", "-q", "-m", "chat: notes becomes a symlink")
    h_t = sha(wt_t, "HEAD")
    tree_t, conf_t, err_t = landing.refork_tree(wt_t, b_t, h_t, fork)
    text_t, other_t, unknown_t, cerr_t = landing.classify_conflicts(wt_t, fork, b_t, h_t, tree_t, conf_t)
    check(
        "a path whose sides have different types (git keeps the chat's symlink) is not called 'binary'",
        not err_t and not cerr_t and "notes.txt" in unknown_t and not other_t and not text_t
        and any(p.startswith("notes.txt~") for p in unknown_t),
        f"{err_t!r} {cerr_t!r} {text_t!r} {other_t!r} {unknown_t!r}",
    )

    # -- 2j. the merge reads no repository config or attributes (agent-writable)
    t_a, wt_a = chat("ra", fork)
    h_a = commit(wt_a, {"f.txt": "one\na-two\nthree\n"}, "chat a")
    common = Path(g(wt_a, "rev-parse", "--git-common-dir").stdout.strip())
    common = common if common.is_absolute() else (wt_a / common)
    pwned = td_p / "PWNED"
    (common / "info").mkdir(exist_ok=True)
    (common / "info" / "attributes").write_text("* merge=evil\n*.txt conflict-marker-size=32\n", encoding="utf-8")
    g(main_repo, "config", "merge.evil.driver", f"touch {pwned}; true")
    answer("ra", h_a, base=b2, from_=fork)
    plan, content, _ = plan_for(t_a)
    f_a = blob(main_repo, (plan or {}).get("tree", ""), "f.txt") if plan else ""
    check(
        "a merge driver an agent set up never runs, and its attributes do not change the merge",
        plan is not None and not pwned.exists() and plan["conflicts"] == ["f.txt"]
        and (f_a or "").startswith("one\n<<<<<<< ") and "<<<<<<<<" not in (f_a or ""),
        f"pwned={pwned.exists()} {plan!r} {f_a!r}",
    )
    (common / "info" / "attributes").unlink()
    g(main_repo, "config", "--unset", "merge.evil.driver")
    xdg = td_p / "xdg"
    (xdg / "git").mkdir(parents=True)
    (xdg / "git" / "attributes").write_text("*.txt merge=union\n", encoding="utf-8")
    old_xdg = os.environ.get("XDG_CONFIG_HOME")
    os.environ["XDG_CONFIG_HOME"] = str(xdg)
    try:
        plan_x, content_x, _ = plan_for(t_a)
    finally:
        if old_xdg is None:
            os.environ.pop("XDG_CONFIG_HOME", None)
        else:
            os.environ["XDG_CONFIG_HOME"] = old_xdg
    check(
        "... nor does the user's attributes file (agent-writable HOME): no silent union merge",
        plan_x is not None and plan_x["conflicts"] == ["f.txt"] and plan_x["tree"] == plan["tree"],
        repr(plan_x) + content_x,
    )

    # -- 2k. 'already on the base': only through every check above
    b_n = base_commit({"notes.txt": "same\n"}, "base: notes", b2)
    t_n, wt_n = chat("rn", fork)
    h_n = commit(wt_n, {"notes.txt": "same\n"}, "chat: the same notes")
    answer("rn", h_n, base=b_n, from_=fork)
    plan, content, _ = plan_for(t_n)
    check(
        "the chat's changes already on the lander's base: a plan with already=True, no conflicts",
        plan is not None and plan["already"] is True and plan["conflicts"] == [] and plan["other"] == []
        and plan["tree"] == g(main_repo, "rev-parse", f"{b_n}^{{tree}}").stdout.strip(),
        repr(plan) + content,
    )

    # ------------------------------------------------------------ 3. _refork_branch and _refork_rounds
    applied: list[dict[str, Any]] = []

    def fake_apply(turn: _ChatTurn, plan: dict[str, Any], in_turn: bool) -> Any:
        """Stands in for _refork_apply: commits the planned tree on the base (as a resolved round would)."""
        applied.append(dict(plan, in_turn=in_turn))
        if plan["already"]:
            return {"already": True}
        rebuilt = g(main_repo, "commit-tree", plan["tree"], "-p", plan["base"], "-m", "rebuilt").stdout.strip()
        g(turn.worktree_path, "reset", "-q", "--hard", rebuilt)
        orch.sessions.update(turn.session_id, last_land_status="reforked", refork_tip=plan["base"])
        return {"tip": plan["base"], "rebuilt": rebuilt}
        yield  # a generator, like the real one

    orch._refork_apply = fake_apply  # type: ignore[method-assign]

    answer("rc", h_c, base=b2, from_=fork)
    info, content, _ = drive(orch._refork_branch(t_c, in_turn=False))
    check(
        "_refork_branch hands the plan to _refork_apply and records the (head, base) pair",
        info is not None and len(applied) == 1 and applied[0]["base"] == b2 and applied[0]["in_turn"] is False
        and orch.sessions.get("rc").get("refork_last") == f"{h_c}:{b2}",
        repr(info) + content,
    )
    applied.clear()
    answer("rn", h_n, base=b_n, from_=fork)
    info, content, _ = drive(orch._refork_branch(t_n, in_turn=False))
    check(
        "an 'already' result records no pair (nothing was rebuilt)",
        info == {"already": True} and len(applied) == 1 and not orch.sessions.get("rn").get("refork_last"),
        repr(info),
    )
    applied.clear()

    # The loop: a fake commit/land step answers with the next queued lander answer.
    land_answers: list[dict[str, Any]] = []

    def fake_resolve(turn: _ChatTurn, model: str, cancel_event: Any, info: Any, round_no: int) -> Any:
        return True
        yield

    def fake_commit_and_land(turn: _ChatTurn, model: str, messages: Any, cancel_event: Any) -> Any:
        head = sha(turn.worktree_path, "HEAD")
        spec = land_answers.pop(0)
        answer(turn.session_id, head, **spec)
        turn.land_status = spec.get("status", "conflict")
        return
        yield

    orch._resolve_round = fake_resolve  # type: ignore[method-assign]
    orch._commit_and_land = fake_commit_and_land  # type: ignore[method-assign]

    def rounds(turn: _ChatTurn) -> tuple[str, str]:
        turn.land_status = "conflict"
        _, content, reasoning = drive(orch._refork_rounds(turn, "rf-tree", [], None))
        return content, reasoning

    # Round 1 rebuilds on B3; the base keeps moving (B4, B5): two rounds, then it says so.
    t_r, wt_r = chat("rr", fork)
    h_r = commit(wt_r, {"f.txt": "one\nr-two\nthree\n"}, "chat r")
    b3 = base_commit({"b3.txt": "b3\n"}, "B3", b2)
    b4 = base_commit({"b4.txt": "b4\n"}, "B4", b3)
    b5 = base_commit({"b5.txt": "b5\n"}, "B5", b4)
    answer("rr", h_r, base=b3, from_=fork)
    land_answers[:] = [{"base": b4, "from_": b3}, {"base": b5, "from_": b4}]
    content, _ = rounds(t_r)
    check(
        "rounds run up to refork_rounds, then 'still conflicting' (another rebuild would be allowed)",
        [a["base"] for a in applied] == [b3, b4] and "Still conflicting with v3.3 after 2 rebuild(s)" in content,
        content + repr([a["base"][:7] for a in applied]),
    )
    applied.clear()

    # After round 1 the push is rejected: the loop stops with that, no promise of another rebuild.
    t_p, wt_p = chat("rp", fork)
    h_p = commit(wt_p, {"f.txt": "one\np-two\nthree\n"}, "chat p")
    answer("rp", h_p, base=b3, from_=fork)
    land_answers[:] = [{"reason": "push", "base": b3, "from_": b3, "message": "push to v3.3 failed twice"}]
    content, _ = rounds(t_p)
    check(
        "a push rejection after a rebuild ends the loop with the push message, no 'still conflicting'",
        len(applied) == 1 and "the lander could not push to v3.3: push to v3.3 failed twice" in content
        and "Still conflicting" not in content,
        content,
    )
    applied.clear()

    # The last allowed round ends in a push rejection: no promise of another rebuild either.
    t_q, wt_q = chat("rq", fork)
    h_q = commit(wt_q, {"f.txt": "one\nq-two\nthree\n"}, "chat q")
    answer("rq", h_q, base=b3, from_=fork)
    land_answers[:] = [{"reason": "push", "base": b3, "from_": b3, "message": "push to v3.3 failed twice"}]
    cfg.refork_rounds = 1
    try:
        content, _ = rounds(t_q)
    finally:
        cfg.refork_rounds = 2
    check(
        "out of rounds: 'still conflicting' only when another rebuild would be allowed",
        len(applied) == 1 and "the lander could not push to v3.3" in content and "Still conflicting" not in content,
        content,
    )
    applied.clear()

    # Round 2 would rebuild the same tree as round 1 (the base moved by an empty commit): stop.
    t_e, wt_e = chat("re", fork)
    h_e = commit(wt_e, {"f.txt": "one\ne-two\nthree\n"}, "chat e")
    answer("re", h_e, base=b3, from_=fork)
    b3_empty = base_commit({}, "B3 again (empty)", b3)
    land_answers[:] = [{"base": b3_empty, "from_": b3}]
    content, _ = rounds(t_e)
    check(
        "a round that would rebuild the same tree as the last one stops the loop",
        len(applied) == 1 and "gives the same files as the last rebuild" in content and "Still conflicting" not in content,
        content + repr(len(applied)),
    )
    applied.clear()

    # A landing in round 1 ends the loop; refork_rounds 0 or another land mode never starts it.
    t_w, wt_w = chat("rw", fork)
    h_w = commit(wt_w, {"f.txt": "one\nw-two\nthree\n"}, "chat w")
    answer("rw", h_w, base=b3, from_=fork)
    land_answers[:] = [{"status": "landed", "reason": None, "base": None, "from_": None, "refreshed": None}]
    content, _ = rounds(t_w)
    landed_once = len(applied) == 1 and not land_answers
    applied.clear()
    answer("rw", h_w, base=b3, from_=fork)
    cfg.refork_rounds = 0
    try:
        content0, _ = rounds(t_w)
    finally:
        cfg.refork_rounds = 2
    check(
        "a landing ends the loop; refork_rounds 0 never rebuilds",
        landed_once and not applied and not content0,
        content + content0,
    )



# ---------------------------------------------------------------- 4. crash recovery's 'already' and 'rebuilt_empty'
# (round-2 findings: recovery decided 'already' with repository git, which follows an agent's
# refs/replace; one Executor `reset --hard` after a rebuild was recorded as 'rebuilt_empty'
# without any Reviewer verdict and dropped the chat's whole unlanded history)

with tempfile.TemporaryDirectory(prefix="rfg_rec_") as td:
    td_p = Path(td)
    repo4 = td_p / "v3"
    g(td_p, "init", "-q", "-b", "v3.3", str(repo4))
    fork4 = commit(repo4, {"f.txt": "one\ntwo\nthree\n", "keep.txt": "k\n"}, "init")
    executor4 = StageConfig(name="Executor", provider="agy", model="m", mode="exec", sandbox="workspace-write")
    reviewer4 = StageConfig(name="Reviewer", provider="claude", model="opus", mode="review", sandbox="workspace-write")
    cfg4 = HarnessConfig(
        readonly_sandbox="off",
        workspace_dir=repo4,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="auto",
        pipelines={"rt": [executor4, reviewer4]},
    )
    orch4 = HarnessOrchestrator(
        cfg4,
        AccountPool(cfg4.state_dir / "accounts.json", auth_root=cfg4.state_dir / "auth"),
        SessionStore(cfg4.sessions_state_path),
    )
    root4 = cfg4.resolved_worktree_root
    root4.mkdir(parents=True, exist_ok=True)
    PASS4 = f"{landing.REVIEW_MARKER} PASS"

    def base4(files: dict[str, Any], msg: str, parent: str) -> str:
        side = td_p / f"base-{os.urandom(3).hex()}"
        g(repo4, "worktree", "add", "-q", "--detach", str(side), parent)
        try:
            return commit(side, files, msg)
        finally:
            g(repo4, "worktree", "remove", "--force", str(side))

    b4 = base4({"f.txt": "one\nbase-two\nthree\n", "b.txt": "base file\n"}, "base: line 2, b.txt", fork4)

    def chat4(slug: str, files: dict[str, Any]) -> tuple[_ChatTurn, Path, str]:
        """A chat on the fork with one commit, answered 'conflict' (merge) on b4 by the lander."""
        wt = root4 / slug
        g(repo4, "worktree", "add", "-q", "-b", f"hermes/{slug}", str(wt), fork4)
        head = commit(wt, files, f"chat {slug}")
        turn = _ChatTurn(
            session_id=slug, slug=slug, branch=f"hermes/{slug}", worktree_path=wt, main_dir=repo4, cwd=wt,
            base_branch="v3.3", in_worktree=True, fork_sha=fork4, turn_start_sha=head,
        )
        orch4.sessions.update(
            slug, worktree=str(wt), branch=f"hermes/{slug}", base_branch="v3.3", fork_sha=fork4,
            head_sha=head, last_land_status="queued", land_head=head,
        )
        orch4._apply_land_result(slug, {
            "status": "conflict", "head_sha": head, "message": "does not merge cleanly into v3.3",
            "landed_sha": "", "reason": "merge", "base_sha": b4, "from_sha": fork4, "refreshed": True,
        })
        return turn, wt, head

    def killed_mid_apply(turn: _ChatTurn, wt: Path, head: str, tree: str) -> None:
        """What a hard kill right after `_refork_apply`'s reset leaves: 'applying', HEAD on the base."""
        backup, _err = landing.save_prefork_ref(wt, turn.slug, head)
        orch4.sessions.update(
            turn.session_id, refork_state="applying", refork_head=head, refork_tip=b4, refork_from=fork4,
            refork_tree=tree, refork_backup=backup, refork_backup_sha=head, refork_conflicts="[]",
            refork_other="[]",
        )
        g(wt, "reset", "-q", "--hard", b4)

    # -- 4a. recovery: an agent's replace ref makes the base's tree look like the rebuilt one
    t_x, wt_x, h_x = chat4("rx", {"c.txt": "chat file\n"})
    plan_x, content_x, _ = drive(orch4._refork_plan(t_x))
    tree_x = (plan_x or {}).get("tree", "")
    real_b4_tree = sha(repo4, f"{b4}^{{tree}}")
    killed_mid_apply(t_x, wt_x, h_x, tree_x)
    fake_base = g(repo4, "commit-tree", tree_x, "-p", b4, "-m", "looks like the base").stdout.strip()
    g(repo4, "replace", b4, fake_base)
    armed = landing.tree_of(wt_x, b4) == tree_x != real_b4_tree
    _, rec_content, rec_reasoning = drive(orch4._refork_recover(t_x))
    g(repo4, "replace", "-d", b4)
    s_x = orch4.sessions.get("rx")
    check(
        "recovery of a no-conflict rebuild never takes an agent's replace ref for 'already on the base' "
        "(object_tree_of reads the real base tree): finished as a rebuild, never recorded 'landed'",
        plan_x is not None and plan_x["already"] is False and armed
        and s_x.get("last_land_status") == "reforked" and s_x.get("refork_state") == "applied"
        and s_x.get("landed_sha", "") != b4 and "Nothing left to land" not in rec_content
        and "Finishing the rebuild" in rec_reasoning and (wt_x / "c.txt").read_text(encoding="utf-8") == "chat file\n"
        and sha(wt_x, "HEAD") == b4,
        f"armed={armed} {s_x.get('last_land_status')!r} {s_x.get('refork_state')!r} {rec_content!r}",
    )
    check(
        "object_tree_of: the commit's own tree despite a replace ref; '' for a non-SHA",
        landing.object_tree_of(wt_x, b4) == real_b4_tree and landing.object_tree_of(wt_x, "v3.3") == "",
    )

    # -- 4b. recovery of a real 'already' (the chat's change is the base's): recorded as landed there
    t_y, wt_y, h_y = chat4("ry", {"b.txt": "base file\n"})
    plan_y, _, _ = drive(orch4._refork_plan(t_y))
    killed_mid_apply(t_y, wt_y, h_y, (plan_y or {}).get("tree", ""))
    _, y_content, _ = drive(orch4._refork_recover(t_y))
    s_y = orch4.sessions.get("ry")
    check(
        "recovery of a real 'already on the base' rebuild still records it as landed on that base",
        plan_y is not None and plan_y["already"] is True and s_y.get("last_land_status") == "landed"
        and s_y.get("landed_sha") == b4 and not s_y.get("refork_state") and "Nothing left to land" in y_content,
        repr(plan_y) + y_content + repr({k: s_y.get(k) for k in ("last_land_status", "landed_sha", "refork_state")}),
    )

    # -- 4c. 'rebuilt_empty' needs a Reviewer PASS on that state and no landing blocker
    t_e, wt_e, h_e = chat4("re", {"f.txt": "one\nchat-two\nthree\n", "c.txt": "chat e\n"})
    info_e, e_content, _ = drive(orch4._refork_branch(t_e, in_turn=True))
    tip_e = b4
    merged_f = (wt_e / "f.txt").read_text(encoding="utf-8")

    def wipe(wt: Path) -> None:
        """An agent's `git reset --hard` + `git clean -fd` after the rebuild."""
        g(wt, "reset", "-q", "--hard")
        g(wt, "clean", "-q", "-fd")

    def put_back(wt: Path) -> bool:
        return (
            (wt / "f.txt").read_text(encoding="utf-8") == merged_f and (wt / "c.txt").is_file()
            and sha(wt, "HEAD") == tip_e
        )

    def pending(slug: str) -> bool:
        rec = orch4.sessions.get(slug)
        return (
            rec.get("last_land_status") == "reforked" and rec.get("refork_state") == "applied"
            and rec.get("refork_tip") == tip_e and rec.get("refork_backup_sha") == h_e
        )

    def empty_step(turn: _ChatTurn, *, review: str | None, exec_ran: bool = True, blockers: list[str] | None = None) -> str:
        wipe(turn.worktree_path)
        turn.review_line = review
        turn.exec_ran = exec_ran
        turn.land_blockers = list(blockers or [])
        _, content, _ = drive(orch4._refork_empty(turn))
        return content

    check(
        "setup: the rebuild put the chat's work in place as uncommitted edits (markers in f.txt)",
        info_e is not None and pending("re") and "<<<<<<< " in merged_f and (wt_e / "c.txt").is_file(),
        e_content,
    )
    c_none = empty_step(t_e, review=None)
    ok_none = pending("re") and put_back(wt_e)
    c_fail = empty_step(t_e, review=f"{landing.REVIEW_MARKER} FAIL — the chat's change is gone")
    ok_fail = pending("re") and put_back(wt_e)
    c_blk = empty_step(t_e, review=PASS4, blockers=["Executor: switched the worktree to another branch"])
    ok_blk = pending("re") and put_back(wt_e)
    orch4.sessions.update("re", land_blockers=json.dumps(["conflict markers left in f.txt"]))
    c_carry = empty_step(t_e, review=PASS4, exec_ran=False)
    ok_carry = pending("re") and put_back(wt_e)
    check(
        "nothing left after the rebuild, no Reviewer verdict: not 'rebuilt_empty'; the rebuilt files are put back "
        "and the rebuild stays pending (old head named)",
        ok_none and "not accepted: no Reviewer passed it" in c_none and h_e in c_none
        and "back in the worktree" in c_none,
        c_none,
    )
    check(
        "... nor after a Reviewer FAIL, a landing blocker of this turn, or an earlier commit's blocker without "
        "a full Executor -> Reviewer pass",
        ok_fail and "the Reviewer did not pass it" in c_fail
        and ok_blk and "switched the worktree to another branch" in c_blk
        and ok_carry and "earlier turn: conflict markers left in f.txt" in c_carry,
        c_fail + c_blk + c_carry,
    )
    orch4.sessions.update("re", land_blockers="")
    c_pass = empty_step(t_e, review=PASS4)
    s_e = orch4.sessions.get("re")
    check(
        "a Reviewer PASS on the empty state with no blocker records 'rebuilt_empty' (state cleared, fork = base)",
        s_e.get("last_land_status") == "rebuilt_empty" and not s_e.get("refork_tip") and not s_e.get("refork_state")
        and s_e.get("fork_sha") == tip_e and "Nothing left to commit after the rebuild" in c_pass and h_e in c_pass,
        c_pass + repr({k: s_e.get(k) for k in ("last_land_status", "refork_tip", "fork_sha")}),
    )

    # -- 4d. putting the files back fails: "restoring"; the next attach puts them back
    # (round-3 finding: the failed put-back was marked 'applying' after the rebuild had finished,
    # so recovery's rollback left the old head with the new base as fork, status 'reforked' and
    # refork_last set: the chat could never land; a kill mid-put-back left 'applied')
    t_f, wt_f, h_f = chat4("rf", {"f.txt": "one\nchat-f\nthree\n"})
    drive(orch4._refork_branch(t_f, in_turn=True))
    good_tree = orch4.sessions.get("rf").get("refork_tree", "")
    merged_ff = (wt_f / "f.txt").read_text(encoding="utf-8")
    orch4.sessions.update("rf", refork_tree="0" * 40)
    wipe(wt_f)
    t_f.review_line = None
    _, c_ff, _ = drive(orch4._refork_empty(t_f))
    s_ff = orch4.sessions.get("rf")
    plan_ff, _, _ = drive(orch4._refork_plan(t_f))
    orch4.sessions.update("rf", refork_tree=good_tree)
    _, c_rec, r_rec = drive(orch4._refork_recover(t_f))
    s_f = orch4.sessions.get("rf")
    check(
        "a failed put-back leaves 'restoring' (still pending, never rebuilt over), says what the next message "
        "does, and the next attach puts the rebuilt files back ('applied')",
        s_ff.get("refork_state") == "restoring" and orch4._refork_pending(s_ff) == b4 and plan_ff is None
        and "Your next message puts them back, or if that cannot work, returns hermes/rf to the chat's old head "
        "and rebuilds it" in c_ff and h_f in c_ff and "tries again" not in c_ff
        and s_f.get("refork_state") == "applied" and s_f.get("last_land_status") == "reforked"
        and (wt_f / "f.txt").read_text(encoding="utf-8") == merged_ff and sha(wt_f, "HEAD") == b4
        and "Put the rebuilt files of hermes/rf back" in r_rec,
        f"{s_ff.get('refork_state')!r} {c_ff!r} {r_rec!r} {s_f.get('refork_state')!r}",
    )

    # A hard kill in the middle of the put-back: the session already says "restoring".
    class _Killed(Exception):
        pass

    t_k, wt_k, h_k = chat4("rk", {"f.txt": "one\nchat-k\nthree\n"})
    drive(orch4._refork_branch(t_k, in_turn=True))
    merged_k = (wt_k / "f.txt").read_text(encoding="utf-8")
    wipe(wt_k)
    t_k.review_line = None

    def killed_put(worktree: Path, base_sha: str, tree: str) -> Any:
        landing.reset_worktree(worktree, base_sha)
        (worktree / "f.txt").write_text("half written\n", encoding="utf-8")
        raise _Killed()

    orch4._refork_put_tree = killed_put  # type: ignore[method-assign]
    try:
        drive(orch4._refork_empty(t_k))
        killed = False
    except _Killed:
        killed = True
    finally:
        del orch4._refork_put_tree
    state_k = orch4.sessions.get("rk").get("refork_state")
    _, _, r_k = drive(orch4._refork_recover(t_k))
    s_k = orch4.sessions.get("rk")
    check(
        "a kill in the middle of the put-back leaves 'restoring' (marked before the worktree changes); the next "
        "attach puts the rebuilt files back",
        killed and state_k == "restoring" and s_k.get("refork_state") == "applied"
        and s_k.get("last_land_status") == "reforked" and (wt_k / "f.txt").read_text(encoding="utf-8") == merged_k
        and sha(wt_k, "HEAD") == b4 and not t_k.refork_stuck,
        f"killed={killed} {state_k!r} {s_k.get('refork_state')!r} {r_k!r}",
    )

    # The merged tree is gone (pruned: nothing references it once the rebuilt files are out of
    # the worktree): back to the old head and the lander's 'conflict' answer, rebuilt again.
    t_g, wt_g, h_g = chat4("rg", {"f.txt": "one\nchat-g\nthree\n"})
    drive(orch4._refork_branch(t_g, in_turn=True))
    tree_g = orch4.sessions.get("rg").get("refork_tree", "")
    wipe(wt_g)
    g(repo4, "gc", "-q", "--prune=now")
    pruned = g(repo4, "cat-file", "-e", tree_g).returncode != 0
    t_g.review_line = None
    _, c_g, _ = drive(orch4._refork_empty(t_g))
    state_g = orch4.sessions.get("rg").get("refork_state")
    while_restoring = dict(orch4.sessions.get("rg"))
    orch4._apply_land_result("rg", {"status": "landed", "head_sha": h_g, "message": "late", "landed_sha": b4})
    kept_restoring = orch4.sessions.get("rg").get("refork_state") == "restoring"
    orch4.sessions.update("rg", **while_restoring)  # undo that answer (the guard test only)
    prev_g = while_restoring.get("refork_prev_fork")
    # The lander's `from` need not be the chat's fork: the fork recorded at apply time wins.
    orch4.sessions.update("rg", refork_from=b4)
    _, c_gr, _ = drive(orch4._refork_recover(t_g))
    s_g = orch4.sessions.get("rg")
    plan_g, plan_g_c, _ = drive(orch4._refork_plan(t_g))
    # The plan's own guard (never reached in the flow, where 'restoring' always has status
    # 'reforked'): the rolled-back branch, which is rebuildable, marked 'restoring' again.
    orch4.sessions.update("rg", refork_state="restoring")
    plan_rs, _, _ = drive(orch4._refork_plan(t_g))
    orch4.sessions.update("rg", refork_state="")
    check(
        "a landed answer never clears a 'restoring' rebuild (the next attach needs it), and no rebuild plan "
        "starts over one",
        kept_restoring and plan_rs is None,
        f"kept={kept_restoring} plan={plan_rs!r}",
    )
    check(
        "the merged tree pruned: the put-back fails ('restoring'), and the next attach returns the branch to its "
        "old head with the lander's conflict answer (fork before the rebuild, status 'conflict', refork_last "
        "cleared): a rebuild is offered again on the same base",
        pruned and state_g == "restoring" and prev_g == fork4 and sha(wt_g, "HEAD") == h_g
        and landing.dirty_paths(wt_g) == []
        and s_g.get("fork_sha") == fork4 and s_g.get("head_sha") == h_g
        and s_g.get("last_land_status") == "conflict" and s_g.get("land_reason") == "merge"
        and not any(s_g.get(k) for k in ("refork_state", "refork_last", "refork_tip", "refork_prev_fork"))
        and "back at the chat's old head" in c_gr and not t_g.refork_stuck
        and plan_g is not None and plan_g["base"] == b4 and plan_g["head"] == h_g,
        f"pruned={pruned} {state_g!r} prev={prev_g!r} {c_gr!r} "
        + repr({k: s_g.get(k) for k in ("fork_sha", "last_land_status", "refork_state", "refork_last")})
        + repr(plan_g) + plan_g_c,
    )

    # A record an older harness wrote: a failed put-back marked 'applying' after the rebuild had
    # finished (status 'reforked', no refork_prev_fork). Rolled back the same way.
    t_o, wt_o, h_o = chat4("ro", {"f.txt": "one\nchat-o\nthree\n"})
    drive(orch4._refork_branch(t_o, in_turn=True))
    wipe(wt_o)
    orch4.sessions.update("ro", refork_state="applying", refork_tree="0" * 40, refork_prev_fork="")
    _, c_o, _ = drive(orch4._refork_recover(t_o))
    s_o = orch4.sessions.get("ro")
    plan_o, _, _ = drive(orch4._refork_plan(t_o))
    check(
        "an older harness's 'applying' after a finished rebuild is treated as 'restoring': rolled back to the "
        "old head with the fork it had (the lander's from) and rebuilt again",
        sha(wt_o, "HEAD") == h_o and s_o.get("fork_sha") == fork4 and s_o.get("last_land_status") == "conflict"
        and not s_o.get("refork_last") and not s_o.get("refork_state") and plan_o is not None,
        c_o + repr({k: s_o.get(k) for k in ("fork_sha", "last_land_status", "refork_state", "refork_last")}),
    )

    # -- 4e. the in-turn round: an Executor that wipes everything; its Reviewer still runs
    calls: list[tuple[str, str]] = []
    review_out = {"text": ""}

    def fake_stage(stage: StageConfig, **kw: Any) -> Any:
        prompt, _ = kw["build_prompt"](stage, False, False)
        calls.append((stage.mode, prompt))
        if stage.mode == "exec":
            wipe(kw["cwd"])
            return {"succeeded": True, "output": "Reset the worktree."}
        return {"succeeded": True, "output": review_out["text"]}
        yield

    orch4._run_stage_attempts = fake_stage  # type: ignore[method-assign]
    msgs = [{"role": "user", "content": "do it"}]
    for slug, verdict in (("rw", "Lost work.\nHARNESS_REVIEW: FAIL — the chat's change was dropped"),
                          ("rv", "All of it is on the base.\nHARNESS_REVIEW: PASS")):
        t_w, wt_w, h_w = chat4(slug, {"f.txt": f"one\n{slug}-two\nthree\n"})
        info_w, _, _ = drive(orch4._refork_branch(t_w, in_turn=True))
        merged_w = (wt_w / "f.txt").read_text(encoding="utf-8")
        calls.clear()
        review_out["text"] = verdict
        ok_w, round_c, _ = drive(orch4._resolve_round(t_w, "rt", None, info_w or {}, 1))
        _, commit_c, _ = drive(orch4._commit_and_land_locked(t_w, "rt", msgs, None))
        s_w = orch4.sessions.get(slug)
        reviewed = [prompt for mode, prompt in calls if mode == "review"]
        if slug == "rw":
            check(
                "in-turn round: after an Executor that wiped the rebuilt work the Reviewer still runs, told that "
                "nothing of the chat's work is left; its FAIL keeps the rebuild pending with the files put back",
                ok_w is True and [mode for mode, _ in calls] == ["exec", "review"] and len(reviewed) == 1
                and "Nothing of this chat's work is left in the worktree" in reviewed[0] and h_w in reviewed[0]
                and s_w.get("last_land_status") == "reforked" and s_w.get("refork_state") == "applied"
                and (wt_w / "f.txt").read_text(encoding="utf-8") == merged_w and "not accepted" in commit_c,
                round_c + commit_c + repr([mode for mode, _ in calls]),
            )
        else:
            check(
                "... and its PASS on that state ends as 'rebuilt_empty'",
                ok_w is True and len(reviewed) == 1 and s_w.get("last_land_status") == "rebuilt_empty"
                and not s_w.get("refork_tip") and "Nothing left to commit after the rebuild" in commit_c,
                round_c + commit_c,
            )


failed = [r for r in results if not r[1]]
print(f"\n{len(results) - len(failed)}/{len(results)} refork guard checks passed.")
sys.exit(1 if failed else 0)
