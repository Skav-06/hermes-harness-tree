#!/usr/bin/env python3
"""Rebuild after a land conflict: what the stages are told and what keeps it from landing.

Covers the notes / prompts / blockers part of the rebuild (round 2, builder C):

* ``_refork_note``: per-kind wording for files git could not merge line by line, checked
  against what ``git merge-tree --merge-base`` really leaves in the tree; the pre-rebuild head
  named by its commit SHA (never only the agent-writable prefork ref); shown while
  ``refork_tip`` is set, with its wording adapting once the rebuilt work is committed.
* The note in parallel-branch stage prompts (``_build_stage_prompt``), one Executor instead of
  parallel branches or fan-out while a rebuild has not landed.
* ``_landing_blockers``: files the rebuild marked stay blockers until each changed since the
  rebuild and holds no marker line git wrote in the rebuild (``landing.refork_open_conflicts``):
  one SHA-labelled marker kind alone counts (a half-resolved conflict, a leftover diff3
  ``|||||||`` section), longer runs too, and so does a ``=======`` left between the two versions
  where git put it; marker-like lines a version of the file holds (a documented example, also
  one the base deleted and the chat kept) or the resolution adds (a heading underline) never
  block; the versions are read without the shared repository's replace refs. The note never
  tells agents to delete such lines, and ``classify_conflicts`` keeps a one-side version that
  holds them as base_deleted / chat_deleted.

Self-contained: real git repositories, fake CLIs and a fake host lander in temp dirs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness_tree import landing  # noqa: E402
from harness_tree.accounts import AccountPool  # noqa: E402
from harness_tree.config import HarnessConfig, StageConfig  # noqa: E402
from harness_tree.pipeline import HarnessOrchestrator, SessionStore, _ChatTurn  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))


_ID = {
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def _g(cwd: Path, *args: str, input_text: str | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    full_env = dict(os.environ)
    full_env["GIT_TERMINAL_PROMPT"] = "0"
    full_env.update(_ID)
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


def _out(cwd: Path, *args: str) -> str:
    return _g(cwd, *args).stdout.strip()


def _orch(cfg: HarnessConfig) -> HarnessOrchestrator:
    return HarnessOrchestrator(
        cfg,
        AccountPool(cfg.state_dir / "accounts.json", auth_root=cfg.state_dir / "auth"),
        SessionStore(cfg.sessions_state_path),
    )


# ---------------------------------------------------------------- 1. The note, against real git
with tempfile.TemporaryDirectory(prefix="rfn_unit_") as td:
    td_p = Path(td)
    repo = td_p / "repo"
    _g(td_p, "init", "--quiet", "-b", "v3.3", str(repo))
    seed_files: dict[str, bytes] = {
        "t.txt": b"l1\nl2\nl3\n",
        "s.txt": b"s1\ns2\ns3\n",
        "bd.txt": b"bd\n",
        "cd.txt": b"cd\n",
        "b.bin": b"\x00\x01ORIG",
        "keep.txt": b"keep\n",
    }
    for rel, data in seed_files.items():
        (repo / rel).write_bytes(data)
    _g(repo, "add", "-A")
    _g(repo, "commit", "--quiet", "-m", "fork")
    fork = _out(repo, "rev-parse", "HEAD")
    _g(repo, "switch", "--quiet", "-c", "chat")
    (repo / "t.txt").write_bytes(b"l1\nchat\nl3\n")
    (repo / "s.txt").write_bytes(b"s1\nchat-s\ns3\n")
    (repo / "bd.txt").write_bytes(b"bd-chat\n")
    (repo / "cd.txt").unlink()
    (repo / "b.bin").write_bytes(b"\x00\x01CHAT")
    (repo / "c.txt").write_bytes(b"chat file\n")
    _g(repo, "add", "-A")
    _g(repo, "commit", "--quiet", "-m", "chat")
    head = _out(repo, "rev-parse", "HEAD")
    _g(repo, "switch", "--quiet", "v3.3")
    (repo / "t.txt").write_bytes(b"l1\nbase\nl3\n")
    (repo / "s.txt").write_bytes(b"s1\nbase-s\ns3\n")
    (repo / "bd.txt").unlink()
    (repo / "cd.txt").write_bytes(b"cd-base\n")
    (repo / "b.bin").write_bytes(b"\x00\x01BASE")
    _g(repo, "add", "-A")
    _g(repo, "commit", "--quiet", "-m", "base moves")
    tip = _out(repo, "rev-parse", "HEAD")
    # A repository setting any agent can write: s.txt gets 3-character markers.
    info = Path(_out(repo, "rev-parse", "--git-common-dir"))
    info = info if info.is_absolute() else repo / info
    (info / "info").mkdir(parents=True, exist_ok=True)
    (info / "info" / "attributes").write_text("s.txt conflict-marker-size=3\n", encoding="utf-8")
    merged = _g(
        repo, "-c", "merge.conflictStyle=diff3", "merge-tree", "--write-tree", "--name-only",
        "--no-messages", "-z", f"--merge-base={fork}", tip, head,
    )
    parts = merged.stdout.split("\0")
    tree = parts[0].strip()
    conflicted = sorted({p for p in parts[1:] if p})
    wt = td_p / "wt"
    _g(repo, "worktree", "add", "--quiet", "-b", "hermes/rfn", str(wt), tip)
    restored, restore_err = landing.restore_worktree_state(wt, tree)

    # What git really leaves in the tree for each kind (the note's claims must match this).
    check(
        "git facts: merge-tree --merge-base=<from> conflicts on all five paths",
        merged.returncode == 1 and conflicted == ["b.bin", "bd.txt", "cd.txt", "s.txt", "t.txt"] and restored,
        f"{merged.returncode} {conflicted!r} {restore_err!r}",
    )
    check(
        "git facts: base deleted + chat modified -> the chat's modified file is in the tree",
        (wt / "bd.txt").read_bytes() == b"bd-chat\n",
    )
    check(
        "git facts: chat deleted + base modified -> the base's version is in the tree",
        (wt / "cd.txt").read_bytes() == b"cd-base\n",
    )
    check(
        "git facts: binary changed on both sides -> the base's version is in the tree, the chat's is in its head",
        (wt / "b.bin").read_bytes() == b"\x00\x01BASE"
        and subprocess.run(["git", "show", f"{head}:b.bin"], cwd=str(wt), capture_output=True).stdout == b"\x00\x01CHAT",
    )
    s_text = (wt / "s.txt").read_text(encoding="utf-8")
    check(
        "git facts: conflict-marker-size=3 gives 3-character markers no 7-marker scan sees",
        "\n<<< " in "\n" + s_text and "<<<<<<<" not in s_text and landing.marker_files(wt, ["s.txt"]) == [],
        repr(s_text),
    )

    cfg = HarnessConfig(
        readonly_sandbox="off",
        workspace_dir=repo,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="auto",
        pipelines={"x": [StageConfig(name="Executor", provider="agy", model="m", mode="exec")]},
    )
    orch = _orch(cfg)
    sid = "rfn"
    turn = _ChatTurn(
        session_id=sid, slug=sid, branch="hermes/rfn", worktree_path=wt, main_dir=repo, cwd=wt,
        base_branch="v3.3", in_worktree=True, fork_sha=tip, turn_start_sha=tip,
    )
    other = [
        {"path": "bd.txt", "kind": "base_deleted"},
        {"path": "cd.txt", "kind": "chat_deleted"},
        {"path": "b.bin", "kind": "binary"},
    ]
    orch.sessions.update(
        sid,
        base_branch="v3.3",
        branch="hermes/rfn",
        worktree=str(wt),
        fork_sha=tip,
        last_land_status="reforked",
        refork_state="applied",
        refork_head=head,
        refork_tip=tip,
        refork_from=fork,
        refork_tree=tree,
        refork_backup="refs/hermes-prefork/rfn/1",
        refork_backup_sha=head,
        refork_conflicts=json.dumps(["t.txt", "s.txt"]),
        refork_other=json.dumps(other),
        refork_last=f"{head}:{tip}",
    )

    exec_note = orch._refork_note(turn, "exec")
    plan_note = orch._refork_note(turn, "plan")
    review_note = orch._refork_note(turn, "review")
    check(
        "note (uncommitted rebuild): HEAD is the tip, the chat's changes are uncommitted edits",
        exec_note.startswith("\n\nNote from the harness: this chat's work could not land")
        and f"newest origin/v3.3 ({tip[:7]}): HEAD is that commit and the chat's changes are uncommitted" in exec_note,
        exec_note,
    )
    check(
        "note names the pre-rebuild head by its full commit SHA, never only by the agent-writable ref",
        f"head before the rebuild is commit {head}" in exec_note
        and f"git show {head}:b.bin" in exec_note
        and "git show refs/" not in exec_note and "git show refs/" not in review_note,
        exec_note,
    )
    check(
        "note, base deleted + chat modified: says the base deleted it and the chat's version is the one kept",
        "`bd.txt`: origin/v3.3 deleted it and this chat had modified it. The rebuild kept this chat's "
        "modified version, which re-adds a file origin/v3.3 deleted." in exec_note,
        exec_note,
    )
    check(
        "note, chat deleted + base modified: says the base's version is the one kept",
        "`cd.txt`: this chat deleted it and origin/v3.3 modified it. The rebuild kept origin/v3.3's "
        "version, which undoes this chat's deletion." in exec_note,
        exec_note,
    )
    check(
        "note, binary: the base's version is in place, the chat's is `git show <backup SHA>:<path>`",
        "`b.bin`: both sides changed it and git cannot merge it line by line. The rebuild put origin/v3.3's "
        f"version in place. This chat's version is `git show {head}:b.bin`." in exec_note,
        exec_note,
    )
    check(
        "note lists open conflicts: markers left, and an untouched file whose short markers no scan sees",
        "Files with conflict markers from the rebuild" in exec_note
        and "t.txt (conflict markers left)" in exec_note and "s.txt (unchanged since the rebuild)" in exec_note
        and "each SHA is a commit of the rebuild" in exec_note and "repository setting" not in exec_note,
        exec_note,
    )
    check(
        "note (exec, uncommitted): decide per file, keep the rest, never commit/merge/rebase/reset/stash",
        "Decide for each which version is right" in exec_note
        and "Do not commit, merge, rebase, reset or stash: the harness commits." in exec_note,
        exec_note,
    )
    check(
        "planner gets the same note as the Executor",
        plan_note == exec_note,
    )
    check(
        "note (review): snapshot relative to the tip, nothing of the base dropped, per-file kinds, FAIL rule",
        f"The change snapshot is relative to origin/v3.3 {tip[:7]}" in review_note
        and "dropped or reverted by the conflict resolution in t.txt, s.txt, bd.txt, cd.txt, b.bin" in review_note
        and "still unresolved: t.txt (conflict markers left), s.txt (unchanged since the rebuild)" in review_note
        and "re-adds a file origin/v3.3 deleted" in review_note and "undoes this chat's deletion" in review_note
        and "FAIL if the version now in place drops or reverts origin/v3.3's change" in review_note
        and "Do not commit" not in review_note,
        review_note,
    )

    # Landing blockers on the same rebuilt worktree.
    def _rf_blockers() -> list[str]:
        return [b for b in orch._landing_blockers(turn, [], tip) if b.startswith("conflicts from the rebuild")]

    b0 = _rf_blockers()
    check(
        "blocker: untouched conflicted files block, short markers included (unchanged since the rebuild)",
        b0 == ["conflicts from the rebuild on v3.3 not resolved in t.txt (conflict markers left), "
               "s.txt (unchanged since the rebuild)"],
        repr(b0),
    )
    # The Executor touches t.txt but leaves its markers; s.txt is edited, its short markers removed.
    t_marked = (wt / "t.txt").read_text(encoding="utf-8")
    (wt / "t.txt").write_text(t_marked + "more\n", encoding="utf-8")
    (wt / "s.txt").write_text("s1\nbase-s\nchat-s\ns3\n", encoding="utf-8")
    b1 = _rf_blockers()
    check(
        "blocker: a changed file that still has a marker run stays a blocker; a resolved one does not",
        b1 == ["conflicts from the rebuild on v3.3 not resolved in t.txt (conflict markers left)"],
        repr(b1),
    )
    # Markers re-written longer than seven characters (custom conflict-marker-size=32) still count.
    long_marked = "\n".join(
        ("<" * 32 + line[7:]) if line.startswith("<<<<<<<")
        else ("|" * 32 + line[7:]) if line.startswith("|||||||")
        else ("=" * 32) if line == "======="
        else (">" * 32 + line[7:]) if line.startswith(">>>>>>>")
        else line
        for line in t_marked.split("\n")
    )
    (wt / "t.txt").write_text(long_marked + "more\n", encoding="utf-8")
    b2 = _rf_blockers()
    check(
        "blocker: a changed file with 32-character marker runs stays a blocker (needs builder A's marker regex <{7,})",
        b2 == ["conflicts from the rebuild on v3.3 not resolved in t.txt (conflict markers left)"],
        repr(b2),
    )
    (wt / "t.txt").write_text("l1\nbase\nchat\nl3\n", encoding="utf-8")
    b3 = _rf_blockers()
    note_resolved = orch._refork_note(turn, "exec")
    check(
        "blocker: every conflicted file changed and marker-free -> no rebuild blocker, no open-conflict line",
        b3 == [] and "Files with conflict markers" not in note_resolved and "`b.bin`" in note_resolved,
        repr(b3) + note_resolved,
    )
    (wt / "s.txt").unlink()
    check("blocker: a conflicted file the resolution deleted counts as resolved", _rf_blockers() == [])
    (wt / "s.txt").write_text("s1\nbase-s\nchat-s\ns3\n", encoding="utf-8")

    # The rebuilt work gets committed (e.g. with a FAIL verdict): the note stays, its wording adapts.
    _g(wt, "add", "-A")
    _g(wt, "commit", "--quiet", "-m", "rebuilt work")
    after_exec = orch._refork_note(turn, "exec")
    after_review = orch._refork_note(turn, "review")
    check(
        "note stays after the rebuilt work is committed (until it lands), worded for the commit",
        f"rebuilt it on origin/v3.3 ({tip[:7]}) after a land conflict. The rebuilt work is committed on top of "
        "that commit but has not landed on v3.3 yet." in after_exec
        and "uncommitted edits" not in after_exec
        and "Check that the version now in place is the right one." in after_exec
        and "`bd.txt`: origin/v3.3 deleted it" in after_exec and f"git show {head}:b.bin" in after_exec,
        after_exec,
    )
    check(
        "the Reviewer still gets the rebuild checks after the commit (base changes kept, kinds, FAIL rule)",
        f"relative to origin/v3.3 {tip[:7]}" in after_review and "dropped or reverted" in after_review
        and "`cd.txt`: this chat deleted it" in after_review,
        after_review,
    )
    # Markers committed by a FAIL commit still show up as open in the note and block.
    (wt / "t.txt").write_text(t_marked, encoding="utf-8")
    check(
        "after the commit: markers back in a conflicted file are listed again and block",
        "t.txt (conflict markers left)" in orch._refork_note(turn, "exec") and len(_rf_blockers()) == 1,
    )

    # Legacy / partial records.
    orch.sessions.update(sid, refork_other=json.dumps(["b.bin"]))
    legacy = orch._refork_note(turn, "exec")
    check(
        "a bare-path refork_other (no kind) gets a neutral line, still with the backup SHA",
        f"- `b.bin`: git could not merge it line by line; check which version is in place. This chat's "
        f"version is `git show {head}:b.bin`." in legacy,
        legacy,
    )
    orch.sessions.update(sid, refork_other=json.dumps(other), refork_backup_sha="")
    from_head = orch._refork_note(turn, "exec")
    orch.sessions.update(sid, refork_head="")
    no_sha = orch._refork_note(turn, "exec")
    check(
        "without refork_backup_sha the pre-rebuild head refork_head is named; without both no `git show` at all",
        f"git show {head}:b.bin" in from_head
        and "git show" not in no_sha and "refs/hermes-prefork" not in no_sha and "`b.bin`: both sides" in no_sha,
        no_sha,
    )
    orch.sessions.update(sid, refork_backup_sha=head, refork_head=head)

    # Cleared on landing: nothing shown, nothing blocks (the marker scan of the commit does that).
    orch.sessions.update(sid, refork_tip="")
    check(
        "refork_tip cleared (landed): no note for any stage and no rebuild blocker",
        all(orch._refork_note(turn, m) == "" for m in ("plan", "exec", "review")) and _rf_blockers() == [],
    )
    orch.sessions.update(sid, refork_tip=tip)
    out_turn = _ChatTurn(
        session_id=sid, slug=sid, branch="hermes/rfn", worktree_path=wt, main_dir=repo, cwd=wt,
        base_branch="v3.3", in_worktree=False,
    )
    check(
        "no note outside the chat's worktree (or without a turn)",
        orch._refork_note(out_turn, "exec") == "" and orch._refork_note(None, "exec") == "",
    )

    # Parallel-branch prompts (`_build_stage_prompt`) carry the note per mode; gates never do.
    notes = {m: orch._refork_note(turn, m) for m in ("plan", "exec", "review")}
    built = {
        mode: orch._build_stage_prompt(
            StageConfig(name=mode, provider="agy", model="m", mode=mode),
            "do it",
            plan_path=None,
            plan_text="plan",
            exec_summary="",
            cwd=wt,
            last_reverted_paths=[],
            review_base=tip,
            refork_notes=notes,
        )
        for mode in ("plan", "exec", "review", "gate")
    }
    check(
        "_build_stage_prompt appends the mode's note to plan/exec/review branch prompts, never to a gate",
        built["plan"].endswith(notes["plan"]) and built["exec"].endswith(notes["exec"])
        and built["review"].endswith(notes["review"]) and "Note from the harness: this chat" not in built["gate"]
        and notes["exec"] != notes["review"],
    )

    # The "changed since the rebuild" test hashes the bytes on disk: a clean filter an agent
    # configured in the shared repository never runs with the harness's rights.
    pwned = td_p / "pwned"
    _g(repo, "config", "filter.evil.clean", f"sh -c 'touch {pwned}; cat'")
    (info / "info" / "attributes").write_text("* filter=evil\n", encoding="utf-8")
    (wt / "s.txt").write_text(s_text, encoding="utf-8")  # back to its rebuilt content
    filtered = orch._refork_note(turn, "exec")
    check(
        "no clean filter runs while checking whether a conflicted file changed since the rebuild",
        not pwned.exists() and "s.txt (unchanged since the rebuild)" in filtered,
        filtered,
    )
    _g(repo, "config", "--unset", "filter.evil.clean")
    (info / "info" / "attributes").write_text("", encoding="utf-8")


# ---------------------------------------------------------------- 1b. Which marker lines keep a rebuilt file open
# (round-2 findings: a half-resolved conflict and a leftover diff3 `|||||||` section passed every
# blocker; a file whose own versions hold marker-like lines blocked forever, the note told agents
# to delete them, and classify_conflicts called a kept version with such lines a text conflict)

L = landing.leftover_markers
check(
    "leftover_markers: one marker kind alone counts, `|||||||` too; CRLF and longer runs; 6-character runs, "
    "mid-line runs and `=======` with a label never",
    L(b"a\n>>>>>>> x\n", b"") == [b">>>>>>> x"] and L(b"<<<<<<< x\n", b"") == [b"<<<<<<< x"]
    and L(b"||||||| abc\nold\n", b"") == [b"||||||| abc"]
    and L(b"<<<<<<<\r\n", b"") == [b"<<<<<<<"] and L(b"|" * 32 + b" s\n", b"") == [b"|" * 32 + b" s"]
    and L(b"<<<<<< a\n>>>>>> b\nx <<<<<<< y\n======= z\n", b"") == [],
)
# One diff3 conflict as git writes it in a rebuild: labels are the merge's commit SHAs.
T1, F1, H1 = "1" * 40, "2" * 40, "3" * 40
SHAS = (T1, F1, H1)
label_cases = {
    "full SHA": L(f"a\n<<<<<<< {T1}\n".encode(), b"", shas=SHAS) == [f"<<<<<<< {T1}".encode()],
    "SHA:path (rename)": L(f">>>>>>> {H1}:docs/a.md\n".encode(), b"", shas=SHAS) == [f">>>>>>> {H1}:docs/a.md".encode()],
    "a shortened SHA": L(f"||||||| {F1[:7]}\n".encode(), b"", shas=SHAS) == [f"||||||| {F1[:7]}".encode()],
    "HEAD / a branch name": L(b"<<<<<<< HEAD\nx\n>>>>>>> topic\n", b"", shas=SHAS) == [],
    "no label": L(b"<<<<<<<\n>>>>>>>\n", b"", shas=SHAS) == [],
    "6 characters of a SHA": L(f"<<<<<<< {T1[:6]}\n".encode(), b"", shas=SHAS) == [],
    "another commit": L(f"<<<<<<< {'4' * 40}\n".encode(), b"", shas=SHAS) == [],
    "a rebuild label the base's version holds": L(
        f"<<<<<<< {T1}\n".encode(), f"<<<<<<< {T1}\n".encode(), shas=SHAS
    ) == [],
}
check(
    "leftover_markers: with the rebuild's commits given, only `<<<<<<<`/`|||||||`/`>>>>>>>` lines labelled "
    "with one of them count (full, shortened to 7+, or before `:path`); a documented example's never",
    all(label_cases.values()),
    repr([k for k, v in label_cases.items() if not v]),
)
GIT = f"x\n<<<<<<< {T1}\na\n||||||| {F1}\no\n=======\nb\n>>>>>>> {H1}\ny\n".encode()
sep_cases = {
    "both versions kept": L(b"x\na\n=======\nb\ny\n", b"", merged=GIT, shas=SHAS) == [b"======="],
    "started-from line kept": L(b"x\no\n=======\nb\ny\n", b"", merged=GIT, shas=SHAS) == [b"======="],
    "base's side dropped": L(b"x\n=======\nb\ny\n", b"", merged=GIT, shas=SHAS) == [b"======="],
    "chat's side dropped": L(b"x\na\n=======\ny\n", b"", merged=GIT, shas=SHAS) == [b"======="],
    "CRLF": L(b"x\r\na\r\n=======\r\nb\r\ny\r\n", b"", merged=GIT, shas=SHAS) == [b"======="],
    "at the start of the file": L(b"=======\nb\ny\n", b"", merged=GIT[2:], shas=SHAS) == [b"======="],
    "at the end of the file": L(b"x\na\n=======\n", b"", merged=GIT[:-2], shas=SHAS) == [b"======="],
    "resolved": L(b"x\na\nb\ny\n", b"", merged=GIT, shas=SHAS) == [],
    "merged file unreadable: any beyond the versions' own": L(b"x\na\n=======\nb\ny\n", b"") == [b"======="],
    "merged file unreadable, the base's own underline": L(b"Title\n=======\n", b"Title\n=======\n") == [],
    "other labels": L(b"x\na\n=======\nb\ny\n", b"", merged=GIT, shas=("4" * 40,)) == [],
    "a new heading underline": L(b"Title\n=======\nx\na\nb\ny\n", b"", merged=GIT, shas=SHAS) == [],
    "a blank line after it is not the end of the file": L(
        b"x\na\n=======\n\n", b"", merged=GIT[:-2], shas=SHAS
    ) == [],
    "the base's own underline, resolved": L(
        b"Title\n=======\nx\na\nb\ny\n", b"Title\n=======\n", merged=b"Title\n=======\n" + GIT, shas=SHAS
    ) == [],
    "the base's own underline plus git's separator": L(
        b"Title\n=======\nx\na\n=======\nb\ny\n", b"Title\n=======\n", merged=b"Title\n=======\n" + GIT,
        shas=SHAS,
    ) == [b"======="],
    # The base deleted a section with a 7-character underline: the file has fewer `=======` lines than
    # the chat's version, yet git's separator left between both versions still counts.
    "git's separator, the base deleted another underline": L(
        b"x\na\n=======\nb\ny\n", b"x\na\ny\n", b"S\n=======\nx\no\ny\n", b"S\n=======\nx\nb\ny\n",
        merged=GIT, shas=SHAS,
    ) == [b"======="],
}
# The chat's side holds its own heading underline inside the conflict.
PSEUDO = f"x\n<<<<<<< {T1}\na\n||||||| {F1}\n=======\nT\n=======\nb\n>>>>>>> {H1}\ny\n".encode()
sep_cases.update({
    "a side's own underline kept, a heading added elsewhere": L(
        b"x\na\nT\n=======\nb\ny\nN\n=======\n", b"x\na\ny\n", b"x\ny\n", b"x\nT\n=======\nb\ny\n",
        merged=PSEUDO, shas=SHAS,
    ) == [],
    "a side's own underline kept, git's separator left too": L(
        b"x\na\n=======\nT\n=======\nb\ny\n", b"x\na\ny\n", b"x\ny\n", b"x\nT\n=======\nb\ny\n",
        merged=PSEUDO, shas=SHAS,
    ) == [b"======="],
})
check(
    "leftover_markers: a bare `=======` counts only between the neighbours a conflict in the merged file gave it "
    "(both versions kept, a side dropped, the file's edges, CRLF) more often than the file's versions have it "
    "there; a heading underline, a side's own underline kept, never; the merged file unreadable: fail closed",
    all(sep_cases.values()),
    repr([k for k, v in sep_cases.items() if not v]),
)
check(
    "leftover_markers: lines a version of the file holds are allowed, by count (the base's, the chat's, or both "
    "sides' additions together); binary never",
    L(b"<<<<<<< HEAD\n=======\n>>>>>>> f\n", b"x\n<<<<<<< HEAD\n=======\n>>>>>>> f\n") == []
    and L(b"<<<<<<< a\n<<<<<<< a\n", b"<<<<<<< a\n") == [b"<<<<<<< a"]
    and L(b"<<<<<<< a\n<<<<<<< a\n", b"<<<<<<< a\n", b"t\n", b"t\n<<<<<<< a\n") == []
    and L(b"<<<<<<< a\n<<<<<<< a\n", b"<<<<<<< a\n", b"<<<<<<< a\n", b"<<<<<<< a\n") == [b"<<<<<<< a"]
    and L(b"<<<<<<< a\n", b"", b"<<<<<<< a\n", b"<<<<<<< a\n") == []
    and L(b"<<<<<<< a\n<<<<<<< a\n", b"<<<<<<< a\n", None, b"<<<<<<< a\n<<<<<<< a\n") == []
    and L(b"<<<<<<< a\n", b"", None, None) == [b"<<<<<<< a"]
    and L(b"\x00<<<<<<< a\n>>>>>>> b\n", b"") == [],
)

EXAMPLE = "<<<<<<< HEAD\nours\n=======\ntheirs\n>>>>>>> feature\n"
SLACK_FROM = "Guide\n\nInstall\n=======\n\nRun make.\n\nUsage\n-----\n\nCall it once.\n"
EX2_FROM = "# Conflicts\n\nExample:\n\n<<<<<<< HEAD\nold ours\n=======\nold theirs\n>>>>>>> topic\n\nEnd.\n"
REBUILT = ("app.py", "doc.md", "ex.md", "ex2.md", "guide.rst", "own.rst", "sec.rst", "slack.rst")
with tempfile.TemporaryDirectory(prefix="rfn_mark_") as td:
    td_p = Path(td)
    repo = td_p / "repo"
    _g(td_p, "init", "--quiet", "-b", "v3.3", str(repo))

    def _write(files: dict[str, str | None]) -> None:
        for rel, text in files.items():
            if text is None:
                (repo / rel).unlink()
            else:
                (repo / rel).write_text(text, encoding="utf-8")
        _g(repo, "add", "-A")

    _write({
        "doc.md": "# Resolving conflicts\nintro\n" + EXAMPLE + "end\n",
        "app.py": "a\nb\nc\n",
        "guide.rst": "Title\n=======\n\ntext\n",
        "gone.md": "g1\n" + EXAMPLE,
        "kept.md": "k1\n" + EXAMPLE,
        "sec.rst": "Top\n\nOld part\n=======\n\nold text\n",
        "ex.md": "Intro\n" + EXAMPLE + "after\n",
        "slack.rst": SLACK_FROM,
        "own.rst": "Guide\n\nIntro text.\n",
        "ex2.md": EX2_FROM,
    })
    _g(repo, "commit", "--quiet", "-m", "fork")
    fork = _out(repo, "rev-parse", "HEAD")
    _g(repo, "switch", "--quiet", "-c", "chat")
    _write({
        "doc.md": "# Resolving conflicts\nintro chat\n" + EXAMPLE + "end\n",
        "app.py": "a\nchat-b\nc\n",
        "guide.rst": "Title\n=======\n\ntext chat\n\nNew part\n=========\n\nmore\n",
        "gone.md": "g1 chat\n" + EXAMPLE,
        "kept.md": None,
        "sec.rst": "Top\n\nOld part\n=======\n\nchat text\n",
        "ex.md": "Intro\n" + EXAMPLE.replace("ours", "mine") + "after\n",
        "slack.rst": SLACK_FROM.replace("Call it once.", "Call it twice."),
        "own.rst": "Guide\n\nIntro text.\n\nTesting\n=======\n\nRun make check.\n",
        "ex2.md": EX2_FROM.replace("old ours\n=======\nold theirs", "mine\n||||||| base\noriginal\n=======\nyours"),
    })
    _g(repo, "commit", "--quiet", "-m", "chat")
    head = _out(repo, "rev-parse", "HEAD")
    _g(repo, "switch", "--quiet", "v3.3")
    _write({
        "doc.md": "# Resolving conflicts\nintro base\n" + EXAMPLE + "end\n",
        "app.py": "a\nbase-b\nc\n",
        "guide.rst": "Title\n=======\n\ntext base\n",
        "gone.md": None,
        "kept.md": "k1 base\n" + EXAMPLE,
        "sec.rst": "Top\n",
        "ex.md": "Intro\nafter\n",
        "slack.rst": "Guide\n\nUsage\n-----\n\nCall it once per run.\n",
        "own.rst": "Guide\n\nIntro text.\n\nRun make to build.\n",
        "ex2.md": EX2_FROM.replace("old ours\n=======\nold theirs", "ours\n=======\ntheirs"),
    })
    _g(repo, "commit", "--quiet", "-m", "base")
    tip = _out(repo, "rev-parse", "HEAD")
    tree, conflicts, err = landing.refork_tree(repo, tip, head, fork)
    text_paths, other, unknown, cerr = landing.classify_conflicts(repo, fork, tip, head, tree, conflicts)
    check(
        "classify_conflicts: a deleted-on-one-side file whose kept version holds a conflict example is still "
        "base_deleted / chat_deleted, never a text conflict; real text conflicts are text",
        not err and not cerr and sorted(text_paths) == list(REBUILT) and not unknown
        and sorted(other, key=lambda i: i["path"]) == [
            {"path": "gone.md", "kind": "base_deleted"}, {"path": "kept.md", "kind": "chat_deleted"},
        ],
        f"{err!r} {cerr!r} {text_paths!r} {other!r} {unknown!r}",
    )
    wt = td_p / "wt"
    _g(repo, "worktree", "add", "--quiet", "-b", "hermes/rfm", str(wt), tip)
    landing.restore_worktree_state(wt, tree)
    merged = {rel: (wt / rel).read_text(encoding="utf-8") for rel in REBUILT}
    cfg = HarnessConfig(
        readonly_sandbox="off", workspace_dir=repo, state_dir=td_p / "state", worktree_isolation=True,
        land_mode="auto", pipelines={"x": [StageConfig(name="Executor", provider="agy", model="m", mode="exec")]},
    )
    orch = _orch(cfg)
    sid = "rfm"
    turn = _ChatTurn(
        session_id=sid, slug=sid, branch="hermes/rfm", worktree_path=wt, main_dir=repo, cwd=wt,
        base_branch="v3.3", in_worktree=True, fork_sha=tip, turn_start_sha=tip,
    )
    orch.sessions.update(
        sid, base_branch="v3.3", branch="hermes/rfm", worktree=str(wt), fork_sha=tip, last_land_status="reforked",
        refork_state="applied", refork_head=head, refork_tip=tip, refork_from=fork, refork_tree=tree,
        refork_backup="refs/hermes-prefork/rfm/1", refork_backup_sha=head, refork_conflicts=json.dumps(text_paths),
        refork_other=json.dumps(other), refork_last=f"{head}:{tip}",
    )

    def _open() -> dict[str, str]:
        return dict(orch._refork_open_conflicts(turn, orch.sessions.get(sid)))

    def _put(rel: str, text: str) -> None:
        (wt / rel).write_text(text, encoding="utf-8")

    def _drop(rel: str, *starts: str) -> str:
        """The merged file without its lines that start with any of ``starts``."""
        return "".join(line for line in merged[rel].splitlines(keepends=True) if not line.startswith(starts))

    check(
        "every rebuilt text conflict starts open (git's diff3 markers are labelled with commit SHAs)",
        _open() == {path: "conflict markers left" for path in REBUILT}
        and f"<<<<<<< {tip}" in merged["app.py"] and f"||||||| {fork}" in merged["app.py"],
        repr(_open()) + merged["app.py"],
    )
    _put("doc.md", "# Resolving conflicts\nintro base and chat\n" + EXAMPLE + "end\n")
    _put("guide.rst", "Title\n=======\n\ntext base and chat\n\nNew part\n=========\n\nmore\n")
    opened = _open()
    check(
        "resolved files keep the conflict example the base's version has and the heading underline the chat "
        "added: never a blocker (they used to block the chat forever)",
        "doc.md" not in opened and "guide.rst" not in opened and "app.py" in opened,
        repr(opened),
    )
    _put("guide.rst", "Title\n=======\n\ntext base and chat\n\nInstall\n=======\n\nrun it\n\nNew part\n=========\n\nmore\n")
    _put("sec.rst", "Top\n\nOld part\n=======\n\nchat text\n")
    _put("ex.md", "Intro\n" + EXAMPLE.replace("ours", "mine") + "after\n")
    opened = _open()
    check(
        "a heading underline the resolution adds, the chat's section the base deleted (with its underline) and "
        "the chat's edited example the base deleted are content: never a blocker (they used to block forever)",
        not {"guide.rst", "sec.rst", "ex.md"} & set(opened) and "app.py" in opened,
        repr(opened),
    )
    _put("ex.md", "Intro\nafter\n")
    _put("sec.rst", "Top\n")
    check("keeping the base's deletion resolves them too", not {"sec.rst", "ex.md"} & set(_open()), repr(_open()))
    # Review round 4: the base deleted an underlined section and a conflict elsewhere is half resolved;
    # the chat's own underline inside a conflict kept as it was, with a heading added; both sides'
    # rewritten documented examples kept.
    _put("slack.rst", "Guide\n\nUsage\n-----\n\nCall it once per run.\n=======\nCall it twice.\n")
    _put("own.rst", "Guide\n\nIntro text.\n\nRun make to build.\n\nTesting\n=======\n\nRun make check.\n\nNotes\n=======\n\nSee above.\n")
    _put("ex2.md", EX2_FROM.replace("old ours\n=======\nold theirs", "ours\n=======\ntheirs")
         + "\nWith diff3:\n\n<<<<<<< HEAD\nmine\n||||||| base\noriginal\n=======\nyours\n>>>>>>> topic\n")
    opened = _open()
    check(
        "git's `=======` left between both versions stays open though the base deleted another underline; a "
        "side's own underline kept with a heading added, and both sides' rewritten examples kept, are resolved",
        opened.get("slack.rst") == "conflict markers left" and "own.rst" not in opened and "ex2.md" not in opened,
        repr(opened),
    )
    _put("slack.rst", "Guide\n\nUsage\n-----\n\nCall it once per run, or twice.\n")
    check("resolved: nothing left open there", "slack.rst" not in _open(), repr(_open()))
    _put("guide.rst", "Title\n=======\n\ntext base\n=======\ntext chat\n\nNew part\n=========\n\nmore\n")
    check(
        "git's `=======` left between the two versions still counts in a file whose title underline matches it",
        _open().get("guide.rst") == "conflict markers left",
        repr(_open()),
    )
    _put("guide.rst", "Title\n=======\n\ntext base and chat\n\nNew part\n=========\n\nmore\n")
    half = {
        "only `>>>>>>>` deleted (half resolved)": _drop("app.py", ">>>>>>>"),
        "only the opening line left": _drop("app.py", "|||||||", "=======", ">>>>>>>"),
        "only the closing line left": _drop("app.py", "<<<<<<<", "|||||||", "======="),
        "the diff3 `|||||||` section left": _drop("app.py", "<<<<<<<", "=======", ">>>>>>>"),
        "a lone `=======` left": _drop("app.py", "<<<<<<<", "|||||||", ">>>>>>>"),
    }
    still = {}
    for label, text in half.items():
        _put("app.py", text)
        still[label] = _open().get("app.py", "")
        blk = [b for b in orch._landing_blockers(turn, [], tip) if b.startswith("conflicts from the rebuild")]
        still[label] += " | " + (blk[0] if blk else "")
    check(
        "a half-resolved conflict stays open and a landing blocker: one marker kind alone, a leftover "
        "`|||||||` section, a lone `=======`",
        all(v.startswith("conflict markers left | conflicts from the rebuild on v3.3 not resolved in app.py "
                         "(conflict markers left)") for v in still.values()),
        repr(still),
    )
    _put("doc.md", "# Resolving conflicts\nintro base\n=======\nintro chat\n" + EXAMPLE + "end\n")
    check(
        "git's `=======` left between the two versions, in a file whose own example has one, still counts",
        _open().get("doc.md") == "conflict markers left",
        repr(_open()),
    )
    _put("doc.md", "# Resolving conflicts\nintro base and chat\n" + EXAMPLE + "end\n")
    # An agent swaps, through a replace ref, the base's app.py blob for one holding git's marker lines.
    base_blob = _out(repo, "rev-parse", f"{tip}:app.py")
    fake = _g(repo, "hash-object", "-w", "--stdin", input_text=merged["app.py"]).stdout.strip()
    _g(repo, "replace", base_blob, fake)
    _put("app.py", half["only `>>>>>>>` deleted (half resolved)"])
    seen_base = _g(wt, "cat-file", "blob", f"{tip}:app.py").stdout
    armed = seen_base == merged["app.py"] and landing.leftover_markers(
        (wt / "app.py").read_bytes(), seen_base.encode()
    ) == []
    replaced_open = _open().get("app.py")
    _g(repo, "replace", "-d", base_blob)
    check(
        "the versions are read without the shared repository's replace refs (an agent cannot make git's markers "
        "look like the base's own lines)",
        armed and replaced_open == "conflict markers left",
        f"armed={armed} {replaced_open!r}",
    )
    _put("app.py", "a\nbase-b\nchat-b\nc\n")
    check("every conflict resolved, examples kept: nothing open", _open() == {}, repr(_open()))

    exec_note = orch._refork_note(turn, "exec")
    _put("app.py", merged["app.py"])
    exec_open = orch._refork_note(turn, "exec")
    review_note = orch._refork_note(turn, "review")
    check(
        "the note says which marker lines to remove (the four git wrote and the started-from section) and to keep "
        "marker-like lines the file's own versions have; never 'remove every marker line'",
        "remove every marker line" not in exec_open and "remove each of those four marker lines" in exec_open
        and "between `|||||||` and `=======`" in exec_open and "are part of the file: keep them" in exec_open
        and "repository setting" not in exec_open
        and "app.py (conflict markers left)" in exec_open and "Files with conflict markers" not in exec_note,
        exec_open,
    )
    check(
        "the Reviewer's FAIL rule is about marker lines git wrote in the rebuild (SHA-labelled, one alone too, "
        "or a `=======` between the two versions); other marker-like lines are content",
        "FAIL if a conflict marker git wrote in the rebuild is left" in review_note
        and "labelled with a commit SHA (one alone too)" in review_note
        and "a `=======` line still between the two versions" in review_note
        and "heading underline, a documented example, a test fixture) are content" in review_note
        and "FAIL if any conflict marker line is left" not in review_note,
        review_note,
    )
    check(
        "the note says the base deleted a file whose kept version holds a conflict example (not 'markers left')",
        "`gone.md`: origin/v3.3 deleted it and this chat had modified it" in exec_open
        and "`kept.md`: this chat deleted it and origin/v3.3 modified it" in exec_open,
        exec_open,
    )
    # Nothing of the chat's work left (an Executor reset everything): the Reviewer is told so.
    _g(wt, "reset", "--quiet", "--hard")
    _g(wt, "clean", "--quiet", "-fd")
    empty_review = orch._refork_note(turn, "review")
    check(
        "with nothing of the chat's work left in the worktree the Reviewer is told to PASS only if that is right",
        f"Nothing of this chat's work is left in the worktree: the resolution kept origin/v3.3's version everywhere "
        f"(the chat's work is commit {head})" in empty_review and "FAIL if it silently loses this chat's work" in empty_review
        and "Nothing of this chat's work" not in orch._refork_note(turn, "exec"),
        empty_review,
    )


with tempfile.TemporaryDirectory(prefix="rfn_prune_") as td:
    repo = Path(td) / "repo"
    _g(Path(td), "init", "--quiet", "-b", "v3.3", str(repo))
    (repo / "f.txt").write_text("a\nb\nc\n", encoding="utf-8")
    _g(repo, "add", "-A")
    _g(repo, "commit", "--quiet", "-m", "fork")
    p_fork = _out(repo, "rev-parse", "HEAD")
    _g(repo, "switch", "--quiet", "-c", "chat")
    (repo / "f.txt").write_text("a\nb chat\nc\n", encoding="utf-8")
    _g(repo, "commit", "--quiet", "-am", "chat")
    p_head = _out(repo, "rev-parse", "HEAD")
    _g(repo, "switch", "--quiet", "v3.3")
    (repo / "f.txt").write_text("a\nb base\nc\n", encoding="utf-8")
    _g(repo, "commit", "--quiet", "-am", "base")
    p_tip = _out(repo, "rev-parse", "HEAD")
    p_tree, p_conf, p_err = landing.refork_tree(repo, p_tip, p_head, p_fork)
    half = "a\nb base\n=======\nb chat\nc\n"
    (repo / "f.txt").write_text(half, encoding="utf-8")

    def _p_open() -> list[tuple[str, str]]:
        return landing.refork_open_conflicts(
            repo, ["f.txt"], tree=p_tree, base=p_tip, merge_base=p_fork, head=p_head
        )

    before_gc = _p_open()
    _g(repo, "commit", "--quiet", "-am", "the agent commits its resolution")
    _g(repo, "gc", "--quiet", "--prune=now")
    pruned = _g(repo, "cat-file", "-e", p_tree).returncode != 0
    check(
        "the merged tree pruned (the agent committed, git gc ran): git's `=======` left still counts (fail closed)",
        not p_err and p_conf == ["f.txt"] and before_gc == [("f.txt", "markers")] and pruned
        and _p_open() == [("f.txt", "markers")],
        f"{p_err!r} {p_conf!r} {before_gc!r} pruned={pruned} {_p_open()!r}",
    )


# ---------------------------------------------------------------- 2. End to end: parallel stages, fan-out, blockers
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_lander import ContractLander as _MiniLander  # noqa: E402  (the real lander's answers)


def _turn(orch: HarnessOrchestrator, model: str, session: str, text: str) -> tuple[str, str, list[str]]:
    reasoning: list[str] = []
    content: list[str] = []
    errors: list[str] = []
    for delta in orch.run_stream(model, [{"role": "user", "content": text}], session_id=session):
        if delta.reasoning:
            reasoning.append(delta.reasoning)
        if delta.content:
            content.append(delta.content)
        if delta.is_error:
            errors.append(delta.error_text)
    return "".join(reasoning), "".join(content), errors


DOC_EXAMPLE = "<<<<<<< HEAD\nours\n=======\ntheirs\n>>>>>>> feature\n"
DOC_BASE = "# Resolving conflicts\nintro base\n" + DOC_EXAMPLE + "end\n"
DOC_FIXED = "# Resolving conflicts\nintro base and chat\n" + DOC_EXAMPLE + "end\n"
DOC_MERGED = (
    "# Resolving conflicts\n<<<<<<< origin\nintro base\n||||||| fork\nintro\n=======\nintro chat\n>>>>>>> chat\n"
    + DOC_EXAMPLE + "end\n"
)

with tempfile.TemporaryDirectory(prefix="rfn_e2e_") as td:
    td_p = Path(td)
    origin = td_p / "origin.git"
    _g(td_p, "init", "--quiet", "--bare", "-b", "v3.3", str(origin))
    seed = td_p / "seed"
    _g(td_p, "clone", "--quiet", str(origin), str(seed))
    (seed / "app.py").write_text("one\ntwo\nthree\n", encoding="utf-8")
    (seed / "img.bin").write_bytes(b"\x00\x01ORIG")
    _g(seed, "add", "-A")
    _g(seed, "commit", "--quiet", "-m", "init")
    _g(seed, "push", "--quiet", "origin", "HEAD:refs/heads/v3.3")
    dev = td_p / "dev"
    dev.mkdir()
    main_repo = dev / "v3"
    _g(td_p, "clone", "--quiet", "-b", "v3.3", str(origin), str(main_repo))

    bins = td_p / "bin"
    bins.mkdir()
    plan_log = td_p / "plan.jsonl"
    exec_log = td_p / "exec.jsonl"
    rev_log = td_p / "rev.jsonl"
    pkgs = json.dumps([
        {"name": "ui", "goal": "Build ui", "files": ["ui/**"]},
        {"name": "api", "goal": "Build api", "files": ["api/**"]},
    ])
    (bins / "codex").write_text(
        "#!/usr/bin/env python3\n"
        "import json, re, sys\n"
        "prompt = sys.argv[-1]\n"
        "bm = re.search(r\"parallel branch '([^']+)'\", prompt)\n"
        "fm = re.search(r'FEATURE=(\\w+)', prompt)\n"
        f"with open({str(plan_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'prompt': prompt, 'branch': bm.group(1) if bm else '', 'feature': fm.group(1) if fm else ''}) + '\\n')\n"
        "plan = 'Plan: do it.'\n"
        "if re.search(r'\\bPKG\\b', prompt.split('User Request:')[-1]):\n"
        f"    plan += '\\n\\n```harness-packages\\n' + {pkgs!r} + '\\n```\\n'\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'rfn-plan'}), flush=True)\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': plan}}), flush=True)\n"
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
        "    emit('[FORWARD_TO_TREE]', 'rfn-gate')\n"
        "    sys.exit(0)\n"
        "req = prompt.split('User Request:')[-1]\n"
        "bm = re.search(r\"parallel branch '([^']+)'\", prompt)\n"
        "branch = bm.group(1) if bm else ''\n"
        "fm = re.search(r'FEATURE=(\\w+)', req)\n"
        "feature = fm.group(1) if fm else 'none'\n"
        "note = 'Note from the harness: this chat' in prompt\n"
        f"with open({str(exec_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'prompt': prompt, 'branch': branch, 'feature': feature, 'note': note}) + '\\n')\n"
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
        "if note and 'HALFDOC' not in req:\n"
        "    for f in subprocess.run(['git', 'ls-files', '-mo', '--exclude-standard'], capture_output=True, text=True).stdout.split():\n"
        "        p = Path(f)\n"
        "        try:\n"
        "            text = p.read_text(encoding='utf-8')\n"
        "        except (OSError, UnicodeDecodeError):\n"
        "            continue\n"
        "        if '\\n<<<<<<<' in '\\n' + text:\n"
        "            resolve(p)\n"
        "if 'FIXSMD' in req:\n"
        "    Path('s.md').write_text('x\\nbase\\nchat\\n', encoding='utf-8')\n"
        "if 'HALFDOC' in req:\n"
        "    p = Path('doc.md')\n"
        "    p.write_text(''.join(l for l in p.read_text(encoding='utf-8').splitlines(True) if not l.startswith('>>>>>>> ') or l == '>>>>>>> feature\\n'), encoding='utf-8')\n"
        "if 'FIXDOC' in req:\n"
        f"    Path('doc.md').write_text({DOC_FIXED!r}, encoding='utf-8')\n"
        "target = Path(branch.lower()) / (feature + '.txt') if branch else Path('single_' + feature + '.txt')\n"
        "target.parent.mkdir(parents=True, exist_ok=True)\n"
        "target.write_text(feature + '\\n', encoding='utf-8')\n"
        "emit('Executed ' + (branch or 'single') + '.', 'rfn-exec')\n",
        encoding="utf-8",
    )
    (bins / "claude").write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        f"with open({str(rev_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'prompt': prompt}) + '\\n')\n"
        "out = 'Reviewed.\\nHARNESS_REVIEW: PASS'\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 'rfn-rev'}), flush=True)\n"
        "print(json.dumps({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': out}}}), flush=True)\n"
        "print(json.dumps({'type': 'result', 'session_id': 'rfn-rev', 'is_error': False, 'result': out}), flush=True)\n",
        encoding="utf-8",
    )
    for fake in bins.iterdir():
        fake.chmod(0o755)

    planner = StageConfig(name="Planner", provider="codex", model="gpt-6.3-astra", effort="xhigh", mode="plan", sandbox="read-only")
    executor = StageConfig(name="Executor", provider="agy", model="gemini-4-neon-xhigh", effort="xhigh", mode="exec", sandbox="workspace-write")
    reviewer = StageConfig(name="Reviewer", provider="claude", model="opus", effort="max", mode="review", sandbox="workspace-write")
    architects = StageConfig(
        name="Architects", provider="codex", model="gpt-6.3-astra", mode="plan", sandbox="read-only",
        branches=[
            StageConfig(name="Arch A", provider="codex", model="gpt-6.3-astra", mode="plan", sandbox="read-only"),
            StageConfig(name="Arch B", provider="codex", model="gpt-6.3-astra", mode="plan", sandbox="read-only"),
        ],
    )
    builders = StageConfig(
        name="Builders", provider="agy", model="gemini-4-neon-xhigh", mode="exec",
        branches=[
            StageConfig(name="Backend", provider="agy", model="gemini-4-neon-xhigh", mode="exec", sandbox="workspace-write"),
            StageConfig(name="Frontend", provider="agy", model="gemini-4-neon-xhigh", mode="exec", sandbox="workspace-write"),
        ],
    )
    cfg = HarnessConfig(
        readonly_sandbox="off",
        workspace_dir=main_repo,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="auto",
        land_wait_s=30.0,
        exec_fanout="auto",
        exec_fanout_max=4,
        cli_commands={name: str(bins / name) for name in ("codex", "agy", "claude")},
        pipelines={"par": [architects, builders, reviewer], "fan": [planner, executor, reviewer]},
    )
    orch = _orch(cfg)
    lander = _MiniLander(cfg.land_queue_dir, main_repo, td_p / "land-tmp").start()

    def _logs(path: Path, **match: str) -> list[dict]:
        if not path.is_file():
            return []
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [row for row in rows if all(row.get(k) == v for k, v in match.items())]

    def _origin(path: str) -> str:
        return _g(origin, "show", f"v3.3:{path}").stdout

    def _base_push(path: str, text: str) -> None:
        _g(seed, "fetch", "--quiet", "origin")
        _g(seed, "reset", "--quiet", "--hard", "origin/v3.3")
        (seed / path).write_text(text, encoding="utf-8")
        _g(seed, "add", "-A")
        _g(seed, "commit", "--quiet", "-m", f"base: {path}")
        _g(seed, "push", "--quiet", "origin", "HEAD:refs/heads/v3.3")

    def _simulate_rebuild(session: str, files: dict[str, str], conflicts: list[str], other: list[dict]) -> tuple[str, str]:
        """The state a rebuild leaves (builders A/B): branch on the lander's base, merged files
        uncommitted, refork_* recorded. Returns (tip, pre-rebuild head)."""
        rec = orch.sessions.get(session)
        wt = Path(rec["worktree"])
        old_head = _out(wt, "rev-parse", "HEAD")
        _g(main_repo, "fetch", "--quiet", "origin")
        tip = _out(main_repo, "rev-parse", "origin/v3.3")
        _g(wt, "reset", "--quiet", "--hard", tip)
        for rel, text in files.items():
            # Git labels a rebuild's markers with the merge's commit SHAs.
            text = (
                text.replace("<<<<<<< origin\n", f"<<<<<<< {tip}\n")
                .replace("||||||| fork\n", f"||||||| {rec.get('fork_sha', '')}\n")
                .replace(">>>>>>> chat\n", f">>>>>>> {old_head}\n")
            )
            (wt / rel).parent.mkdir(parents=True, exist_ok=True)
            (wt / rel).write_text(text, encoding="utf-8")
        _g(wt, "add", "-A")
        tree = _out(wt, "write-tree")
        _g(wt, "reset", "--quiet")
        slug = Path(rec["worktree"]).name
        landing.unlink_quiet(landing.result_path(cfg.land_queue_dir, slug))
        orch.sessions.update(
            session,
            fork_sha=tip, head_sha="", last_land_status="reforked", land_intent="",
            refork_state="applied", refork_head=old_head, refork_tip=tip, refork_from=rec.get("fork_sha", ""),
            refork_tree=tree, refork_backup=f"refs/hermes-prefork/{slug}/1", refork_backup_sha=old_head,
            refork_conflicts=json.dumps(conflicts), refork_other=json.dumps(other), refork_last=f"{old_head}:{tip}",
        )
        return tip, old_head

    try:
        # A. Parallel planner + parallel builders: normal turn, then a pending rebuild.
        r1, c1, e1 = _turn(orch, "par", "rfn-par", "FEATURE=p1")
        check(
            "baseline: parallel Builders run as two branches and the turn lands",
            not e1 and "✓ Landed on v3.3" in c1
            and sorted(r["branch"] for r in _logs(exec_log, feature="p1")) == ["Backend", "Frontend"],
            c1[-600:] + repr(e1),
        )
        _base_push("app.py", "one\nbase-two\nthree\n")
        par_tip, par_old = _simulate_rebuild(
            "rfn-par",
            {
                "app.py": "one\n<<<<<<< origin\nbase-two\n||||||| fork\ntwo\n=======\nchat-two\n>>>>>>> chat\nthree\n",
                "chat_p.txt": "chat\n",
            },
            ["app.py"],
            [{"path": "img.bin", "kind": "binary"}],
        )
        r2, c2, e2 = _turn(orch, "par", "rfn-par", "FEATURE=p2")
        arch2 = _logs(plan_log, feature="p2")
        exec2 = _logs(exec_log, feature="p2")
        rev2 = [r for r in _logs(rev_log) if "FEATURE=p2" in r["prompt"]]
        check(
            "parallel planner branches get the rebuild note (with the backup commit SHA)",
            sorted(r["branch"] for r in arch2) == ["Arch A", "Arch B"]
            and all("Note from the harness: this chat's work could not land" in r["prompt"] for r in arch2)
            and all(f"git show {par_old}:img.bin" in r["prompt"] for r in arch2)
            and all("app.py (conflict markers left)" in r["prompt"] for r in arch2),
            repr([(r["branch"], "Note from the harness" in r["prompt"]) for r in arch2]),
        )
        check(
            "while a rebuild is pending the parallel exec stage runs as ONE Executor, told about the rebuild",
            len(exec2) == 1 and exec2[0]["branch"] == "" and exec2[0]["note"]
            and "Files with conflict markers from the rebuild" in exec2[0]["prompt"]
            and "Builders: one Executor (Backend) instead of 2 parallel branches" in r2,
            repr([(r["branch"], r["note"]) for r in exec2]) + r2[-800:],
        )
        check(
            "the resolved rebuild lands; the Reviewer was told to check against the rebuilt base",
            not e2 and "✓ Landed on v3.3" in c2 and _origin("app.py") == "one\nbase-two\nchat-two\nthree\n"
            and _origin("chat_p.txt") == "chat\n" and _origin("single_p2.txt") == "p2\n"
            and len(rev2) == 1 and f"relative to origin/v3.3 {par_tip[:7]}" in rev2[0]["prompt"],
            c2[-800:] + repr(_origin("app.py")),
        )
        r3, c3, e3 = _turn(orch, "par", "rfn-par", "FEATURE=p3")
        check(
            "after the rebuilt work landed: parallel branches again, no note",
            "✓ Landed on v3.3" in c3 and sorted(r["branch"] for r in _logs(exec_log, feature="p3")) == ["Backend", "Frontend"]
            and not any(r["note"] for r in _logs(exec_log, feature="p3"))
            and not any("Note from the harness: this chat" in r["prompt"] for r in _logs(plan_log, feature="p3"))
            and not orch.sessions.get("rfn-par").get("refork_tip"),
            c3[-600:],
        )

        # B. Fan-out never splits the work while a rebuild is pending; it does again once landed.
        rf1, cf1, ef1 = _turn(orch, "fan", "rfn-fan", "FEATURE=f1 PKG")
        check(
            "baseline: the Planner's packages fan the Executor out",
            "⇉ Fan-out: 2 parallel executors" in rf1 and sorted(r["branch"] for r in _logs(exec_log, feature="f1")) == ["api", "ui"]
            and "✓ Landed on v3.3" in cf1,
            rf1[-600:] + cf1[-400:],
        )
        _simulate_rebuild("rfn-fan", {"chat_f.txt": "chat\n"}, [], [{"path": "img.bin", "kind": "binary"}])
        rf2, cf2, ef2 = _turn(orch, "fan", "rfn-fan", "FEATURE=f2 PKG")
        exec_f2 = _logs(exec_log, feature="f2")
        check(
            "no fan-out while a rebuild is pending (one Executor, told about the rebuild); it lands",
            "⇉ Fan-out" not in rf2 and len(exec_f2) == 1 and exec_f2[0]["branch"] == "" and exec_f2[0]["note"]
            and "✓ Landed on v3.3" in cf2 and _origin("chat_f.txt") == "chat\n",
            rf2[-600:] + cf2[-400:],
        )
        rf3, cf3, ef3 = _turn(orch, "fan", "rfn-fan", "FEATURE=f3 PKG")
        check(
            "fan-out is back once the rebuilt work landed",
            "⇉ Fan-out: 2 parallel executors" in rf3 and len(_logs(exec_log, feature="f3")) == 2,
            rf3[-600:],
        )

        # C. A conflicted file with markers no scan recognises (custom conflict-marker-size=3),
        # never touched after the rebuild, keeps the commit from landing; resolving it lands.
        rk1, ck1, ek1 = _turn(orch, "fan", "rfn-blk", "FEATURE=k1")
        _base_push("s.md", "x\nbase\n")
        _simulate_rebuild(
            "rfn-blk",
            {"s.md": "x\n<<< origin\nbase\n||| fork\n===\nchat\n>>> chat\n"},
            ["s.md"],
            [],
        )
        rk2, ck2, ek2 = _turn(orch, "fan", "rfn-blk", "FEATURE=k2")
        blk_reqs = [r for r in lander.seen if r.get("session") == Path(orch.sessions.get("rfn-blk")["worktree"]).name]
        check(
            "an untouched rebuild conflict with 3-character markers forces FAIL: pushed, never landed",
            "Verdict forced to FAIL" in ck2
            and "conflicts from the rebuild on v3.3 not resolved in s.md (unchanged since the rebuild)" in ck2
            and blk_reqs and blk_reqs[-1]["verdict"] == "FAIL"
            and _origin("s.md") == "x\nbase\n" and _origin("single_k2.txt") == "",
            ck2[-800:],
        )
        rk3, ck3, ek3 = _turn(orch, "fan", "rfn-blk", "FEATURE=k3 FIXSMD")
        check(
            "the next turn is still told about it; once the file is resolved the chat lands",
            "✓ Landed on v3.3" in ck3 and _origin("s.md") == "x\nbase\nchat\n" and _origin("single_k2.txt") == "k2\n"
            and any("s.md (unchanged since the rebuild)" in r["prompt"] for r in _logs(exec_log, feature="k3")),
            ck3[-800:],
        )

        # D. A conflicted file whose base version documents a conflict example: half resolved it
        # never lands; resolved with the example kept, it lands (it used to block forever).
        _turn(orch, "fan", "rfn-doc", "FEATURE=d1")
        _base_push("doc.md", DOC_BASE)
        _simulate_rebuild("rfn-doc", {"doc.md": DOC_MERGED}, ["doc.md"], [])
        rd2, cd2, ed2 = _turn(orch, "fan", "rfn-doc", "FEATURE=d2 HALFDOC")
        check(
            "a half-resolved conflict (only its `>>>>>>>` line removed) forces FAIL: pushed, never landed",
            "Verdict forced to FAIL" in cd2
            and "conflicts from the rebuild on v3.3 not resolved in doc.md (conflict markers left)" in cd2
            and _origin("doc.md") == DOC_BASE and _origin("single_d2.txt") == "",
            cd2[-800:],
        )
        rd3, cd3, ed3 = _turn(orch, "fan", "rfn-doc", "FEATURE=d3 FIXDOC")
        d3_exec = _logs(exec_log, feature="d3")
        check(
            "resolved with the base's documented conflict example kept, the chat lands (example intact)",
            "✓ Landed on v3.3" in cd3 and "Verdict forced to FAIL" not in cd3 and _origin("doc.md") == DOC_FIXED
            and _origin("single_d3.txt") == "d3\n"
            and any("are part of the file: keep them" in r["prompt"] for r in d3_exec),
            cd3[-800:],
        )
    finally:
        lander.close()


# ---------------------------------------------------------------- Report
failed = [r for r in results if not r[1]]
for name, ok, detail in results:
    if not ok:
        print(f"FAIL  {name}  {detail[-1500:]}")
print(f"\n{len(results) - len(failed)}/{len(results)} refork note checks passed.")
sys.exit(1 if failed else 0)
