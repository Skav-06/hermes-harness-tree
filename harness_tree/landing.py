"""Per-chat git worktrees, turn commits, and the host land-queue handoff.

When ``worktree_isolation`` is on, every Hermes chat works in its own git worktree
``<worktree_root>/<slug>`` checked out on branch ``hermes/<slug>``. After a turn that
changed files, the harness commits the work on that branch and (unless
``land_mode`` is ``off``) drops a ``<slug>.request.json`` file into
``<state_dir>/land-queue/``. A lander process on the host (which holds the GitHub
credentials the container never sees) squashes ``fork_sha..head_sha`` onto the base
branch, pushes, and answers with ``<slug>.result.json``.

Everything here is plain ``git`` plumbing with no knowledge of the pipeline; the
orchestrator in ``pipeline.py`` decides when to call it.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from .gitsafe import git_cmd, git_env

BRANCH_PREFIX = "hermes/"
REVIEW_MARKER = "HARNESS_REVIEW:"
LAND_PROTOCOL_VERSION = 1
LAND_MODES = ("auto", "branch", "off")
LAND_RESULT_STATUSES = ("landed", "conflict", "branch_pushed", "error")
HARNESS_DIR_NAME = ".harness_tree"

_REVIEW_LINE_RE = re.compile(
    r"^[\s>*_`#-]*HARNESS_REVIEW:[*_`\s]*(PASS|FAIL)\b(.*)$",
    re.IGNORECASE,
)


def run_git(
    cwd: Path,
    *args: str,
    input_text: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``git <args>`` in ``cwd`` without prompting; never raises for git failures.

    Hooks, fsmonitor and any global config an agent could write are off (see ``gitsafe``).
    """
    try:
        return subprocess.run(
            git_cmd(*args),
            cwd=str(cwd),
            input=input_text,
            capture_output=True,
            text=True,
            check=False,
            env=git_env(extra_env),
        )
    except (FileNotFoundError, NotADirectoryError) as exc:
        return subprocess.CompletedProcess(["git", *args], 127, "", str(exc))


def git_error(proc: subprocess.CompletedProcess[str]) -> str:
    text = (proc.stderr or "").strip() or (proc.stdout or "").strip()
    if not text:
        text = f"git exited with status {proc.returncode}"
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return " / ".join(lines[-3:])


def rev_parse(cwd: Path, ref: str) -> str:
    """Return the full commit SHA for ``ref`` or "" if it does not resolve to a commit."""
    if not ref:
        return ""
    proc = run_git(cwd, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def current_branch(cwd: Path) -> str:
    proc = run_git(cwd, "symbolic-ref", "--quiet", "--short", "HEAD")
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def is_ancestor(cwd: Path, ancestor: str, descendant: str) -> bool:
    if not ancestor or not descendant:
        return False
    proc = run_git(cwd, "merge-base", "--is-ancestor", ancestor, descendant)
    return proc.returncode == 0


def valid_branch_name(cwd: Path, branch: str) -> bool:
    proc = run_git(cwd, "check-ref-format", "--branch", branch)
    return proc.returncode == 0


def resolve_base_branch(repo: Path, configured: str) -> str:
    """Configured base branch, else the branch checked out in the main checkout, else ``main``."""
    configured = (configured or "").strip()
    if configured:
        return configured
    return current_branch(repo) or "main"


def base_start_point(repo: Path, base_branch: str) -> tuple[str, str]:
    """Return ``(label, sha)`` for ``origin/<base>`` if present locally, else ``<base>``."""
    remote_sha = rev_parse(repo, f"refs/remotes/origin/{base_branch}")
    if remote_sha:
        return f"origin/{base_branch}", remote_sha
    local_sha = rev_parse(repo, f"refs/heads/{base_branch}")
    if local_sha:
        return base_branch, local_sha
    return "", ""


def _is_harness_path(path: str) -> bool:
    cleaned = path.strip().strip('"')
    return cleaned == HARNESS_DIR_NAME or cleaned.startswith(HARNESS_DIR_NAME + "/")


def dirty_paths(worktree: Path) -> list[str] | None:
    """Changed/untracked paths (ignoring ``.harness_tree/``); ``None`` if git status failed."""
    proc = run_git(worktree, "status", "--porcelain", "--untracked-files=normal")
    if proc.returncode != 0:
        return None
    paths: list[str] = []
    for line in proc.stdout.splitlines():
        if len(line) < 4:
            continue
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if _is_harness_path(path):
            continue
        paths.append(path.strip().strip('"'))
    return paths


def create_worktree(repo: Path, path: Path, branch: str, start_sha: str) -> tuple[bool, str]:
    """Create ``path`` on ``branch`` (new branch at ``start_sha`` or the existing branch).

    Never runs ``git worktree prune``: other processes (the host lander) register
    worktrees whose paths this container cannot see. A worktree registered at
    exactly ``path`` but missing on disk is re-created with ``--force``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    branch_exists = bool(rev_parse(repo, f"refs/heads/{branch}"))
    if branch_exists:
        args = ["worktree", "add", str(path), branch]
    else:
        args = ["worktree", "add", "-b", branch, str(path), start_sha]
    proc = run_git(repo, *args)
    if proc.returncode != 0 and not path.exists() and "already registered" in (proc.stderr or ""):
        retry = run_git(repo, args[0], args[1], "--force", *args[2:])
        if retry.returncode == 0:
            proc = retry
    if proc.returncode != 0 or not path.is_dir():
        return False, git_error(proc)
    return True, ""


def remove_worktree(repo: Path, path: Path, branch: str) -> tuple[bool, str]:
    """Remove a clean worktree (no ``--force``: git itself refuses dirty trees) and its branch."""
    proc = run_git(repo, "worktree", "remove", str(path))
    if proc.returncode != 0:
        return False, git_error(proc)
    if branch:
        run_git(repo, "branch", "-D", branch)
    return True, ""


def reset_worktree(worktree: Path, target_sha: str) -> tuple[bool, str]:
    proc = run_git(worktree, "reset", "--hard", "--quiet", target_sha)
    if proc.returncode != 0:
        return False, git_error(proc)
    return True, ""


def snapshot_worktree(worktree: Path, *, author_name: str, author_email: str) -> tuple[str, str]:
    """Commit object holding the worktree's current files, uncommitted and untracked changes included.

    Used as the start point for temporary parallel-branch worktrees so they see edits an
    earlier stage left uncommitted. Uses a throwaway index, so the worktree's own index,
    HEAD and files are never touched; ignored files and ``.harness_tree/`` are left out.
    Returns ``(HEAD, "")`` when the tree is clean, ``(sha, "")`` for a snapshot commit,
    and ``("", error)`` on failure.
    """
    head = rev_parse(worktree, "HEAD")
    if not head:
        return "", "no HEAD commit"
    dirty = dirty_paths(worktree)
    if dirty is None:
        return "", "git status failed"
    if not dirty:
        return head, ""

    index_proc = run_git(worktree, "rev-parse", "--git-path", "index")
    real_index: Path | None = None
    if index_proc.returncode == 0 and index_proc.stdout.strip():
        candidate = Path(index_proc.stdout.strip())
        real_index = candidate if candidate.is_absolute() else worktree / candidate

    with tempfile.TemporaryDirectory(prefix="harness-snap-") as tmp:
        tmp_index = Path(tmp) / "index"
        env = {"GIT_INDEX_FILE": str(tmp_index)}
        seeded = False
        if real_index is not None and real_index.is_file():
            try:
                # A copy keeps the stat cache, so `git add -A` only rehashes changed files.
                tmp_index.write_bytes(real_index.read_bytes())
                seeded = True
            except OSError:
                seeded = False
        if not seeded:
            read = run_git(worktree, "read-tree", "HEAD", extra_env=env)
            if read.returncode != 0:
                return "", f"git read-tree failed: {git_error(read)}"
        add = run_git(worktree, "add", "-A", extra_env=env)
        if add.returncode != 0:
            return "", f"git add failed: {git_error(add)}"
        run_git(
            worktree,
            "rm", "-r", "--cached", "--quiet", "--ignore-unmatch", "--", HARNESS_DIR_NAME,
            extra_env=env,
        )
        tree = run_git(worktree, "write-tree", extra_env=env)
        if tree.returncode != 0 or not tree.stdout.strip():
            return "", f"git write-tree failed: {git_error(tree)}"

    identity = {
        "GIT_AUTHOR_NAME": author_name,
        "GIT_AUTHOR_EMAIL": author_email,
        "GIT_COMMITTER_NAME": author_name,
        "GIT_COMMITTER_EMAIL": author_email,
    }
    commit = run_git(
        worktree,
        "-c",
        "commit.gpgsign=false",
        "commit-tree",
        tree.stdout.strip(),
        "-p",
        head,
        "-m",
        "harness: snapshot of uncommitted changes for parallel branches",
        extra_env=identity,
    )
    if commit.returncode != 0 or not commit.stdout.strip():
        return "", f"git commit-tree failed: {git_error(commit)}"
    return commit.stdout.strip(), ""


def restore_worktree_state(worktree: Path, snapshot_sha: str) -> tuple[bool, str]:
    """Make the worktree's files exactly the snapshot's (see :func:`snapshot_worktree`).

    ``HEAD`` stays where it is and the index is reset to it, so changes the snapshot holds
    show up as uncommitted edits again. Files created after the snapshot are deleted, files
    deleted after it come back. Ignored files and ``.harness_tree/`` are never touched.
    Only call this in a worktree no other writer uses (a chat's own worktree).
    """
    if not snapshot_sha:
        return False, "no snapshot"
    # Stage everything first so `read-tree -u` knows (and removes) files created since.
    add = run_git(worktree, "add", "-A")
    if add.returncode != 0:
        return False, f"git add failed: {git_error(add)}"
    run_git(worktree, "rm", "-r", "--cached", "--quiet", "--ignore-unmatch", "--", HARNESS_DIR_NAME)
    read = run_git(worktree, "read-tree", "-u", "--reset", snapshot_sha)
    if read.returncode != 0:
        return False, f"git read-tree failed: {git_error(read)}"
    reset = run_git(worktree, "reset", "-q")
    if reset.returncode != 0:
        return False, f"git reset failed: {git_error(reset)}"
    return True, ""


def snapshot_diff(worktree: Path, old_sha: str, new_sha: str) -> bytes:
    """Binary patch from one snapshot (or commit) to another ("" bytes when equal or on error)."""
    if not old_sha or not new_sha or old_sha == new_sha:
        return b""
    try:
        proc = subprocess.run(
            git_cmd("diff", "--binary", "--no-renames", old_sha, new_sha),
            cwd=str(worktree),
            capture_output=True,
            check=False,
            env=git_env(),
        )
    except (FileNotFoundError, NotADirectoryError):
        return b""
    return proc.stdout if proc.returncode == 0 else b""


def snapshot_tree(worktree: Path, snapshot_sha: str) -> str:
    """Tree id of a snapshot commit ("" if it does not resolve)."""
    if not snapshot_sha:
        return ""
    proc = run_git(worktree, "rev-parse", "--verify", "--quiet", f"{snapshot_sha}^{{tree}}")
    return proc.stdout.strip() if proc.returncode == 0 else ""


def local_commits(cwd: Path, since: str, head: str = "HEAD") -> list[str]:
    """Commits in ``since..head`` that no remote-tracking ref contains (made here, not pulled)."""
    if not since:
        return []
    proc = run_git(cwd, "rev-list", f"{since}..{head}", "--not", "--remotes")
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def fold_agent_commits(cwd: Path, pre_head: str) -> tuple[list[str], str]:
    """Undo commits an agent made since ``pre_head`` while keeping their changes (``reset --soft``).

    Agents must never commit: the harness reviews, commits and lands. Returns
    ``(folded_commit_ids, problem)``. Nothing is touched (and ``problem`` explains why) when
    HEAD left ``pre_head``'s history or any new commit is already on a remote (pulled, not made
    by the agent, or already pushed).
    """
    head = rev_parse(cwd, "HEAD")
    if not pre_head or not head or head == pre_head:
        return [], ""
    if not is_ancestor(cwd, pre_head, head):
        return [], f"HEAD moved off {pre_head[:7]} to {head[:7]} (history rewritten during the stage)"
    total = run_git(cwd, "rev-list", "--count", f"{pre_head}..{head}")
    local = local_commits(cwd, pre_head, head)
    try:
        count = int(total.stdout.strip() or "0")
    except ValueError:
        count = -1
    if not local:
        return [], ""  # only pulled/remote commits: not the agent's
    if count != len(local):
        return [], (
            f"{len(local)} local commit(s) since {pre_head[:7]} are mixed with commits already on a remote; "
            "left as they are"
        )
    soft = run_git(cwd, "reset", "--soft", pre_head)
    if soft.returncode != 0:
        return [], f"could not undo agent commits: {git_error(soft)}"
    return local, ""


def reattach_branch(cwd: Path, branch: str) -> tuple[str, bool, str]:
    """Put ``HEAD`` back on ``refs/heads/<branch>`` after an agent switched branch or detached it.

    The files are kept exactly as they are and the index is reset to the branch tip, so whatever
    the agent did on the other branch (edits and commits) shows up as uncommitted changes on
    ``branch``; the harness reviews and commits them like any other edit. The other branch's
    ref is left alone. Returns ``(left, foreign, problem)``: ``left`` names the branch (or
    detached commit) HEAD was on ("" when it already was on ``branch``); ``foreign`` is True
    when that HEAD was not built on ``branch``'s tip (a checkout of unrelated history, so the
    files may now differ in ways the agent never meant); ``problem`` is set when nothing could
    be done.
    """
    if not branch:
        return "", False, "no branch"
    current = current_branch(cwd)
    if current == branch:
        return "", False, ""
    head = rev_parse(cwd, "HEAD")
    tip = rev_parse(cwd, f"refs/heads/{branch}")
    if not tip:
        return current or head[:12], False, f"branch {branch} does not exist"
    proc = run_git(cwd, "symbolic-ref", "-m", "harness: back to the chat branch", "HEAD", f"refs/heads/{branch}")
    if proc.returncode != 0:
        return current or head[:12], False, f"could not switch back to {branch}: {git_error(proc)}"
    reset = run_git(cwd, "reset", "-q")
    if reset.returncode != 0:
        return current or head[:12], False, f"git reset failed: {git_error(reset)}"
    foreign = bool(head) and head != tip and not is_ancestor(cwd, tip, head)
    return current or (f"detached {head[:7]}" if head else "an unborn branch"), foreign, ""


def paths_changed_in(cwd: Path, commits: list[str]) -> list[str]:
    """Every path the given commits touch (renames split into delete + add)."""
    paths: set[str] = set()
    for sha in commits:
        proc = run_git(cwd, "show", "--name-only", "--no-renames", "--format=", "-z", sha)
        if proc.returncode == 0:
            paths.update(name for name in proc.stdout.split("\0") if name.strip())
    return sorted(path.strip() for path in paths if not _is_harness_path(path))


_FINGERPRINT_MAX_ENTRIES = 20000


def _stat_token(path: Path) -> str:
    try:
        st = path.lstat()
    except OSError:
        return "missing"
    return f"{st.st_size}:{st.st_mtime_ns}:{st.st_mode}"


def state_fingerprint(cwd: Path) -> dict[str, str] | None:
    """``{path: stat}`` of every changed/untracked path plus ``{"HEAD": sha}``; ``None`` if unknown.

    Two fingerprints differ when a file or HEAD changed in between (``.harness_tree/`` and
    ignored files excluded). Cheap: only dirty paths are looked at (size, mtime, mode), and a
    tree with more than 20000 dirty paths is not fingerprinted at all.
    """
    head = rev_parse(cwd, "HEAD")
    try:
        proc = subprocess.run(
            git_cmd("status", "--porcelain=v1", "-z", "-uall"),
            cwd=str(cwd),
            capture_output=True,
            check=False,
            env=git_env(),
        )
    except (FileNotFoundError, NotADirectoryError):
        return None
    if proc.returncode != 0:
        return None
    out: dict[str, str] = {"HEAD": head}
    tokens = proc.stdout.decode("utf-8", errors="replace").split("\0")
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        if ("R" in status or "C" in status) and idx < len(tokens):
            idx += 1  # the rename's source path
        if _is_harness_path(path):
            continue
        if len(out) > _FINGERPRINT_MAX_ENTRIES:
            return None
        out["file:" + path] = status + ":" + _stat_token(cwd / path)
    return out


def fingerprint_changes(before: dict[str, str] | None, after: dict[str, str] | None) -> list[str]:
    """Paths (and ``HEAD``) that differ between two :func:`state_fingerprint` results."""
    if before is None or after is None:
        return []
    changed: list[str] = []
    for key in sorted(set(before) | set(after)):
        if before.get(key) != after.get(key):
            changed.append(key[len("file:"):] if key.startswith("file:") else key)
    return changed


def save_harness_patch(cwd: Path, subdir: str, name: str, patch: bytes) -> Path | None:
    """Keep a patch under ``.harness_tree/<subdir>/`` (never committed); ``None`` on failure."""
    if not patch.strip():
        return None
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-") or "patch"
    out_dir = cwd / HARNESS_DIR_NAME / subdir
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{safe_name}-{stamp}-{os.urandom(2).hex()}.patch"
        path.write_bytes(patch)
    except OSError:
        return None
    return path


def stage_changes(worktree: Path, squash_onto: str = "") -> str:
    """Stage every change except ``.harness_tree/``; return an error message or "".

    ``squash_onto`` first folds commits an agent made itself during the turn back into
    the index (``git reset --soft``), so they are staged, checked and committed as part
    of the single harness commit. Afterwards ``HEAD`` is ``squash_onto`` (if given).
    """
    # `.harness_tree/` is listed in info/exclude; a `:(exclude)` pathspec would make git add
    # abort on the ignored path, so stage everything and drop harness files explicitly.
    # Staging first also clears unmerged entries, which `git reset --soft` refuses to keep.
    add = run_git(worktree, "add", "-A")
    if add.returncode != 0:
        return f"git add failed: {git_error(add)}"
    if squash_onto:
        soft = run_git(worktree, "reset", "--soft", squash_onto)
        if soft.returncode != 0:
            return f"could not fold agent commits: {git_error(soft)}"
    staged_names = run_git(worktree, "diff", "--cached", "--name-only")
    if any(_is_harness_path(name) for name in staged_names.stdout.splitlines()):
        run_git(worktree, "rm", "-r", "--cached", "--quiet", "--ignore-unmatch", "--", HARNESS_DIR_NAME)
    return ""


def commit_staged(
    worktree: Path,
    subject: str,
    body: str,
    *,
    author_name: str,
    author_email: str,
) -> tuple[str, str]:
    """Commit the index. ``(sha, "")`` on success, ``("", "")`` if nothing is staged."""
    staged = run_git(worktree, "diff", "--cached", "--quiet")
    if staged.returncode == 0:
        return "", ""

    identity = {
        "GIT_AUTHOR_NAME": author_name,
        "GIT_AUTHOR_EMAIL": author_email,
        "GIT_COMMITTER_NAME": author_name,
        "GIT_COMMITTER_EMAIL": author_email,
    }
    message = subject.strip() + ("\n\n" + body.strip() if body.strip() else "") + "\n"
    commit = run_git(
        worktree,
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--quiet",
        "--file=-",
        input_text=message,
        extra_env=identity,
    )
    if commit.returncode != 0:
        return "", f"git commit failed: {git_error(commit)}"
    return rev_parse(worktree, "HEAD"), ""


def commit_worktree(
    worktree: Path,
    subject: str,
    body: str,
    *,
    author_name: str,
    author_email: str,
    squash_onto: str = "",
) -> tuple[str, str]:
    """Stage everything except ``.harness_tree/`` and commit it on the current branch.

    Returns ``(sha, "")`` on success, ``("", "")`` when there was nothing to commit,
    and ``("", error)`` on failure.
    """
    err = stage_changes(worktree, squash_onto)
    if err:
        return "", err
    return commit_staged(worktree, subject, body, author_name=author_name, author_email=author_email)


def unmerged_paths(cwd: Path) -> list[str]:
    """Paths with unmerged (conflicted) index entries."""
    proc = run_git(cwd, "ls-files", "-u", "-z")
    if proc.returncode != 0:
        return []
    paths: set[str] = set()
    for entry in proc.stdout.split("\0"):
        if "\t" in entry:
            paths.add(entry.split("\t", 1)[1])
    return sorted(paths)


def staged_paths_since(cwd: Path, base: str) -> list[str]:
    """Paths whose staged content differs from commit ``base`` (renames split into delete + add)."""
    if not base:
        return []
    proc = run_git(cwd, "diff", "--cached", "--name-only", "-z", "--no-renames", base)
    if proc.returncode != 0:
        return []
    return [name for name in proc.stdout.split("\0") if name and not _is_harness_path(name)]


_C_ESCAPES = {"a": "\a", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v", "\\": "\\", '"': '"'}


def _unquote_git_path(raw: str) -> str:
    """Undo git's C-style quoting of a path in diff headers (``"b/a\\tb"``)."""
    if not (len(raw) >= 2 and raw.startswith('"') and raw.endswith('"')):
        return raw
    body = raw[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            if re.fullmatch(r"[0-7]{3}", body[i + 1 : i + 4]):
                out.append(int(body[i + 1 : i + 4], 8))
                i += 4
                continue
            out.extend(_C_ESCAPES.get(nxt, nxt).encode("utf-8"))
            i += 2
            continue
        out.extend(ch.encode("utf-8"))
        i += 1
    return out.decode("utf-8", errors="replace")


# A conflict marker is a run of seven or more ``<`` / ``>`` at the start of a line, alone or
# before a label: ``conflict-marker-size`` (a .gitattributes or $GIT_DIR/info/attributes line an
# agent can write) makes git write longer runs.
_MARKER_OPEN_RE = re.compile(r"^\+<{7,}(?:[ \t].*)?\r?$")
_MARKER_CLOSE_RE = re.compile(r"^\+>{7,}(?:[ \t].*)?\r?$")


def conflict_marker_paths(cwd: Path, since: str = "") -> list[str]:
    """Staged files whose added lines contain a ``<<<<<<<`` and a ``>>>>>>>`` conflict marker.

    Only added lines count (unchanged fixtures that quote markers are ignored), and a file
    needs both an opening and a closing marker, so a lone ``=======`` underline never trips it.
    With ``since`` (the chat's fork) lines added by its earlier, unlanded commits count too:
    markers a forced-FAIL commit kept must not land with a later turn.
    """
    args = [
        "-c",
        "core.quotePath=false",
        "diff",
        "--cached",
        "-U0",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--src-prefix=a/",
        "--dst-prefix=b/",
    ]
    if since:
        args.append(since)
    proc = run_git(cwd, *args)
    if proc.returncode != 0:
        return []
    found: dict[str, list[bool]] = {}
    current = ""
    for line in proc.stdout.splitlines():
        if line.startswith("+++ "):
            target = _unquote_git_path(line[4:].rstrip("\t"))
            current = target[2:] if target.startswith("b/") else ""
            continue
        if not current or not line.startswith("+"):
            continue
        if _MARKER_OPEN_RE.match(line):
            found.setdefault(current, [False, False])[0] = True
        elif _MARKER_CLOSE_RE.match(line):
            found.setdefault(current, [False, False])[1] = True
    return sorted(path for path, (opened, closed) in found.items() if opened and closed and not _is_harness_path(path))


def file_digest(path: Path) -> str:
    """sha1 of a file's bytes ("" if it does not exist or cannot be read)."""
    try:
        return hashlib.sha1(path.read_bytes()).hexdigest()
    except OSError:
        return ""


PREFORK_REF_PREFIX = "refs/hermes-prefork/"
_PREFORK_KEEP = 5
_LINE_OPEN_RE = re.compile(r"^<{7,}(?:[ \t].*)?\r?$", re.MULTILINE)
_LINE_CLOSE_RE = re.compile(r"^>{7,}(?:[ \t].*)?\r?$", re.MULTILINE)


FULL_SHA_RE = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
# What a conflicted path that got no marker lines looks like in the rebuilt tree (see
# ``classify_conflicts``): the base deleted it and the chat's version is in the tree, the chat
# deleted it and the base's version is in the tree, or both sides have it and the base's version
# is in the tree (binary files, symlinks).
REFORK_OTHER_KINDS = ("base_deleted", "chat_deleted", "binary")


def is_full_sha(value: Any) -> bool:
    return isinstance(value, str) and FULL_SHA_RE.fullmatch(value) is not None


@contextlib.contextmanager
def _object_store_git(worktree: Path) -> Iterator[Callable[..., subprocess.CompletedProcess] | None]:
    """A git that sees only ``worktree``'s object store: none of its repository's config or attributes.

    The shared repository's config, ``$GIT_DIR/info/attributes`` and the worktree's
    ``.gitattributes`` are agent-writable: a merge driver there runs a command with the harness's
    rights during a merge and decides the merged text without markers; ``conflict-marker-size``
    changes the markers. The lander merges in a bare host-side mirror that reads none of them, so
    git here runs with a throwaway empty bare ``GIT_DIR`` whose ``GIT_OBJECT_DIRECTORY`` is the
    shared one (objects it writes, such as the merged tree, land in the shared repository).
    It has no refs, so no ``refs/replace/*`` an agent wrote swaps an object's content, and it
    reads no commit-graph file. Yields a runner ``git(*args, raw=False)``, or None when it
    cannot be set up.
    """
    common = git_common_dir(worktree)
    fmt_proc = run_git(worktree, "rev-parse", "--show-object-format")
    fmt = fmt_proc.stdout.strip() if fmt_proc.returncode == 0 else ""
    objects = common / "objects" if common is not None else None
    if objects is None or not objects.is_dir() or fmt not in ("sha1", "sha256"):
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="harness-merge-") as tmp:
        gitdir = Path(tmp) / "git"
        init = run_git(Path(tmp), "init", "--quiet", "--bare", "--template=", f"--object-format={fmt}", str(gitdir))
        if init.returncode != 0:
            yield None
            return
        env = git_env()
        for key in (
            "GIT_WORK_TREE",
            "GIT_INDEX_FILE",
            "GIT_COMMON_DIR",
            "GIT_NAMESPACE",
            "GIT_ALTERNATE_OBJECT_DIRECTORIES",
            "GIT_ATTR_SOURCE",
            "GIT_CONFIG_PARAMETERS",
            "GIT_CONFIG_COUNT",
        ):
            env.pop(key, None)
        env["GIT_DIR"] = str(gitdir)
        env["GIT_OBJECT_DIRECTORY"] = str(objects)

        def git(*args: str, raw: bool = False) -> subprocess.CompletedProcess:
            # The object store's commit-graph files are agent-writable too, and git takes parents
            # and root trees from them: read the commit objects themselves.
            cmd = git_cmd("-c", f"core.attributesFile={os.devnull}", "-c", "core.commitGraph=false", *args)
            try:
                return subprocess.run(cmd, cwd=str(gitdir), capture_output=True, text=not raw, check=False, env=env)
            except (FileNotFoundError, NotADirectoryError) as exc:
                return subprocess.CompletedProcess(cmd, 127, b"" if raw else "", str(exc).encode() if raw else str(exc))

        yield git


def refork_facts(worktree: Path, base: str, merge_base: str, head: str) -> dict[str, Any] | None:
    """What deciding a rebuild needs about the lander's ``base`` and ``from`` (``merge_base``) and
    the chat's ``head``, read with ``_object_store_git`` (no replace refs, no commit-graph).

    Keys: ``base_commit`` / ``from_commit`` / ``head_commit`` (each a commit in the object store;
    the rest is only filled when all three are), ``from_in_head``, ``head_in_base``,
    ``base_in_from`` (``base`` is ``from`` or older), ``held_by`` (a merge base of ``base`` and
    ``head`` that is neither ``from`` nor older than it: the branch holds base commits newer than
    ``from``; "?" when there is none) and ``base_tree``. A git error counts against the rebuild.
    None when that git cannot be set up.
    """
    with _object_store_git(worktree) as git:
        if git is None:
            return None

        def is_commit(sha: str) -> bool:
            if not is_full_sha(sha):
                return False
            proc = git("cat-file", "-t", sha)
            return proc.returncode == 0 and proc.stdout.strip() == "commit"

        def ancestor(older: str, newer: str) -> int:  # 0 yes, 1 no, anything else: error
            return git("merge-base", "--is-ancestor", older, newer).returncode

        facts: dict[str, Any] = {
            "base_commit": is_commit(base),
            "from_commit": is_commit(merge_base),
            "head_commit": is_commit(head),
        }
        if not (facts["base_commit"] and facts["from_commit"] and facts["head_commit"]):
            return facts
        facts["from_in_head"] = ancestor(merge_base, head) == 0
        facts["head_in_base"] = ancestor(head, base) != 1
        facts["base_in_from"] = base == merge_base or ancestor(base, merge_base) != 1
        listed = git("merge-base", "--all", base, head)
        bases = [line.strip() for line in listed.stdout.splitlines() if line.strip()] if listed.returncode == 0 else []
        facts["held_by"] = (
            next((mb for mb in bases if mb != merge_base and ancestor(mb, merge_base) != 0), "") if bases else "?"
        )
        tree = git("rev-parse", "--verify", "--quiet", f"{base}^{{tree}}")
        facts["base_tree"] = tree.stdout.strip() if tree.returncode == 0 else ""
        return facts


def refork_tree(worktree: Path, base: str, head: str, merge_base: str) -> tuple[str, list[str], str]:
    """``git merge-tree --write-tree --merge-base=<merge_base> <base> <head>``: (tree, conflicted paths, error).

    The squash the lander computes for a land request: ``merge_base..head`` (the lander's
    ``from``: the chat's fork, or its last landed head) applied onto ``base`` (the base commit
    the lander compared against). Never git's own merge base: base commits the branch holds
    would be dropped or replayed. Nothing in the worktree, index or refs changes; the merge runs
    in a git that reads none of the shared repository's config or attributes (see
    ``_object_store_git``). Conflicted text files carry diff3 markers in the tree; what other
    conflicts leave there is sorted out by ``classify_conflicts``.
    """
    if not (is_full_sha(base) and is_full_sha(head) and is_full_sha(merge_base)):
        return "", [], "merge-tree needs full commit SHAs"
    with _object_store_git(worktree) as git:
        if git is None:
            return "", [], "could not set up a separate git for the merge"
        proc = git(
            "-c",
            "merge.conflictStyle=diff3",
            "merge-tree",
            "--write-tree",
            "--name-only",
            "--no-messages",
            "-z",
            f"--merge-base={merge_base}",
            base,
            head,
        )
    if proc.returncode not in (0, 1):
        return "", [], git_error(proc) or f"git merge-tree exited {proc.returncode}"
    parts = proc.stdout.split("\0")
    tree = parts[0].strip() if parts else ""
    if not is_full_sha(tree):
        return "", [], "git merge-tree printed no tree"
    conflicts: list[str] = []
    if proc.returncode == 1:
        for path in parts[1:]:
            if path and path not in conflicts and not _is_harness_path(path):
                conflicts.append(path)
        if not conflicts:
            return "", [], "git merge-tree reported a conflict without paths"
    return tree, conflicts, ""


def _tree_entries(git: Callable[..., subprocess.CompletedProcess], tree: str, paths: list[str]) -> dict[str, tuple[str, str, str]] | None:
    """``{path: (mode, type, object)}`` for the ``paths`` present in ``tree`` (None if ls-tree failed)."""
    out: dict[str, tuple[str, str, str]] = {}
    wanted = set(paths)
    for start in range(0, len(paths), 200):
        chunk = paths[start : start + 200]
        proc = git("--literal-pathspecs", "ls-tree", "-z", tree, "--", *chunk)
        if proc.returncode != 0:
            return None
        for row in proc.stdout.split("\0"):
            meta, sep, name = row.partition("\t")
            fields = meta.split()
            if sep and len(fields) == 3 and name in wanted:
                out[name] = (fields[0], fields[1], fields[2])
    return out


def has_marker_run(data: bytes) -> bool:
    """True for text with an opening (``<<<<<<<``…) and a closing (``>>>>>>>``…) marker line."""
    if b"\0" in data[:8192]:
        return False
    text = data.decode("utf-8", errors="replace")
    return bool(_LINE_OPEN_RE.search(text) and _LINE_CLOSE_RE.search(text))


# One conflict marker line as git writes it: a run of seven or more ``<`` (the first side's
# version starts), ``|`` (diff3: the lines both sides started from), ``=`` (the second side's
# version starts) or ``>`` (the conflict ends), alone or (all but ``=``) before a label.
# ``conflict-marker-size`` makes the runs longer.
_MARKER_LINE_RE = re.compile(rb"(?:<{7,}|\|{7,}|>{7,})(?:[ \t].*)?|={7,}")


def marker_lines(data: bytes) -> collections.Counter[bytes]:
    """How often each conflict-marker-like line (``_MARKER_LINE_RE``, a trailing CR dropped)
    occurs in a text; nothing for binary data."""
    found: collections.Counter[bytes] = collections.Counter()
    if b"\0" in data[:8192]:
        return found
    for line in data.split(b"\n"):
        if line.endswith(b"\r"):
            line = line[:-1]
        if line[:1] in (b"<", b"|", b"=", b">") and _MARKER_LINE_RE.fullmatch(line):
            found[line] += 1
    return found


_SEPARATOR_RE = re.compile(rb"={7,}")
_FILE_EDGE = None  # what sits before the first line / after the last one, for `_git_hunks`


def _text_lines(data: bytes) -> list[bytes]:
    """``data`` split into lines, a trailing CR dropped from each; a final newline ends the last
    line (it adds no empty line, so a real blank line is never taken for the end of the file)."""
    lines = data.split(b"\n")
    if len(lines) > 1 and lines[-1] == b"":
        lines.pop()
    return [line[:-1] if line.endswith(b"\r") else line for line in lines]


def _allowance(
    on_base: collections.Counter[Any], on_from: collections.Counter[Any] | None, on_head: collections.Counter[Any] | None
) -> collections.Counter[Any]:
    """How often each thing counted in a file's versions may stay in its resolved file: as often
    as the base's version or the chat's version has it, or as both sides' changes together give
    it (``base + head - from``: each side added its own copy). The chat's version unknown
    (None): the base's count only; ``from`` unknown: the two sides' own counts only."""
    if on_head is None:
        return on_base
    allowed: collections.Counter[Any] = collections.Counter()
    for key in set(on_base) | set(on_head):
        both = on_base[key] + on_head[key] - on_from[key] if on_from is not None else 0
        allowed[key] = max(on_base[key], on_head[key], both)
    return allowed


def _marker_allowance(
    base: bytes | None, merge_base: bytes | None, head: bytes | None
) -> collections.Counter[bytes]:
    """``_allowance`` of each marker-like line; a version that is None is unknown (the base's
    allows nothing)."""
    return _allowance(
        marker_lines(base or b""),
        marker_lines(merge_base) if merge_base is not None else None,
        marker_lines(head) if head is not None else None,
    )


def _separator_pairs(data: bytes | None, separator: bytes) -> collections.Counter[tuple[bytes | None, bytes | None]]:
    """For each ``separator`` line of a text: the lines right before and after it
    (``_FILE_EDGE`` at the file's edges), counted; nothing for binary data."""
    found: collections.Counter[tuple[bytes | None, bytes | None]] = collections.Counter()
    if not data or b"\0" in data[:8192]:
        return found
    lines = _text_lines(data)
    last = len(lines) - 1
    for k, line in enumerate(lines):
        if line == separator:
            found[(lines[k - 1] if k > 0 else _FILE_EDGE, lines[k + 1] if k < last else _FILE_EDGE)] += 1
    return found


def _rebuild_label(line: bytes, labels: tuple[bytes, ...]) -> bool:
    """Whether a ``<``/``|``/``>`` marker line is labelled with one of the rebuild's commits:
    its full SHA or a prefix of 7 or more characters (an agent rewriting the file may shorten
    it), alone or before ``:<path>`` (renames). With no ``labels`` every line is."""
    if not labels:
        return True
    parts = line.split(None, 1)
    name = parts[1].strip().split(b":", 1)[0] if len(parts) > 1 else b""
    return len(name) >= 7 and re.fullmatch(rb"[0-9a-f]+", name) is not None and any(
        sha.startswith(name) for sha in labels
    )


def _git_hunks(
    merged: bytes | None, shas: tuple[str, ...] = ()
) -> list[tuple[bytes, frozenset[bytes | None], frozenset[bytes | None]]]:
    """The conflicts git wrote into a rebuild's merged file: for each, its ``=======`` separator
    line, the lines that can sit right before that separator once the conflict is half resolved
    (the last line of the base's side, of the started-from section, or the line before the
    conflict) and the lines that can sit right after it (the first line of the chat's side, or
    the line after the conflict); ``None`` stands for the start or end of the file.

    A conflict starts at a ``<<<<<<< <sha>`` line and ends at the next ``>>>>>>> <sha>`` line of
    the same length, with the ``||||||| <sha>`` line in between (diff3): the SHAs are the
    commits the merge ran with (``shas``; with none given, any label counts). A ``=======``
    line of that length after the started-from section is its separator; when the sides'
    own text has such lines too, each one is taken as a possible separator.
    """
    if not merged or b"\0" in merged[:8192]:
        return []
    labels = tuple(sha.encode() for sha in shas if sha)
    lines = _text_lines(merged)

    def marker(line: bytes, char: bytes) -> int:
        """The run length when ``line`` is git's ``char`` marker line for this merge, else 0."""
        match = re.fullmatch(re.escape(char) + rb"{7,}(?:[ \t](.*))?", line)
        if not match:
            return 0
        label = match.group(1) or b""
        if labels and not any(label == sha or label.startswith(sha + b":") for sha in labels):
            return 0
        return len(line) - len(line.lstrip(char))

    hunks: list[tuple[bytes, frozenset[bytes | None], frozenset[bytes | None]]] = []
    total = len(lines)
    i = 0
    while i < total:
        size = marker(lines[i], b"<")
        if not size:
            i += 1
            continue
        close = next((k for k in range(i + 1, total) if marker(lines[k], b">") == size), -1)
        if close < 0:
            i += 1
            continue
        anc = next((k for k in range(i + 1, close) if marker(lines[k], b"|") == size), -1)
        separator = b"=" * size
        start = anc if anc >= 0 else i
        before_hunk = lines[i - 1] if i > 0 else _FILE_EDGE
        after_hunk = lines[close + 1] if close + 1 < total else _FILE_EDGE
        for sep in (k for k in range(start + 1, close) if lines[k] == separator):
            side1 = lines[i + 1 : anc if anc >= 0 else sep]
            started = lines[anc + 1 : sep] if anc >= 0 else []
            side2 = lines[sep + 1 : close]
            before = {before_hunk} | ({side1[-1]} if side1 else set()) | ({started[-1]} if started else set())
            after = {after_hunk} | ({side2[0]} if side2 else set())
            hunks.append((separator, frozenset(before), frozenset(after)))
        i = close + 1
    return hunks


def leftover_markers(
    current: bytes,
    base: bytes | None,
    merge_base: bytes | None = None,
    head: bytes | None = None,
    *,
    merged: bytes | None = None,
    shas: tuple[str, ...] = (),
) -> list[bytes]:
    """The conflict marker lines git wrote that a conflicted file's ``current`` text still has.

    A ``<<<<<<<`` / ``|||||||`` / ``>>>>>>>`` line (or a longer run) counts when it is labelled
    with one of the rebuild's commits (``shas``, ``_rebuild_label``; with none given, any label)
    and ``current`` has it more often than the file's own versions account for
    (``_allowance``: the base's version, the chat's ``head`` version, or both sides' additions
    over ``merge_base`` together). So one of git's lines alone keeps a conflict open (a
    half-resolved conflict, a leftover started-from section), while a documented conflict
    example (labelled ``HEAD``, a branch name...) never does.

    A bare ``=======`` line is also a heading underline, so it counts only as git's separator:
    between the same neighbouring lines where one of the conflicts in the ``merged`` file put it
    (``_git_hunks``), with ``current`` holding that line between those neighbours more often
    than the file's versions do (a side's own underline kept as it was never counts). When the
    merged file cannot be read (None, e.g. pruned), every ``=======`` line beyond the versions'
    own counts.
    """
    have = marker_lines(current)
    if not have:
        return []
    labels = tuple(sha.encode() for sha in shas if sha)
    allowed = _marker_allowance(base, merge_base, head)
    separators = {line for line in have if _SEPARATOR_RE.fullmatch(line)}
    left = {
        line
        for line, count in have.items()
        if line not in separators and _rebuild_label(line, labels) and count > allowed[line]
    }
    if not separators:
        return sorted(left)
    if merged is None:
        left |= {line for line in separators if have[line] > allowed[line]}
        return sorted(left)
    pairs: dict[bytes, tuple[collections.Counter[Any], collections.Counter[Any]]] = {}
    for separator, before, after in _git_hunks(merged, shas):
        if separator in left or separator not in separators:
            continue
        if separator not in pairs:
            pairs[separator] = (
                _separator_pairs(current, separator),
                _allowance(
                    _separator_pairs(base, separator),
                    _separator_pairs(merge_base, separator) if merge_base is not None else None,
                    _separator_pairs(head, separator) if head is not None else None,
                ),
            )
        have_pairs, allowed_pairs = pairs[separator]
        if any(
            prev in before and nxt in after and count > allowed_pairs[(prev, nxt)]
            for (prev, nxt), count in have_pairs.items()
        ):
            left.add(separator)
    return sorted(left)


def refork_open_conflicts(
    worktree: Path, paths: list[str], *, tree: str, base: str, merge_base: str, head: str
) -> list[tuple[str, str]]:
    """The rebuild's conflicted text ``paths`` that are not resolved yet: ``[(path, why)]``.

    ``why`` is ``"markers"`` when the worktree file still has a marker line git wrote in the
    rebuild (``leftover_markers`` against ``base``, ``merge_base`` and ``head``: the lander's
    base, its ``from`` and the chat's pre-rebuild head; git labels its lines with those SHAs,
    and a bare ``=======`` counts only between the neighbours a conflict in the merged ``tree``
    blob gave it, or beyond the versions' own when that blob cannot be read), else
    ``"unchanged"`` when the file still holds exactly its blob in the merged ``tree`` (whatever
    its markers look like).
    A file that is gone (or no longer a regular file) is resolved. The versions are read with
    ``_object_store_git`` (no replace refs an agent wrote) and the file's bytes on disk are
    compared as they are (no clean filter runs). A version that cannot be read allows no marker
    line and never counts as unchanged.
    """
    if not paths:
        return []
    revs = {"tree": tree, "base": base, "from": merge_base, "head": head}
    with _object_store_git(worktree) as git:
        sides: dict[str, dict[str, tuple[str, str, str]] | None] = {
            name: (_tree_entries(git, rev, paths) if git is not None and is_full_sha(rev) else None)
            for name, rev in revs.items()
        }

        def version(name: str, path: str) -> bytes | None:
            """The file's bytes in that version (b"" when it does not have the file, None unknown)."""
            entries = sides[name]
            if entries is None or git is None:
                return None
            entry = entries.get(path)
            if entry is None or entry[1] != "blob":
                return b""
            proc = git("cat-file", "blob", entry[2], raw=True)
            return proc.stdout if proc.returncode == 0 else None

        out: list[tuple[str, str]] = []
        for path in paths:
            target = worktree / path
            try:
                if target.is_symlink() or not target.is_file():
                    continue
                data = target.read_bytes()
            except OSError:
                continue
            merged = version("tree", path)
            if leftover_markers(
                data, version("base", path), version("from", path), version("head", path),
                merged=merged, shas=(base, merge_base, head),
            ):
                out.append((path, "markers"))
                continue
            in_tree = (sides["tree"] or {}).get(path)
            if in_tree is not None and in_tree[1] == "blob" and merged == data:
                out.append((path, "unchanged"))
    return out


def classify_conflicts(
    worktree: Path, merge_base: str, base: str, head: str, tree: str, paths: list[str]
) -> tuple[list[str], list[dict[str, str]], list[str], str]:
    """Sort a rebuild's conflicted ``paths`` by what is actually in the merged ``tree``.

    Returns (text paths whose merged file has conflict marker lines git wrote, ``[{"path",
    "kind"}]`` for the others, paths none of the kinds describes, error). Kinds, from the entries
    of ``merge_base`` (the lander's ``from``), ``base`` and ``head``, decided first (a version
    that legitimately holds marker-like lines is still one side's version):

    * ``base_deleted``: the base deleted the file and the chat changed it; git left the chat's
      version in the tree (so the base's deletion is undone unless someone acts).
    * ``chat_deleted``: the chat deleted the file and the base changed it; the base's version is
      in the tree (so the chat's deletion is lost unless someone acts).
    * ``binary``: both sides have the file (binary files, symlinks); the base's version is in the
      tree and the chat's is only in its old head.

    Anything else (file/directory and rename conflicts, where git writes ``<path>~<commit>``
    copies) is returned as not describable: the caller must not rebuild on such a tree.
    """
    with _object_store_git(worktree) as git:
        if git is None:
            return [], [], [], "could not set up a separate git for the merge"
        entries: dict[str, dict[str, tuple[str, str, str]]] = {}
        for name, rev in (("from", merge_base), ("base", base), ("head", head), ("tree", tree)):
            listed = _tree_entries(git, rev, paths)
            if listed is None:
                return [], [], [], f"git ls-tree {rev[:12]} failed"
            entries[name] = listed
        text: list[str] = []
        other: list[dict[str, str]] = []
        unknown: list[str] = []

        def same(a: tuple[str, str, str] | None, b: tuple[str, str, str] | None) -> bool:
            return a is not None and b is not None and a[0] == b[0] and a[2] == b[2]

        def blob_of(entry: tuple[str, str, str] | None) -> bytes | None:
            if entry is None or entry[1] != "blob":
                return b""
            proc = git("cat-file", "blob", entry[2], raw=True)
            return proc.stdout if proc.returncode == 0 else None

        for path in paths:
            merged = entries["tree"].get(path)
            on_from = entries["from"].get(path)
            on_base = entries["base"].get(path)
            on_head = entries["head"].get(path)
            # One side's version, unchanged, is what git left when it could not merge the file
            # line by line (its conflict markers make a merged text differ from both sides),
            # whatever marker-like lines that version legitimately holds.
            if on_from and on_head and on_base is None and same(merged, on_head):
                other.append({"path": path, "kind": "base_deleted"})
                continue
            if on_from and on_base and on_head is None and same(merged, on_base):
                other.append({"path": path, "kind": "chat_deleted"})
                continue
            if on_base and on_head and merged and merged[1] == "blob" and same(merged, on_base):
                other.append({"path": path, "kind": "binary"})
                continue
            if merged and merged[1] == "blob" and merged[0] in ("100644", "100755"):
                data = blob_of(merged)
                if data is None:
                    return [], [], [], f"git cat-file {merged[2][:12]} failed"
                sides = [blob_of(on_base), blob_of(on_from), blob_of(on_head)]
                if any(side is None for side in sides):
                    return [], [], [], f"git cat-file failed for a version of {path}"
                if leftover_markers(data, sides[0], sides[1], sides[2]):
                    text.append(path)
                    continue
            unknown.append(path)
    return text, other, unknown, ""


def tree_of(cwd: Path, rev: str) -> str:
    proc = run_git(cwd, "rev-parse", "--verify", "--quiet", f"{rev}^{{tree}}")
    return proc.stdout.strip() if proc.returncode == 0 else ""


def object_tree_of(worktree: Path, commit: str) -> str:
    """The root tree of ``commit`` (a full SHA) read with ``_object_store_git``: no replace ref and
    no commit-graph an agent wrote decides it ("" when it cannot be read)."""
    if not is_full_sha(commit):
        return ""
    with _object_store_git(worktree) as git:
        if git is None:
            return ""
        proc = git("rev-parse", "--verify", "--quiet", f"{commit}^{{tree}}")
    tree = proc.stdout.strip() if proc.returncode == 0 else ""
    return tree if is_full_sha(tree) else ""


def save_prefork_ref(worktree: Path, slug: str, head: str) -> tuple[str, str]:
    """Keep the chat's pre-rebuild head as refs/hermes-prefork/<slug>/<n>: (ref, error).

    The newest five per chat are kept. Never under refs/remotes (``local_commits`` treats
    those as already pushed) and never a branch.
    """
    prefix = f"{PREFORK_REF_PREFIX}{slug}/"
    listed = run_git(worktree, "for-each-ref", "--format=%(refname)", prefix)
    numbers: list[int] = []
    for line in listed.stdout.splitlines() if listed.returncode == 0 else []:
        tail = line[len(prefix):] if line.startswith(prefix) else ""
        if tail.isdigit():
            numbers.append(int(tail))
    ref = f"{prefix}{max(numbers, default=0) + 1}"
    proc = run_git(worktree, "update-ref", ref, head, "")
    if proc.returncode != 0:
        return "", git_error(proc) or "update-ref failed"
    for old in sorted(numbers)[: max(0, len(numbers) + 1 - _PREFORK_KEEP)]:
        run_git(worktree, "update-ref", "-d", f"{prefix}{old}")
    return ref, ""


def marker_files(worktree: Path, paths: list[str]) -> list[str]:
    """The ``paths`` whose current file text has an opening and a closing marker line (``<<<<<<<``
    and ``>>>>>>>``, or longer runs: see ``has_marker_run``)."""
    out: list[str] = []
    for path in paths:
        try:
            data = (worktree / path).read_bytes()
        except OSError:
            continue
        if has_marker_run(data):
            out.append(path)
    return out


def git_common_dir(cwd: Path) -> Path | None:
    proc = run_git(cwd, "rev-parse", "--git-common-dir")
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    raw = Path(proc.stdout.strip())
    path = raw if raw.is_absolute() else (cwd / raw)
    try:
        return path.resolve()
    except OSError:
        return path


class StashWatch:
    """Notices any ``git stash`` push/pop/drop in a repository while chat turns run.

    ``refs/stash`` is one ref shared by the main checkout and every worktree, so an agent's
    ``git stash`` / ``git stash pop`` in one chat can move another chat's edits into its own
    tree. A pop can leave the ref exactly as it was, so comparing start and end states is not
    enough: while any turn is registered, a background thread samples the stash ref and its
    reflog file (cheap ``stat`` calls) and bumps a per-repository generation on every change.
    """

    def __init__(self, interval_s: float = 0.5) -> None:
        self._interval_s = interval_s
        self._lock = threading.Lock()
        self._watchers: dict[Path, int] = {}
        self._generation: dict[Path, int] = {}
        self._last: dict[Path, Any] = {}
        self._thread: threading.Thread | None = None

    @staticmethod
    def fingerprint(common: Path) -> Any:
        if (common / "reftable").exists():
            ref = run_git(common, "rev-parse", "-q", "--verify", "refs/stash")
            log = run_git(common, "reflog", "show", "--format=%H", "refs/stash")
            return ("reftable", ref.stdout.strip(), log.stdout.strip())
        parts: list[Any] = []
        for rel in ("refs/stash", "logs/refs/stash"):
            try:
                st = (common / rel).stat()
                parts.append((st.st_ino, st.st_size, st.st_mtime_ns))
            except OSError:
                parts.append(None)
        return tuple(parts)

    def _sample(self, common: Path) -> None:
        fp = self.fingerprint(common)
        with self._lock:
            if common in self._last and self._last[common] != fp:
                self._generation[common] = self._generation.get(common, 0) + 1
            self._last[common] = fp

    def _loop(self) -> None:
        while True:
            with self._lock:
                watched = [path for path, count in self._watchers.items() if count > 0]
                if not watched:
                    self._thread = None
                    return
            for common in watched:
                self._sample(common)
            time.sleep(self._interval_s)

    def begin(self, cwd: Path) -> tuple[Path, int] | None:
        """Start watching ``cwd``'s repository; returns a token for :meth:`changed` / :meth:`end`."""
        common = git_common_dir(cwd)
        if common is None:
            return None
        self._sample(common)
        with self._lock:
            self._watchers[common] = self._watchers.get(common, 0) + 1
            token = (common, self._generation.get(common, 0))
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, name="harness-stash-watch", daemon=True)
                self._thread.start()
        return token

    def changed(self, token: tuple[Path, int] | None) -> bool:
        """True if the stash changed (anywhere in the repository) since ``begin``."""
        if token is None:
            return False
        common, generation = token
        self._sample(common)
        with self._lock:
            return self._generation.get(common, 0) != generation

    def end(self, token: tuple[Path, int] | None) -> None:
        if token is None:
            return
        common = token[0]
        with self._lock:
            count = self._watchers.get(common, 0) - 1
            if count <= 0:
                self._watchers.pop(common, None)
            else:
                self._watchers[common] = count


def parse_review_verdict(text: str) -> tuple[str, str]:
    """Return ``(PASS|FAIL, verdict line)`` from the last ``HARNESS_REVIEW:`` line.

    A missing marker, or a PASS line with anything after it, counts as FAIL.
    """
    last_match: re.Match[str] | None = None
    for line in (text or "").splitlines():
        match = _REVIEW_LINE_RE.match(line.strip())
        if match:
            last_match = match
    if last_match is None:
        return "FAIL", f"{REVIEW_MARKER} FAIL — reviewer printed no {REVIEW_MARKER} verdict line"
    word = last_match.group(1).upper()
    rest = last_match.group(2).strip().strip("*_` ").rstrip(".").strip()
    if word == "PASS":
        if rest:
            return "FAIL", f"{REVIEW_MARKER} FAIL — ambiguous verdict line: PASS {rest}"[:300]
        return "PASS", f"{REVIEW_MARKER} PASS"
    reason = rest.lstrip("—–-: ").strip() or "no reason given"
    return "FAIL", f"{REVIEW_MARKER} FAIL — {reason}"[:300]


def iso_utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def request_path(queue_dir: Path, slug: str) -> Path:
    return queue_dir / f"{slug}.request.json"


def result_path(queue_dir: Path, slug: str) -> Path:
    return queue_dir / f"{slug}.result.json"


def write_json_atomic(path: Path, payload: dict[str, Any], mode: int = 0o644) -> None:
    """Write JSON via tmp file + ``os.replace`` so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def build_land_request(
    *,
    slug: str,
    worktree: Path,
    branch: str,
    base: str,
    fork_sha: str,
    head_sha: str,
    verdict: str,
    mode: str,
    title: str,
) -> dict[str, Any]:
    return {
        "version": LAND_PROTOCOL_VERSION,
        "session": slug,
        "worktree": str(worktree),
        "branch": branch,
        "base": base,
        "fork_sha": fork_sha,
        "head_sha": head_sha,
        "verdict": "PASS" if verdict == "PASS" else "FAIL",
        "mode": mode,
        "title": title,
        "created": iso_utc_now(),
    }


def land_outcome_text(
    result: dict[str, Any],
    *,
    base: str,
    branch: str,
    verdict: str,
) -> str:
    """Human line streamed to the chat for a lander result."""
    status = str(result.get("status") or "").strip()
    if status == "landed":
        sha = str(result.get("landed_sha") or result.get("head_sha") or "")
        return f"✓ Landed on {base} as {sha[:7]}"
    if status == "conflict":
        return f"⚠ Conflict with {base} → pushed branch {branch}"
    if status == "branch_pushed":
        if verdict == "PASS":
            return f"↳ Pushed branch {branch} (land_mode=branch, not landed)"
        return f"↳ Pushed branch {branch} (review FAIL, not landed)"
    message = str(result.get("message") or "").strip() or "no details"
    return f"✗ Landing failed for {branch}: {message}"
