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
from typing import Any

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


_MARKER_OPEN_RE = re.compile(r"^\+<{7}(?:[ \t].*)?$")
_MARKER_CLOSE_RE = re.compile(r"^\+>{7}(?:[ \t].*)?$")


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
_LINE_OPEN_RE = re.compile(r"^<{7}(?:[ \t].*)?$", re.MULTILINE)
_LINE_CLOSE_RE = re.compile(r"^>{7}(?:[ \t].*)?$", re.MULTILINE)


def refork_tree(worktree: Path, tip: str, head: str) -> tuple[str, list[str], str]:
    """Merge the chat's ``head`` onto ``tip`` in memory: (tree, conflicted paths, error).

    Nothing in the worktree, index or refs changes. git picks the merge base itself (the
    newest commit both histories share), so base commits an honest merge already brought into
    the chat are not replayed as the chat's own change. Conflicted text files carry diff3
    markers in the tree; for binary and modify/delete conflicts git keeps one side (for a
    binary file, ``tip``'s) without markers.
    """
    proc = run_git(
        worktree,
        "-c",
        "merge.conflictStyle=diff3",
        "merge-tree",
        "--write-tree",
        "--name-only",
        "--no-messages",
        "-z",
        tip,
        head,
    )
    if proc.returncode not in (0, 1):
        return "", [], git_error(proc) or f"git merge-tree exited {proc.returncode}"
    parts = proc.stdout.split("\0")
    tree = parts[0].strip() if parts else ""
    if not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", tree):
        return "", [], "git merge-tree printed no tree"
    conflicts: list[str] = []
    if proc.returncode == 1:
        for path in parts[1:]:
            if path and path not in conflicts and not _is_harness_path(path):
                conflicts.append(path)
        if not conflicts:
            return "", [], "git merge-tree reported a conflict without paths"
    return tree, conflicts, ""


def tree_of(cwd: Path, rev: str) -> str:
    proc = run_git(cwd, "rev-parse", "--verify", "--quiet", f"{rev}^{{tree}}")
    return proc.stdout.strip() if proc.returncode == 0 else ""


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
    """The ``paths`` whose current file text has a ``<<<<<<<`` and a ``>>>>>>>`` marker line."""
    out: list[str] = []
    for path in paths:
        try:
            data = (worktree / path).read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue
        text = data.decode("utf-8", errors="replace")
        if _LINE_OPEN_RE.search(text) and _LINE_CLOSE_RE.search(text):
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
