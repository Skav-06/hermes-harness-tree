"""Worktree snapshots: prove a read-only stage changed nothing, and undo it if it did.

``take_snapshot`` records a git checkout's state without touching it: HEAD, the checked-out
branch, a tree object of every non-ignored file (built in a throwaway index, so uncommitted
and untracked work is captured), the index, the repo config and hooks, and the global git
config. ``check_snapshot`` compares the checkout with that record, and ``restore_snapshot``
puts every difference back.

Ignored files and ``.harness_tree/`` are out of scope (the harness writes plans there).
Untracked files over ``BIG_UNTRACKED_BYTES`` are compared by size/mtime only.

The shared main checkout may be fast-forwarded by the host lander or the sync job while a
read-only stage runs there. When ``shared=True`` a fast-forward of a clean checkout is taken
as external: refs are never moved back, only edits on top of the new HEAD are undone.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat as stat_mod
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from .gitsafe import git_cmd, git_env, global_config_files

HARNESS_DIR = ".harness_tree"
BIG_UNTRACKED_BYTES = 32 * 1024 * 1024
_MAX_LISTED = 12


def _git(
    cwd: Path,
    *args: str,
    env: dict[str, str] | None = None,
    input_bytes: bytes | None = None,
    timeout: float = 120.0,
    hooks_off: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    """git with the harness's safe config (``gitsafe``). ``hooks_off=False`` keeps the
    repository's ``core.hooksPath``: only for queries that run nothing (``--git-path hooks``)."""
    full_env = git_env()
    full_env["GIT_OPTIONAL_LOCKS"] = "0"
    full_env["LC_ALL"] = "C"
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        full_env.pop(key, None)
    if env:
        full_env.update(env)
    try:
        return subprocess.run(
            git_cmd(*args) if hooks_off else ["git", "-c", "core.fsmonitor=false", *args],
            cwd=str(cwd),
            env=full_env,
            input=input_bytes,
            capture_output=True,
            check=False,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(["git", *args], 125, b"", str(exc).encode())


def _out(proc: subprocess.CompletedProcess[bytes]) -> str:
    return proc.stdout.decode("utf-8", "surrogateescape").strip() if proc.returncode == 0 else ""


def _err(proc: subprocess.CompletedProcess[bytes]) -> str:
    text = (proc.stderr or b"").decode("utf-8", "replace").strip()
    return " ".join(text.split())[:200] or f"git exited {proc.returncode}"


def _abs_git_path(top: Path, raw: str) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_absolute() else (top / path)


@dataclass
class WorktreeSnapshot:
    top: Path
    head: str
    ref: str
    tree: str
    head_tree: str
    index_sig: str
    index_path: Path | None
    index_bytes: bytes | None
    clean: bool
    shared: bool
    big_untracked: dict[str, tuple[int, int]] = field(default_factory=dict)
    config_files: dict[str, bytes | None] = field(default_factory=dict)
    hooks_dir: Path | None = None
    hooks: dict[str, tuple[bytes, int]] = field(default_factory=dict)
    taken_at: float = 0.0


@dataclass
class GuardReport:
    """Result of comparing a checkout with its snapshot."""

    changed: list[tuple[str, str]] = field(default_factory=list)  # (status, path) vs baseline
    new_untracked: list[str] = field(default_factory=list)
    head_moved: bool = False
    external_ff: bool = False
    ref_changed: bool = False
    index_changed: bool = False
    meta_changed: list[str] = field(default_factory=list)  # .git/config, hooks
    big_changed: list[str] = field(default_factory=list)
    baseline_tree: str = ""
    current_tree: str = ""
    error: str = ""

    @property
    def violation(self) -> bool:
        """A change that is more than stray new untracked files."""
        return bool(
            self.ref_changed
            or (self.head_moved and not self.external_ff)
            or self.index_changed
            or self.meta_changed
            or self.big_changed
            or any(status != "A" for status, _ in self.changed)
            or any(path not in self.new_untracked for status, path in self.changed if status == "A")
        )

    @property
    def any_change(self) -> bool:
        return self.violation or bool(self.changed) or bool(self.new_untracked)

    def describe(self) -> str:
        parts: list[str] = []
        if self.ref_changed:
            parts.append("switched branch")
        if self.head_moved and not self.external_ff:
            parts.append("moved HEAD (commit/reset)")
        if self.index_changed:
            parts.append("changed the git index")
        if self.meta_changed:
            parts.append("changed " + ", ".join(self.meta_changed[:4]))
        paths = [p for s, p in self.changed if not (s == "A" and p in self.new_untracked)]
        if paths:
            shown = ", ".join(paths[:_MAX_LISTED])
            more = f" (+{len(paths) - _MAX_LISTED} more)" if len(paths) > _MAX_LISTED else ""
            parts.append(f"edited {shown}{more}")
        if self.new_untracked:
            shown = ", ".join(self.new_untracked[:_MAX_LISTED])
            more = f" (+{len(self.new_untracked) - _MAX_LISTED} more)" if len(self.new_untracked) > _MAX_LISTED else ""
            parts.append(f"created {shown}{more}")
        if self.big_changed:
            parts.append("changed large untracked file(s) " + ", ".join(self.big_changed[:4]))
        return "; ".join(parts) or "no changes"


# --------------------------------------------------------------------------- helpers


def _list_z(proc: subprocess.CompletedProcess[bytes]) -> list[str]:
    if proc.returncode != 0 or not proc.stdout:
        return []
    return [p.decode("utf-8", "surrogateescape") for p in proc.stdout.split(b"\0") if p]


def _is_harness_path(path: str) -> bool:
    return path == HARNESS_DIR or path.startswith(HARNESS_DIR + "/")


def _index_sig(top: Path) -> str:
    proc = _git(top, "ls-files", "--stage", "-z")
    if proc.returncode != 0:
        return ""
    return hashlib.sha256(proc.stdout).hexdigest()


def _big_untracked(top: Path) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for path in _list_z(_git(top, "ls-files", "-o", "--exclude-standard", "-z")):
        if _is_harness_path(path):
            continue
        try:
            st = (top / path).lstat()
        except OSError:
            continue
        if stat_mod.S_ISREG(st.st_mode) and st.st_size > BIG_UNTRACKED_BYTES:
            out[path] = (st.st_size, st.st_mtime_ns)
    return out


def _worktree_tree(top: Path, index_path: Path | None, excludes: list[str]) -> tuple[str, str]:
    """Tree object of every non-ignored file (throwaway index; the real one is untouched)."""
    with tempfile.TemporaryDirectory(prefix="harness-guard-") as tmp:
        tmp_index = Path(tmp) / "index"
        env = {"GIT_INDEX_FILE": str(tmp_index)}
        seeded = False
        if index_path is not None and index_path.is_file():
            try:
                tmp_index.write_bytes(index_path.read_bytes())  # keeps the stat cache: only changed files are hashed
                seeded = True
            except OSError:
                seeded = False
        if not seeded:
            rd = _git(top, "read-tree", "HEAD", env=env)
            if rd.returncode != 0:
                return "", f"read-tree failed: {_err(rd)}"
        # No exclude pathspec for .harness_tree: git refuses ("paths are ignored") when an
        # exclude names an ignored path. It is normally ignored anyway, and every diff
        # filters harness paths. Large untracked files are skipped unless now ignored.
        if excludes:
            ignored = set(
                _list_z(
                    _git(
                        top,
                        "check-ignore",
                        "--no-index",
                        "-z",
                        "--stdin",
                        input_bytes=b"\0".join(p.encode("utf-8", "surrogateescape") for p in excludes) + b"\0",
                    )
                )
            )
            excludes = [p for p in excludes if p not in ignored]
        specs = ["."]
        specs.extend(f":(exclude,literal){p}" for p in excludes)
        add = _git(top, "add", "-A", "--", *specs, env=env, timeout=600.0)
        if add.returncode != 0:
            return "", f"git add failed: {_err(add)}"
        wt = _git(top, "write-tree", env=env)
        tree = _out(wt)
        if not tree:
            return "", f"write-tree failed: {_err(wt)}"
        return tree, ""


def _repo_meta_paths(top: Path) -> tuple[list[Path], Path | None]:
    files: list[Path] = []
    common = _abs_git_path(top, _out(_git(top, "rev-parse", "--git-common-dir")))
    gitdir = _abs_git_path(top, _out(_git(top, "rev-parse", "--git-dir")))
    if common is not None:
        files.append(common / "config")
    if gitdir is not None:
        files.append(gitdir / "config.worktree")
    # The hooks dir an agent's git would run (the repo's core.hooksPath, else .git/hooks).
    hooks = _abs_git_path(top, _out(_git(top, "rev-parse", "--git-path", "hooks", hooks_off=False)))
    # The global git config agent CLIs and their commands read (the harness's own git never
    # does): a read-only stage that plants core.hooksPath or core.fsmonitor there would get code
    # run by a later writing stage. Kernel-sandboxed stages cannot write it at all.
    files.extend(Path(raw) for raw in global_config_files())
    return files, hooks


def _meta_label(path: Path) -> str:
    if str(path) in global_config_files():
        return f"global git config {path}"
    return path.name


def _read_hooks(hooks_dir: Path | None) -> dict[str, tuple[bytes, int]]:
    out: dict[str, tuple[bytes, int]] = {}
    if hooks_dir is None or not hooks_dir.is_dir():
        return out
    try:
        entries = list(hooks_dir.iterdir())
    except OSError:
        return out
    for entry in entries:
        try:
            st = entry.lstat()
            if stat_mod.S_ISREG(st.st_mode) and st.st_size <= 1024 * 1024:
                out[entry.name] = (entry.read_bytes(), stat_mod.S_IMODE(st.st_mode))
            elif stat_mod.S_ISLNK(st.st_mode):
                out[entry.name] = (b"->" + os.readlink(entry).encode("utf-8", "surrogateescape"), -1)
        except OSError:
            continue
    return out


def _diff_trees(top: Path, a: str, b: str) -> list[tuple[str, str]]:
    if not a or not b or a == b:
        return []
    proc = _git(top, "diff-tree", "-r", "-z", "--no-renames", "--name-status", a, b)
    items = _list_z(proc)
    out: list[tuple[str, str]] = []
    for i in range(0, len(items) - 1, 2):
        out.append((items[i][:1], items[i + 1]))
    return out


def _is_ancestor(top: Path, old: str, new: str) -> bool:
    return _git(top, "merge-base", "--is-ancestor", old, new).returncode == 0


# --------------------------------------------------------------------------- public API


def take_snapshot(cwd: Path, *, shared: bool = False) -> tuple[WorktreeSnapshot | None, str]:
    """Record the checkout at ``cwd``. Returns ``(None, reason)`` when it is not a usable git checkout."""
    top_raw = _out(_git(cwd, "rev-parse", "--show-toplevel"))
    if not top_raw:
        return None, "not a git checkout"
    top = Path(top_raw)
    head = _out(_git(top, "rev-parse", "--verify", "-q", "HEAD"))
    if not head:
        return None, "no HEAD commit"
    ref = _out(_git(top, "symbolic-ref", "-q", "HEAD"))
    head_tree = _out(_git(top, "rev-parse", "HEAD^{tree}"))
    index_path = _abs_git_path(top, _out(_git(top, "rev-parse", "--git-path", "index")))
    index_bytes: bytes | None = None
    if index_path is not None and index_path.is_file():
        try:
            index_bytes = index_path.read_bytes()
        except OSError:
            index_bytes = None
    big = _big_untracked(top)
    tree, err = _worktree_tree(top, index_path, sorted(big))
    if not tree:
        return None, err
    index_sig = _index_sig(top)
    index_clean = _git(top, "diff-index", "--cached", "--quiet", "HEAD", "--").returncode == 0
    config_paths, hooks_dir = _repo_meta_paths(top)
    configs: dict[str, bytes | None] = {}
    for path in config_paths:
        try:
            configs[str(path)] = path.read_bytes() if path.is_file() else None
        except OSError:
            configs[str(path)] = None
    snap = WorktreeSnapshot(
        top=top,
        head=head,
        ref=ref,
        tree=tree,
        head_tree=head_tree,
        index_sig=index_sig,
        index_path=index_path,
        index_bytes=index_bytes,
        clean=(tree == head_tree and index_clean and not big),
        shared=shared,
        big_untracked=big,
        config_files=configs,
        hooks_dir=hooks_dir,
        hooks=_read_hooks(hooks_dir),
        taken_at=time.time(),
    )
    return snap, ""


def check_snapshot(snap: WorktreeSnapshot) -> GuardReport:
    """Compare the checkout with ``snap`` (read-only; never modifies anything)."""
    top = snap.top
    report = GuardReport()
    head = _out(_git(top, "rev-parse", "--verify", "-q", "HEAD"))
    ref = _out(_git(top, "symbolic-ref", "-q", "HEAD"))
    if not head:
        report.error = "HEAD unreadable after the stage"
        report.head_moved = True
        return report
    report.ref_changed = ref != snap.ref
    report.head_moved = head != snap.head

    big_now = _big_untracked(top)
    for path, sig in snap.big_untracked.items():
        if big_now.get(path) != sig:
            report.big_changed.append(path)
    excludes = sorted(set(snap.big_untracked) | set(big_now))
    current_tree, err = _worktree_tree(top, snap.index_path, excludes)
    if not current_tree:
        report.error = err
        return report
    report.current_tree = current_tree

    baseline = snap.tree
    index_sig_now = _index_sig(top)
    if (
        report.head_moved
        and snap.shared
        and not report.ref_changed
        and snap.clean
        and _is_ancestor(top, snap.head, head)
    ):
        # Lander/sync fast-forwarded the clean shared checkout: judge edits against the new HEAD.
        report.external_ff = True
        baseline = _out(_git(top, "rev-parse", f"{head}^{{tree}}"))
        report.index_changed = _git(top, "diff-index", "--cached", "--quiet", "HEAD", "--").returncode != 0
    else:
        report.index_changed = bool(snap.index_sig) and index_sig_now != snap.index_sig
    report.baseline_tree = baseline

    report.changed = [(s, p) for s, p in _diff_trees(top, baseline, current_tree) if not _is_harness_path(p)]
    if report.changed:
        tracked_now = set(_list_z(_git(top, "ls-files", "-z")))
        report.new_untracked = [p for s, p in report.changed if s == "A" and p not in tracked_now]
    for path in big_now:
        if path not in snap.big_untracked:
            report.new_untracked.append(path)
            report.changed.append(("A", path))

    config_paths, hooks_dir = _repo_meta_paths(top)
    for path in config_paths:
        try:
            now = path.read_bytes() if path.is_file() else None
        except OSError:
            now = None
        if now != snap.config_files.get(str(path)):
            report.meta_changed.append(_meta_label(path))
    if _read_hooks(hooks_dir if hooks_dir is not None else snap.hooks_dir) != snap.hooks:
        report.meta_changed.append("hooks")
    return report


def _safe_remove(top: Path, rel: str) -> bool:
    target = top / rel
    try:
        top_res = top.resolve()
        parent_res = target.parent.resolve()
    except OSError:
        return False
    if not (parent_res == top_res or parent_res.is_relative_to(top_res)):
        return False
    if parent_res == top_res and target.name in {".git", ""}:
        return False
    try:
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)
        else:
            return True
    except OSError:
        return False
    # Drop directories the removal left empty (never the checkout root).
    cur = target.parent
    while True:
        try:
            if cur.resolve() == top_res:
                break
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent
    return True


def _write_index(index_path: Path, data: bytes) -> bool:
    """Replace the index using git's own lock-file protocol."""
    lock = index_path.with_name(index_path.name + ".lock")
    deadline = time.monotonic() + 3.0
    while True:
        try:
            fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        except OSError:
            return False
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(lock, index_path)
        return True
    except OSError:
        try:
            lock.unlink()
        except OSError:
            pass
        return False


def restore_snapshot(snap: WorktreeSnapshot, report: GuardReport | None = None) -> tuple[bool, list[str]]:
    """Undo every change ``check_snapshot`` finds. Returns ``(fully_restored, notes)``."""
    top = snap.top
    notes: list[str] = []
    if report is None:
        report = check_snapshot(snap)
    if report.error and not report.current_tree:
        return False, [report.error]

    # 1. Refs: branch switch / commits / resets (never undo an external fast-forward).
    if report.ref_changed or (report.head_moved and not report.external_ff):
        if snap.ref:
            upd = _git(top, "update-ref", "-m", "harness: undo read-only stage", snap.ref, snap.head)
            if upd.returncode != 0:
                notes.append(f"could not reset {snap.ref}: {_err(upd)}")
            if report.ref_changed:
                sym = _git(top, "symbolic-ref", "HEAD", snap.ref)
                if sym.returncode != 0:
                    notes.append(f"could not switch HEAD back to {snap.ref}: {_err(sym)}")
        else:
            upd = _git(top, "update-ref", "--no-deref", "-m", "harness: undo read-only stage", "HEAD", snap.head)
            if upd.returncode != 0:
                notes.append(f"could not reset detached HEAD: {_err(upd)}")

    # 2. Files: remove what was added, re-checkout what was changed or deleted.
    baseline = report.baseline_tree or snap.tree
    current = report.current_tree
    entries = [(s, p) for s, p in _diff_trees(top, baseline, current) if not _is_harness_path(p)]
    entries.extend(("A", p) for p in report.new_untracked if p not in {q for _, q in entries})
    added = [p for s, p in entries if s == "A"]
    restore_paths = [p for s, p in entries if s != "A"]
    for path in added:
        if not _safe_remove(top, path):
            notes.append(f"could not remove {path}")
    if restore_paths:
        with tempfile.TemporaryDirectory(prefix="harness-guard-") as tmp:
            env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
            rd = _git(top, "read-tree", baseline, env=env)
            if rd.returncode != 0:
                notes.append(f"read-tree failed: {_err(rd)}")
            else:
                for path in restore_paths:
                    tgt = top / path
                    # A directory now sitting where a file was must go before checkout.
                    if tgt.is_dir() and not tgt.is_symlink():
                        _safe_remove(top, path)
                payload = b"\0".join(p.encode("utf-8", "surrogateescape") for p in restore_paths) + b"\0"
                co = _git(top, "checkout-index", "-f", "-z", "--stdin", env=env, input_bytes=payload)
                if co.returncode != 0:
                    notes.append(f"checkout-index failed: {_err(co)}")
    for path in report.big_changed:
        notes.append(f"large untracked file {path} changed and cannot be restored")

    # 3. Index.
    if report.external_ff:
        if report.index_changed:
            rs = _git(top, "read-tree", "HEAD")
            if rs.returncode != 0:
                notes.append(f"could not reset the index: {_err(rs)}")
    elif snap.index_path is not None and snap.index_bytes is not None:
        try:
            current_bytes = snap.index_path.read_bytes() if snap.index_path.is_file() else None
        except OSError:
            current_bytes = None
        if report.index_changed or report.head_moved or report.ref_changed or current_bytes is None:
            if not _write_index(snap.index_path, snap.index_bytes):
                notes.append("could not restore the git index (index.lock busy)")

    # 4. Repo config and hooks.
    for raw_path, data in snap.config_files.items():
        path = Path(raw_path)
        try:
            now = path.read_bytes() if path.is_file() else None
        except OSError:
            now = None
        if now == data:
            continue
        try:
            if data is None:
                path.unlink(missing_ok=True)
            else:
                tmp_path = path.with_name(path.name + ".harness-restore")
                tmp_path.write_bytes(data)
                os.replace(tmp_path, path)
        except OSError as exc:
            notes.append(f"could not restore {path.name}: {exc}")
    if snap.hooks_dir is not None:
        current_hooks = _read_hooks(snap.hooks_dir)
        for name in set(current_hooks) - set(snap.hooks):
            try:
                (snap.hooks_dir / name).unlink()
            except OSError as exc:
                notes.append(f"could not remove hook {name}: {exc}")
        for name, (data, mode) in snap.hooks.items():
            if current_hooks.get(name) == (data, mode):
                continue
            hook_path = snap.hooks_dir / name
            try:
                if mode == -1:
                    if hook_path.exists() or hook_path.is_symlink():
                        hook_path.unlink()
                    os.symlink(data[2:].decode("utf-8", "surrogateescape"), hook_path)
                else:
                    if hook_path.is_symlink():
                        hook_path.unlink()
                    hook_path.write_bytes(data)
                    os.chmod(hook_path, mode)
            except OSError as exc:
                notes.append(f"could not restore hook {name}: {exc}")

    after = check_snapshot(snap)
    if after.error:
        notes.append(after.error)
        return False, notes
    leftover = after.violation or bool(after.new_untracked)
    if leftover:
        notes.append("still differs after restore: " + after.describe())
    return not leftover and not report.big_changed, notes


def save_patch(snap: WorktreeSnapshot, current_tree: str, dest_dir: Path, label: str) -> Path | None:
    """Write the diff from the snapshot to ``current_tree`` as a binary patch file."""
    if not current_tree or current_tree == snap.tree:
        return None
    proc = _git(snap.top, "diff", "--binary", "--no-renames", snap.tree, current_tree, "--", ".", f":(exclude){HARNESS_DIR}")
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in label)[:80] or "stage"
        path = dest_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{safe}.patch"
        path.write_bytes(proc.stdout)
        return path
    except OSError:
        return None


def current_tree(snap: WorktreeSnapshot) -> str:
    big_now = _big_untracked(snap.top)
    tree, _ = _worktree_tree(snap.top, snap.index_path, sorted(set(snap.big_untracked) | set(big_now)))
    return tree


__all__ = [
    "BIG_UNTRACKED_BYTES",
    "GuardReport",
    "WorktreeSnapshot",
    "check_snapshot",
    "current_tree",
    "restore_snapshot",
    "save_patch",
    "take_snapshot",
]
