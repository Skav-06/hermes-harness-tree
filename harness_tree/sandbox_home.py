"""Private, throwaway home, temp and CLI state directories for kernel-sandboxed read-only stages.

A read-only stage (gate / plan) under the Landlock write block (``rosandbox``) may write one
directory only: a fresh scratch directory per run under ``<state_dir>/ro-sandbox/``, deleted
when the run ends. Its CLI gets

* ``HOME``, ``TMPDIR`` (and ``TMP`` / ``TEMP`` when set) and the ``XDG_*`` directories inside that
  scratch directory, so nothing it writes lands where a later unsandboxed git, python or agent
  CLI run would pick it up: ``~/.gitconfig`` with ``core.hooksPath`` or ``core.fsmonitor``, a
  user-site ``.pth`` file, ``~/.config/...``. The real home and ``/tmp`` are not writable at all.
* a per-run copy of its CLI's state directory (``CODEX_HOME``, ``CLAUDE_CONFIG_DIR``, agy's
  ``~/.gemini``), so it can read its login and config, refresh its login and record its session
  as usual. Bulky data a run does not need (other sessions, logs, caches) is not copied; the
  session being resumed is. Neither are codex's thread databases (``state_*.sqlite``,
  ``thread_history_*.sqlite``): they record each transcript by its absolute path in the real
  directory, which the run cannot write, so ``codex exec resume`` would fail on them. Without
  them codex finds the copied transcript by its file name.

Only two kinds of files ever reach the real state directory, both checked:

* the login file (``auth.json``, ``.credentials.json``, agy's token files). An OAuth refresh
  rotates the refresh token, so it is synced both ways while the run is going (every
  ``LOGIN_SYNC_INTERVAL_S``) and once more at the end, under the lock the CLI itself takes to
  commit a refresh (codex's ``auth.lock``): other runs on the account see the rotated token
  within a moment, a hard kill loses at most one interval, and a refresh made elsewhere reaches
  the run. A login only goes back if it is a regular file holding a login of the CLI's own shape,
  for the account the run started with and not older than that login. If both sides changed, a
  different account (a re-login) or else the newer refresh wins.
* this run's own session transcript: the one it resumed (copied in at the start), unless the
  real one changed meanwhile, and new ``*.jsonl`` files named the CLI's way after the session id
  the CLI reported in this run, if no real transcript holds that id yet. A real file that was
  not copied in is never overwritten, so a run cannot plant history in another chat's session.
  Transcripts are data the CLI reads back as a conversation, never something it runs.

Everything else the run wrote is discarded with the scratch directory: an ``AGENTS.md``,
``config.toml`` (MCP servers, notify commands), ``hooks.json``, rules, skills, plugins, memories
or databases it planted never reach a later run. The scratch directory is removed without
recursion, so a deep directory chain the run made cannot make the cleanup (or the sweep of
leftovers) fail on Python 3.11, whose ``shutil.rmtree`` recurses once per level.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import fnmatch
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import stat as stat_mod
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger("harness_tree.sandbox_home")

SCRATCH_DIR_NAME = "ro-sandbox"
STALE_AFTER_S = 24 * 3600.0  # scratch dirs a hard kill left behind
MAX_LOGIN_BYTES = 1024 * 1024
MAX_SESSION_BYTES = 512 * 1024 * 1024
MAX_SESSION_FILES = 500
MAX_SESSION_TOTAL_BYTES = 1024 * 1024 * 1024
MAX_SESSION_DEPTH = 6  # path parts below the sessions dir, the file included
MAX_COPY_DEPTH = 32  # directory levels copied from a real state dir
MAX_WALK_ENTRIES = 200_000
LOGIN_SYNC_INTERVAL_S = 0.2  # a refresh reaches other runs on the account this fast
REAL_LOCK_WAIT_S = 2.0  # wait for the CLI's lock in a sync round (skipped when busy)
FINAL_LOCK_WAIT_S = 5.0  # wait for it in the last round (then saved without the lock)
COPY_LOCK_WAIT_S = 0.3  # the run's own lock: a run that sits on it only blocks its own sync
SYNC_JOIN_S = 15.0
REMOVE_DEADLINE_S = 120.0
SWEEP_DEADLINE_S = 10.0
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{5,199}")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


# --------------------------------------------------------------------------- login checks


def _json_object(data: bytes) -> dict[str, Any] | None:
    try:
        obj = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _codex_login_ok(data: bytes) -> bool:
    obj = _json_object(data)
    if obj is None:
        return False
    api_key = obj.get("OPENAI_API_KEY")
    tokens = obj.get("tokens")
    if api_key is not None and not isinstance(api_key, str):
        return False
    if tokens is not None and not isinstance(tokens, dict):
        return False
    return _nonempty_str(api_key) or (
        isinstance(tokens, dict)
        and (_nonempty_str(tokens.get("refresh_token")) or _nonempty_str(tokens.get("access_token")))
    )


def _codex_login_time(data: bytes) -> float | None:
    obj = _json_object(data) or {}
    raw = obj.get("last_refresh")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return datetime.fromisoformat(raw.strip().replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _codex_login_account(data: bytes) -> str | None:
    obj = _json_object(data) or {}
    tokens = obj.get("tokens")
    if isinstance(tokens, dict) and _nonempty_str(tokens.get("account_id")):
        return "chatgpt:" + str(tokens["account_id"]).strip()
    api_key = obj.get("OPENAI_API_KEY")
    if _nonempty_str(api_key):
        return "apikey:" + hashlib.sha256(str(api_key).strip().encode("utf-8")).hexdigest()[:16]
    return None


def _claude_login_ok(data: bytes) -> bool:
    oauth = (_json_object(data) or {}).get("claudeAiOauth")
    return isinstance(oauth, dict) and (
        _nonempty_str(oauth.get("refreshToken")) or _nonempty_str(oauth.get("accessToken"))
    )


def _claude_login_time(data: bytes) -> float | None:
    oauth = (_json_object(data) or {}).get("claudeAiOauth")
    value = oauth.get("expiresAt") if isinstance(oauth, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return None
    return float(value) / 1000.0 if value > 1e11 else float(value)


def _agy_login_ok(data: bytes) -> bool:
    if not data.strip() or b"\0" in data:
        return False
    obj = _json_object(data)
    if obj is None:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return True  # unknown text format: same benefit of the doubt as the account pool gives
    token = obj.get("token") if isinstance(obj.get("token"), dict) else obj
    return _nonempty_str(token.get("refresh_token")) or _nonempty_str(token.get("access_token"))


def _agy_login_account(data: bytes) -> str | None:
    email = (_json_object(data) or {}).get("id_token_email")
    return "email:" + email.strip().lower() if _nonempty_str(email) else None


@dataclass(frozen=True)
class _Profile:
    """Where a CLI keeps its state and which of it may come back from a sandboxed run."""

    env_var: str  # variable naming the state dir ("" = the state dir is HOME itself)
    default_rel: str  # state dir relative to HOME when env_var is unset
    copy_name: str  # name of the per-run copy inside the scratch dir
    skip: tuple[str, ...]  # relative paths (fnmatch patterns) not copied in
    logins: tuple[str, ...]  # login files (relative to the state dir) that may come back
    login_ok: Callable[[bytes], bool]
    login_time: Callable[[bytes], float | None]
    login_account: Callable[[bytes], str | None] = lambda _data: None
    login_lock: str = ""  # lock file (in the state dir) the CLI holds while it saves a refresh
    sessions: str = ""  # sessions dir relative to the state dir ("" = none come back)
    session_file: str = ""  # regex a transcript's file name matches; "{sid}" = the session id
    session_dir: str = ""  # regex every directory between the sessions dir and it matches
    copy_only: tuple[str, ...] = ()  # copy only these top-level entries (() = all not skipped)
    home_files: tuple[str, ...] = ()  # files from HOME the CLI reads when env_var is unset


_PROFILES: dict[str, _Profile] = {
    "codex": _Profile(
        env_var="CODEX_HOME",
        default_rel=".codex",
        copy_name="codex-home",
        skip=(
            "sessions", "archived_sessions", "log", "logs", "logs_*.sqlite*", "cache", "tmp", ".tmp",
            "generated_images", "shell_snapshots", "state_*.sqlite*", "thread_history_*.sqlite*",
        ),
        logins=("auth.json",),
        login_ok=_codex_login_ok,
        login_time=_codex_login_time,
        login_account=_codex_login_account,
        login_lock="auth.lock",
        sessions="sessions",
        session_file=r"rollout-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-{sid}\.jsonl",
        session_dir=r"\d{1,4}",
    ),
    "claude": _Profile(
        env_var="CLAUDE_CONFIG_DIR",
        default_rel=".claude",
        copy_name="claude-config",
        skip=(
            "projects", "file-history", "shell-snapshots", "todos", "statsig", "telemetry", "cache",
            "downloads", "backups", "debug", "logs", "paste-cache", "session-env", "uploads",
        ),
        logins=(".credentials.json",),
        login_ok=_claude_login_ok,
        login_time=_claude_login_time,
        sessions="projects",
        session_file=r"{sid}\.jsonl",
        session_dir=r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,254}",
        home_files=(".claude.json",),
    ),
    # agy keeps everything under $HOME/.gemini (HOME is the account's slot home): only that is
    # copied, without its conversation stores and caches, so an agy conversation started in a
    # sandboxed run cannot be resumed (agy then starts fresh with the chat context).
    "agy": _Profile(
        env_var="",
        default_rel="",
        copy_name="home",
        skip=(
            ".gemini/antigravity", ".gemini/*.linux-fresh", ".gemini/tmp", ".gemini/history",
            ".gemini/antigravity-cli/brain", ".gemini/antigravity-cli/conversations",
            ".gemini/antigravity-cli/cache", ".gemini/antigravity-cli/log",
            ".gemini/antigravity-cli/crashes", ".gemini/antigravity-cli/scratch",
            ".gemini/antigravity-cli/annotations", ".gemini/antigravity-cli/implicit",
        ),
        logins=(
            ".gemini/jetski-standalone-oauth-token",
            ".gemini/antigravity-cli/antigravity-oauth-token-unified",
        ),
        login_ok=_agy_login_ok,
        login_time=lambda _data: None,
        login_account=_agy_login_account,
        copy_only=(".gemini",),
    ),
}


# --------------------------------------------------------------------------- file helpers


def _read_fd(fd: int, limit: int) -> bytes | None:
    st = os.fstat(fd)
    if not stat_mod.S_ISREG(st.st_mode) or st.st_size > limit:
        return None
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(fd, 1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _read_regular(path: Path | str, limit: int, *, dir_fd: int | None = None) -> bytes | None:
    """Bytes of a regular file (never through a symlink), ``None`` if missing, special or too big."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dir_fd)
    except OSError:
        return None
    try:
        return _read_fd(fd, limit)
    except OSError:
        return None
    finally:
        os.close(fd)


def _digest(data: bytes | None) -> str:
    return "" if data is None else hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes, mode: int) -> None:
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_at(dir_fd: int, name: str, data: bytes, mode: int) -> None:
    """``_atomic_write`` relative to an open directory, never through a link."""
    tmp = f".{name}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, mode, dir_fd=dir_fd)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
            os.fchmod(fh.fileno(), mode)
        os.replace(tmp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp, dir_fd=dir_fd)
        raise


def _open_parent(top_fd: int, rel: str) -> tuple[int, str]:
    """An fd of ``rel``'s directory below ``top_fd`` (no link followed) and the file's name."""
    parts = [part for part in rel.split("/") if part]
    if not parts or any(part in (".", "..") for part in parts):
        raise OSError(errno.EINVAL, f"bad relative path {rel!r}")
    fd = os.dup(top_fd)
    try:
        for part in parts[:-1]:
            nxt = os.open(part, _DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = nxt
    except BaseException:
        os.close(fd)
        raise
    return fd, parts[-1]


@contextlib.contextmanager
def _flock(path: Path | str | None, wait_s: float, *, dir_fd: int | None = None) -> Iterator[bool]:
    """Hold an exclusive ``flock`` on a lock file (created if missing); yields whether it is held.

    Never blocks longer than ``wait_s``: whoever holds the lock (the CLI committing a refresh,
    or a sandboxed run sitting on its own copy's lock) cannot hang the harness.
    """
    fd = -1
    if path:
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600,
                         dir_fd=dir_fd)
        except OSError:
            fd = -1
    try:
        locked = False
        if fd >= 0:
            try:
                regular = stat_mod.S_ISREG(os.fstat(fd).st_mode)
            except OSError:
                regular = False
            deadline = time.monotonic() + wait_s
            while regular:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.02)
                except OSError:
                    break
        yield locked
    finally:
        if fd >= 0:
            os.close(fd)  # also releases the lock


def _walk_files(top_fd: int, max_depth: int) -> Iterator[tuple[tuple[str, ...], int]]:
    """Regular files below the directory ``top_fd``, without recursion and never through a link.

    Yields ``(path parts, fd of the file's directory)``; that fd is valid until the next item.
    Dot entries, paths of more than ``max_depth`` parts and everything after
    ``MAX_WALK_ENTRIES`` entries are left out.
    """
    stack: list[tuple[int, tuple[str, ...], list[str]]] = []
    try:
        first = os.dup(top_fd)
        try:
            stack.append((first, (), os.listdir(first)))
        except OSError:
            os.close(first)
            return
        seen = 0
        while stack:
            fd, rel, names = stack[-1]
            if not names:
                os.close(fd)
                stack.pop()
                continue
            name = names.pop()
            seen += 1
            if seen > MAX_WALK_ENTRIES:
                return
            if name.startswith("."):
                continue
            try:
                st = os.stat(name, dir_fd=fd, follow_symlinks=False)
            except OSError:
                continue
            parts = rel + (name,)
            if stat_mod.S_ISDIR(st.st_mode):
                if len(parts) >= max_depth:
                    continue
                try:
                    child = os.open(name, _DIR_FLAGS, dir_fd=fd)
                except OSError:
                    continue
                try:
                    stack.append((child, parts, os.listdir(child)))
                except OSError:
                    os.close(child)
            elif stat_mod.S_ISREG(st.st_mode):
                yield parts, fd
    finally:
        for fd, _rel, _names in stack:
            os.close(fd)


def _copy_tree(src: Path, dst: Path, profile: _Profile) -> None:
    """Copy ``src`` to ``dst`` without following symlinks; special files and skips are left out."""
    dst.mkdir(mode=0o700, exist_ok=True)
    pending: list[tuple[Path, Path, str]] = [(src, dst, "")]
    while pending:
        src_dir, dst_dir, rel = pending.pop()
        try:
            entries = list(os.scandir(src_dir))
        except OSError:
            continue
        for entry in entries:
            child_rel = f"{rel}/{entry.name}" if rel else entry.name
            if not rel and profile.copy_only and entry.name not in profile.copy_only:
                continue
            if any(fnmatch.fnmatchcase(child_rel, pattern) for pattern in profile.skip):
                continue
            target = dst_dir / entry.name
            try:
                if entry.is_symlink():
                    os.symlink(os.readlink(entry.path), target)
                elif entry.is_dir(follow_symlinks=False):
                    if child_rel.count("/") + 1 < MAX_COPY_DEPTH:
                        target.mkdir(mode=0o700)
                        pending.append((Path(entry.path), target, child_rel))
                elif entry.is_file(follow_symlinks=False):
                    shutil.copy2(entry.path, target, follow_symlinks=False)
            except OSError:
                continue  # unreadable or vanished: the CLI copes as with any missing cache


def _find_session_file(sessions_dir: Path, session_id: str) -> Path | None:
    """The transcript of ``session_id`` (a ``*.jsonl`` whose name holds the id), if any."""
    if not session_id or not _SESSION_ID_RE.fullmatch(session_id):
        return None
    try:
        top = os.open(sessions_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        with contextlib.closing(_walk_files(top, MAX_SESSION_DEPTH)) as files:
            for parts, _fd in files:
                if parts[-1].endswith(".jsonl") and session_id in parts[-1]:
                    return sessions_dir.joinpath(*parts)
    finally:
        os.close(top)
    return None


def _safe_rel_parts(rel: Path) -> bool:
    return bool(rel.parts) and all(part not in ("", ".", "..") and not part.startswith(".") for part in rel.parts)


def _open_dir_at(name: str | Path, dir_fd: int | None) -> int:
    """Open a directory (never through a link) and make sure this uid may empty it.

    A run may ``chmod`` its own directories to 000 or 0500; they are still ours, so the
    permissions are put back (through an ``O_PATH`` handle, so a link swapped in meanwhile is
    never followed) rather than leaving the directory behind.
    """
    try:
        fd = os.open(name, _DIR_FLAGS, dir_fd=dir_fd)
    except PermissionError:
        o_path = getattr(os, "O_PATH", 0)
        if not o_path:
            raise
        handle = os.open(name, o_path | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
        try:
            os.chmod(f"/proc/self/fd/{handle}", 0o700)
        finally:
            os.close(handle)
        fd = os.open(name, _DIR_FLAGS, dir_fd=dir_fd)
    try:
        mode = os.fstat(fd).st_mode
        if mode & 0o700 != 0o700:
            os.fchmod(fd, stat_mod.S_IMODE(mode) | 0o700)
    except OSError:
        pass
    return fd


def _empty_dir(top: int, deadline: float) -> None:
    """Delete everything in the directory ``top`` without recursion.

    Each round removes files and empty directories and moves the entries of every other
    directory up into ``top`` (renames relative to open directory fds, so no link is followed
    and no path grows long). At most two fds are open, whatever the depth of the tree.
    """
    serial = 0
    while time.monotonic() < deadline:
        try:
            # Rewind ``top`` first: btrfs lists through an open directory only the entries that
            # existed when its position was last reset (`os.listdir` resets it after reading,
            # before this round's moves), so the entries moved up would never be seen and the
            # loop would stop with them left behind.
            os.lseek(top, 0, os.SEEK_SET)
            names = os.listdir(top)
        except OSError:
            return
        if not names:
            return
        progress = False
        for name in names:
            if time.monotonic() >= deadline:
                return
            try:
                st = os.stat(name, dir_fd=top, follow_symlinks=False)
            except FileNotFoundError:
                progress = True
                continue
            except OSError:
                continue
            if not stat_mod.S_ISDIR(st.st_mode):
                try:
                    os.unlink(name, dir_fd=top)
                    progress = True
                except OSError:
                    pass
                continue
            try:
                os.rmdir(name, dir_fd=top)
                progress = True
                continue
            except OSError:
                pass
            try:
                child = _open_dir_at(name, top)
            except OSError:
                continue
            try:
                for sub in os.listdir(child):
                    serial += 1
                    try:
                        sub_st = os.stat(sub, dir_fd=child, follow_symlinks=False)
                        if stat_mod.S_ISDIR(sub_st.st_mode) and sub_st.st_mode & 0o700 != 0o700:
                            os.close(_open_dir_at(sub, child))  # a directory moves only when writable
                        os.rename(sub, f".rm-{serial}", src_dir_fd=child, dst_dir_fd=top)
                        progress = True
                    except OSError:
                        pass
            except OSError:
                pass
            finally:
                os.close(child)
            try:
                os.rmdir(name, dir_fd=top)
            except OSError:
                pass
        if not progress:
            return


def _remove_tree(path: Path, deadline_s: float = REMOVE_DEADLINE_S) -> bool:
    """Delete ``path`` and everything below it; ``True`` when it is gone. Never raises."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    try:
        if not stat_mod.S_ISDIR(st.st_mode):
            os.unlink(path)
            return True
        top = _open_dir_at(path, None)
        try:
            _empty_dir(top, time.monotonic() + deadline_s)
        finally:
            os.close(top)
        os.rmdir(path)
        return True
    except FileNotFoundError:
        return True
    except Exception:  # noqa: BLE001 - a leftover is swept later; it must never fail a stage
        log.warning("could not delete %s", path, exc_info=True)
        return False


def _sweep_stale(base: Path) -> None:
    now = time.time()
    deadline = time.monotonic() + SWEEP_DEADLINE_S
    try:
        entries = list(os.scandir(base))
    except OSError:
        return
    for entry in entries:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return  # the rest is swept by the next run
        try:
            if now - entry.stat(follow_symlinks=False).st_mtime > STALE_AFTER_S:
                _remove_tree(Path(entry.path), remaining)
        except Exception:  # noqa: BLE001 - one bad leftover must not stop this run
            log.warning("could not sweep %s", entry.path, exc_info=True)


# --------------------------------------------------------------------------- the scratch home


@dataclass
class SandboxHome:
    """One sandboxed run's scratch dir; :meth:`close` copies back what may persist and deletes it."""

    root: Path
    env: dict[str, str]
    provider: str
    profile: _Profile | None = None
    state_src: Path | None = None  # the real CLI state dir (None: there was none)
    state_copy: Path | None = None
    resume_id: str = ""
    login_seed: dict[str, bytes | None] = field(default_factory=dict)
    login_synced: dict[str, bytes | None] = field(default_factory=dict)  # same on both sides
    session_seed: dict[str, str] = field(default_factory=dict)  # rel -> sha256 as copied in
    closed: bool = False
    _copy_fd: int | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)
    _notes: list[str] = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------ lifecycle

    def close(self, session_id: str = "") -> list[str]:
        """Sync the login one last time, copy this run's transcript back, delete the scratch dir.

        ``session_id`` is the session the CLI reported in this run ("" if none): only its new
        transcript (and the resumed one) may come back. Never raises; returns notes.
        """
        if self.closed:
            return []
        self.closed = True
        try:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(SYNC_JOIN_S)
            if self.profile is not None and self.state_src is not None and self._copy_fd is not None:
                self._sync_logins(final=True)
                with self._lock:
                    self._copy_back_sessions(session_id)
        except Exception as exc:  # noqa: BLE001 - never leave the scratch dir behind
            log.exception("copy-back from the read-only sandbox failed")
            self._note(f"copy-back failed: {exc}")
        finally:
            held = self._lock.acquire(timeout=SYNC_JOIN_S)
            try:
                if self._copy_fd is not None:
                    os.close(self._copy_fd)
                    self._copy_fd = None
            finally:
                if held:
                    self._lock.release()
            if not _remove_tree(self.root):
                self._note(f"could not delete {self.root}; it is swept later")
        return list(self._notes)

    def _note(self, text: str) -> None:
        if text not in self._notes:
            self._notes.append(text)

    def _start_sync(self) -> None:
        if self.profile is None or self.state_src is None or self._copy_fd is None or not self.profile.logins:
            return
        self._thread = threading.Thread(target=self._sync_loop, name="ro-sandbox-login-sync", daemon=True)
        self._thread.start()

    def _sync_loop(self) -> None:
        while not self._stop.wait(LOGIN_SYNC_INTERVAL_S):
            try:
                self._sync_logins(final=False)
            except Exception:  # noqa: BLE001 - the next round or close() tries again
                log.warning("login sync for %s failed", self.root, exc_info=True)

    # ------------------------------------------------------------------ the login

    def _sync_logins(self, *, final: bool) -> None:
        """One round of the two-way login sync between the run's copy and the real state dir."""
        if not self._lock.acquire(timeout=SYNC_JOIN_S):
            self._note("login sync is stuck; the refreshed login may not be saved")
            return
        try:
            if self.profile is None or self.state_src is None or self._copy_fd is None:
                return
            for rel in self.profile.logins:
                self._sync_login(rel, final)
        finally:
            self._lock.release()

    def _sync_login(self, rel: str, final: bool) -> None:
        assert self.profile is not None and self.state_src is not None
        profile, real = self.profile, self.state_src / rel
        base = self.login_synced.get(rel)
        lock = self.state_src / profile.login_lock if profile.login_lock else None
        with _flock(lock, FINAL_LOCK_WAIT_S if final else REAL_LOCK_WAIT_S) as locked:
            if lock is not None and not locked and not final:
                return  # a CLI is committing a refresh right now: next round
            ours = self._read_copy(rel)
            theirs = _read_regular(real, MAX_LOGIN_BYTES)
            ours_new = ours is not None and ours != base
            if ours_new:
                problem = self._login_problem(ours, base)
                if problem:
                    if final:  # a sync round may catch a file half written; only the end counts
                        self._note(f"{rel} written by the sandboxed run {problem}; not kept")
                    ours_new = False
            theirs_new = theirs != base
            if not ours_new and not theirs_new:
                return
            if ours_new and theirs_new:
                if theirs is None:
                    self._note(f"{rel} was removed elsewhere during the run; the run's login is not saved")
                    return
                if ours == theirs:
                    self.login_synced[rel] = ours
                    return
                if not self._ours_wins(ours, theirs):
                    self._note(f"{rel} changed elsewhere during the run; kept that login")
                    self._push_into_run(rel, theirs, ours, final)
                    return
            if ours_new:
                assert ours is not None
                if real.is_symlink() or not real.parent.is_dir():
                    self._note(f"{rel} in {self.state_src} is a link or has no directory; refreshed login not saved")
                    return
                try:
                    _atomic_write(real, ours, 0o600)
                except OSError as exc:
                    self._note(f"could not save the refreshed {rel}: {exc}")
                    return
                self.login_synced[rel] = ours
            else:
                self._push_into_run(rel, theirs, ours, final)

    def _login_problem(self, ours: bytes, base: bytes | None) -> str:
        assert self.profile is not None
        profile = self.profile
        if not profile.login_ok(ours):
            return "is not a valid login"
        if base is None:
            return "is a login the run did not start with"
        mine, start = profile.login_account(ours), profile.login_account(base)
        if mine and start and mine != start:
            return "is for another account"
        ours_t, base_t = profile.login_time(ours), profile.login_time(base)
        if ours_t is not None and base_t is not None and ours_t < base_t:
            return "is older than the login the run started with"
        return ""

    def _ours_wins(self, ours: bytes, theirs: bytes) -> bool:
        """Both sides changed: does the run's login replace the one written elsewhere?"""
        assert self.profile is not None
        profile = self.profile
        if not profile.login_ok(theirs):
            return True
        mine, other = profile.login_account(ours), profile.login_account(theirs)
        if mine and other and mine != other:
            return False  # a re-login to another account always wins
        ours_t, theirs_t = profile.login_time(ours), profile.login_time(theirs)
        return ours_t is not None and theirs_t is not None and ours_t > theirs_t

    def _push_into_run(self, rel: str, theirs: bytes | None, seen: bytes | None, final: bool) -> None:
        """The real login changed (a refresh elsewhere or a re-login): hand it to the running CLI."""
        assert self.profile is not None
        if final or theirs is None or not self.profile.login_ok(theirs):
            return  # nothing runs any more / nothing usable to hand over
        if self._write_copy(rel, theirs, expect=seen):
            self.login_synced[rel] = theirs

    def _read_copy(self, rel: str) -> bytes | None:
        if self._copy_fd is None:
            return None
        try:
            parent, name = _open_parent(self._copy_fd, rel)
        except OSError:
            return None
        try:
            return _read_regular(name, MAX_LOGIN_BYTES, dir_fd=parent)
        finally:
            os.close(parent)

    def _write_copy(self, rel: str, data: bytes, *, expect: bytes | None) -> bool:
        """Replace the run's login with ``data`` unless the CLI changed it since it read ``expect``."""
        assert self.profile is not None and self._copy_fd is not None
        try:
            parent, name = _open_parent(self._copy_fd, rel)
        except OSError:
            return False
        try:
            lock = self.profile.login_lock
            with _flock(lock or None, COPY_LOCK_WAIT_S, dir_fd=self._copy_fd) as locked:
                if lock and not locked:
                    return False
                if _read_regular(name, MAX_LOGIN_BYTES, dir_fd=parent) != expect:
                    return False  # the CLI saved a refresh meanwhile: the next round sorts it out
                _atomic_write_at(parent, name, data, 0o600)
                return True
        except OSError:
            return False
        finally:
            os.close(parent)

    # ------------------------------------------------------------------ the transcript

    def _copy_back_sessions(self, session_id: str) -> None:
        profile = self.profile
        if profile is None or self.state_src is None or self._copy_fd is None or not profile.sessions:
            return
        try:
            sessions_fd = os.open(profile.sessions, _DIR_FLAGS, dir_fd=self._copy_fd)
        except OSError:
            return
        dst_root = self.state_src / profile.sessions
        ids = [sid for sid in dict.fromkeys((session_id, self.resume_id)) if sid and _SESSION_ID_RE.fullmatch(sid)]
        names = {
            sid: re.compile(profile.session_file.replace("{sid}", re.escape(sid)))
            for sid in ids if profile.session_file
        }
        dir_re = re.compile(profile.session_dir) if profile.session_dir else None
        held_elsewhere: dict[str, bool] = {}
        copied = total = 0
        try:
            with contextlib.closing(_walk_files(sessions_fd, MAX_SESSION_DEPTH)) as files:
                for parts, parent in files:
                    rel = "/".join(parts)
                    seed = self.session_seed.get(rel)
                    sid = ""
                    if seed is None:
                        sid = next((s for s, pattern in names.items() if pattern.fullmatch(parts[-1])), "")
                        if not sid or (dir_re is not None and not all(dir_re.fullmatch(p) for p in parts[:-1])):
                            continue  # not this run's transcript
                    data = _read_regular(parts[-1], MAX_SESSION_BYTES, dir_fd=parent)
                    if data is None or (seed is not None and _digest(data) == seed):
                        continue
                    target = dst_root.joinpath(*parts)
                    if seed is not None:
                        current = _read_regular(target, MAX_SESSION_BYTES)
                        if current is not None and _digest(current) != seed:
                            self._note(f"session file {rel} changed elsewhere during the run; kept that one")
                            continue
                    else:
                        if sid != self.resume_id:
                            if sid not in held_elsewhere:
                                held_elsewhere[sid] = _find_session_file(dst_root, sid) is not None
                            if held_elsewhere[sid]:
                                self._note(f"session {sid} already has a transcript in {dst_root}; {rel} not kept")
                                continue
                        if target.exists() or target.is_symlink():
                            self._note(f"session file {rel} already exists in {dst_root}; not overwritten")
                            continue
                    if copied >= MAX_SESSION_FILES or total + len(data) > MAX_SESSION_TOTAL_BYTES:
                        self._note("too many or too large session files; the rest were not kept")
                        return
                    try:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if not target.parent.resolve().is_relative_to(dst_root.resolve()) or target.is_symlink():
                            self._note(f"session file {rel} would leave {dst_root}; not kept")
                            continue
                        _atomic_write(target, data, 0o600)
                        copied += 1
                        total += len(data)
                    except OSError as exc:
                        self._note(f"could not keep session file {rel}: {exc}")
        finally:
            os.close(sessions_fd)


def scratch_base(state_dir: str | Path) -> Path:
    return Path(state_dir) / SCRATCH_DIR_NAME


def prepare(base: Path, provider: str, env: Mapping[str, str], *, resume_id: str = "") -> SandboxHome:
    """Create a run's scratch dir under ``base`` and the environment its CLI runs with.

    ``env`` is the CLI's normal environment (its ``HOME``, ``CODEX_HOME``... name the real
    directories the copies are made from). The login sync starts right away; call
    :meth:`SandboxHome.close` when the run ends. Raises when the scratch dir cannot be made.
    """
    base.mkdir(parents=True, exist_ok=True)
    _sweep_stale(base)
    provider_norm = provider.strip().lower()
    root = Path(tempfile.mkdtemp(prefix=f"{provider_norm or 'cli'}-", dir=str(base)))
    try:
        sb = _prepare_in(root, provider_norm, env, resume_id)
    except BaseException:
        _remove_tree(root)
        raise
    sb._start_sync()
    return sb


def _prepare_in(root: Path, provider: str, env: Mapping[str, str], resume_id: str) -> SandboxHome:
    real_home = str(env.get("HOME") or os.path.expanduser("~"))
    home, tmp, run = root / "home", root / "tmp", root / "run"
    for path in (home, tmp, run):
        path.mkdir(mode=0o700)
    new_env = dict(env)
    new_env["HOME"] = str(home)
    new_env["TMPDIR"] = str(tmp)
    for key in ("TMP", "TEMP", "TEMPDIR"):
        if key in new_env:
            new_env[key] = str(tmp)
    new_env["XDG_CONFIG_HOME"] = str(home / ".config")
    new_env["XDG_CACHE_HOME"] = str(home / ".cache")
    new_env["XDG_DATA_HOME"] = str(home / ".local" / "share")
    new_env["XDG_STATE_HOME"] = str(home / ".local" / "state")
    new_env["XDG_RUNTIME_DIR"] = str(run)
    sb = SandboxHome(root=root, env=new_env, provider=provider, resume_id=resume_id)

    profile = _PROFILES.get(provider)
    if profile is None:
        return sb
    configured = str(env.get(profile.env_var, "") or "") if profile.env_var else ""
    if profile.env_var:
        src = Path(configured) if configured else Path(real_home) / profile.default_rel
        copy = root / profile.copy_name
        new_env[profile.env_var] = str(copy)
    else:
        src, copy = Path(real_home), home
    sb.profile, sb.state_copy = profile, copy
    if not src.is_absolute() or not src.is_dir():
        copy.mkdir(mode=0o700, exist_ok=True)
        return sb  # no real state dir: nothing to copy in, nothing to copy back
    sb.state_src = src
    _copy_tree(src, copy, profile)
    if profile.env_var and not configured:
        for name in profile.home_files:
            data = _read_regular(Path(real_home) / name, MAX_SESSION_BYTES)
            if data is not None:
                _atomic_write(copy / name, data, 0o600)
    if profile.sessions:
        found = _find_session_file(src / profile.sessions, resume_id)
        if found is not None:
            rel = found.relative_to(src / profile.sessions)
            data = _read_regular(found, MAX_SESSION_BYTES)
            if data is not None and _safe_rel_parts(rel):
                target = copy / profile.sessions / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write(target, data, 0o600)
                sb.session_seed[rel.as_posix()] = _digest(data)
    for rel in profile.logins:
        if (copy / rel).is_symlink():
            # The CLI must be able to rewrite its login inside the sandbox: a link pointing
            # back at the real file would be write-blocked, so the copy holds its content.
            (copy / rel).unlink()
            try:
                data = (src / rel).read_bytes() if (src / rel).stat().st_size <= MAX_LOGIN_BYTES else None
            except OSError:
                data = None
            if data is not None:
                _atomic_write(copy / rel, data, 0o600)
        sb.login_seed[rel] = _read_regular(copy / rel, MAX_LOGIN_BYTES)
    sb.login_synced = dict(sb.login_seed)
    # Everything later in the copy is reached through this handle, never by path: the run may
    # rename its copy away and leave a link to somewhere else in its place.
    sb._copy_fd = os.open(copy, _DIR_FLAGS)
    return sb


__all__ = ["SCRATCH_DIR_NAME", "SandboxHome", "prepare", "scratch_base"]
