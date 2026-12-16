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
  session being resumed is.

When the run ends only two kinds of files go back to the real state directory, both checked:

* the login file (``auth.json``, ``.credentials.json``, agy's token files) when the run changed
  it (an OAuth refresh may have rotated the refresh token, so dropping it would log the account
  out) and it is a regular file holding a login of the CLI's own shape. If another run changed
  the real file meanwhile, the newer login wins.
* session transcripts: new or changed regular ``*.jsonl`` files under the sessions directory
  (``sessions/`` for codex, ``projects/`` for claude), so the next turn can resume the
  conversation. They are data the CLI reads back as a conversation, never something it runs.

Everything else the run wrote is discarded with the scratch directory: an ``AGENTS.md``,
``config.toml`` (MCP servers, notify commands), ``hooks.json``, rules, skills, plugins, memories
or databases it planted never reach a later run. A session the CLI indexes only in a database
it keeps next to the transcripts may not be found on resume; the runner then restarts the stage
fresh with the full chat context, as for any missing session.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import os
import re
import shutil
import stat as stat_mod
import tempfile
import time
from collections.abc import Callable, Mapping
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
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{5,199}")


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
    sessions: str = ""  # sessions dir relative to the state dir ("" = none come back)
    copy_only: tuple[str, ...] = ()  # copy only these top-level entries (() = all not skipped)
    home_files: tuple[str, ...] = ()  # files from HOME the CLI reads when env_var is unset


_PROFILES: dict[str, _Profile] = {
    "codex": _Profile(
        env_var="CODEX_HOME",
        default_rel=".codex",
        copy_name="codex-home",
        skip=(
            "sessions", "archived_sessions", "log", "logs", "logs_*.sqlite*", "cache", "tmp", ".tmp",
            "generated_images", "shell_snapshots",
        ),
        logins=("auth.json",),
        login_ok=_codex_login_ok,
        login_time=_codex_login_time,
        sessions="sessions",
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
        copy_only=(".gemini",),
    ),
}


# --------------------------------------------------------------------------- file helpers


def _read_regular(path: Path, limit: int) -> bytes | None:
    """Bytes of a regular file (never through a symlink), ``None`` if missing, special or too big."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return None
    try:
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


def _copy_tree(src: Path, dst: Path, rel: str, profile: _Profile) -> None:
    """Copy ``src`` to ``dst`` without following symlinks; special files and skips are left out."""
    dst.mkdir(mode=0o700, exist_ok=True)
    try:
        entries = list(os.scandir(src))
    except OSError:
        return
    for entry in entries:
        child_rel = f"{rel}/{entry.name}" if rel else entry.name
        if not rel and profile.copy_only and entry.name not in profile.copy_only:
            continue
        if any(fnmatch.fnmatchcase(child_rel, pattern) for pattern in profile.skip):
            continue
        target = dst / entry.name
        try:
            if entry.is_symlink():
                os.symlink(os.readlink(entry.path), target)
            elif entry.is_dir(follow_symlinks=False):
                _copy_tree(Path(entry.path), target, child_rel, profile)
            elif entry.is_file(follow_symlinks=False):
                shutil.copy2(entry.path, target, follow_symlinks=False)
        except OSError:
            continue  # unreadable or vanished: the CLI copes as with any missing cache


def _find_session_file(sessions_dir: Path, session_id: str) -> Path | None:
    """The transcript of ``session_id`` (a ``*.jsonl`` whose name holds the id), if any."""
    if not session_id or not _SESSION_ID_RE.fullmatch(session_id) or not sessions_dir.is_dir():
        return None
    for dirpath, _dirnames, filenames in os.walk(sessions_dir):
        for name in filenames:
            if name.endswith(".jsonl") and session_id in name:
                return Path(dirpath) / name
    return None


def _safe_rel_parts(rel: Path) -> bool:
    return bool(rel.parts) and all(part not in ("", ".", "..") and not part.startswith(".") for part in rel.parts)


def _sweep_stale(base: Path) -> None:
    now = time.time()
    try:
        entries = list(base.iterdir())
    except OSError:
        return
    for old in entries:
        try:
            if now - old.lstat().st_mtime > STALE_AFTER_S:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            continue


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
    login_seed: dict[str, bytes | None] = field(default_factory=dict)
    session_seed: dict[str, str] = field(default_factory=dict)  # rel -> sha256 as copied in
    closed: bool = False

    def close(self) -> list[str]:
        """Copy the login and session transcripts back, delete the scratch dir; returns notes."""
        if self.closed:
            return []
        self.closed = True
        notes: list[str] = []
        try:
            if self.profile is not None and self.state_src is not None and self.state_copy is not None:
                notes.extend(self._copy_back_logins())
                notes.extend(self._copy_back_sessions())
        except Exception as exc:  # noqa: BLE001 - never leave the scratch dir behind
            log.exception("copy-back from the read-only sandbox failed")
            notes.append(f"copy-back failed: {exc}")
        finally:
            shutil.rmtree(self.root, ignore_errors=True)
        return notes

    def _copy_back_logins(self) -> list[str]:
        assert self.profile is not None and self.state_src is not None and self.state_copy is not None
        notes: list[str] = []
        for rel in self.profile.logins:
            ours = _read_regular(self.state_copy / rel, MAX_LOGIN_BYTES)
            seed = self.login_seed.get(rel)
            if ours is None or ours == seed:
                continue
            if not self.profile.login_ok(ours):
                notes.append(f"{rel} written by the sandboxed run is not a valid login; not kept")
                continue
            real = self.state_src / rel
            current = _read_regular(real, MAX_LOGIN_BYTES)
            if current != seed and current is not None:
                ours_t, theirs_t = self.profile.login_time(ours), self.profile.login_time(current)
                if ours_t is None or theirs_t is None or ours_t <= theirs_t:
                    notes.append(f"{rel} changed elsewhere during the run; kept that newer login")
                    continue
            if real.is_symlink() or not real.parent.is_dir():
                notes.append(f"{rel} in {self.state_src} is a link or has no directory; refreshed login not saved")
                continue
            try:
                _atomic_write(real, ours, 0o600)
            except OSError as exc:
                notes.append(f"could not save the refreshed {rel}: {exc}")
        return notes

    def _copy_back_sessions(self) -> list[str]:
        assert self.profile is not None and self.state_src is not None and self.state_copy is not None
        if not self.profile.sessions:
            return []
        notes: list[str] = []
        src_root = self.state_copy / self.profile.sessions
        dst_root = self.state_src / self.profile.sessions
        if not src_root.is_dir() or src_root.is_symlink():
            return notes
        copied = total = 0
        for dirpath, dirnames, filenames in os.walk(src_root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for name in filenames:
                path = Path(dirpath) / name
                rel = path.relative_to(src_root)
                if not name.endswith(".jsonl") or not _safe_rel_parts(rel):
                    continue
                data = _read_regular(path, MAX_SESSION_BYTES)
                if data is None or _digest(data) == self.session_seed.get(rel.as_posix()):
                    continue
                if copied >= MAX_SESSION_FILES or total + len(data) > MAX_SESSION_TOTAL_BYTES:
                    notes.append("too many or too large session files; the rest were not kept")
                    return notes
                target = dst_root / rel
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.parent.resolve().is_relative_to(dst_root.resolve()) or target.is_symlink():
                        notes.append(f"session file {rel} would leave {dst_root}; not kept")
                        continue
                    _atomic_write(target, data, 0o600)
                    copied += 1
                    total += len(data)
                except OSError as exc:
                    notes.append(f"could not keep session file {rel}: {exc}")
        return notes


def scratch_base(state_dir: str | Path) -> Path:
    return Path(state_dir) / SCRATCH_DIR_NAME


def prepare(base: Path, provider: str, env: Mapping[str, str], *, resume_id: str = "") -> SandboxHome:
    """Create a run's scratch dir under ``base`` and the environment its CLI runs with.

    ``env`` is the CLI's normal environment (its ``HOME``, ``CODEX_HOME``... name the real
    directories the copies are made from). Raises ``OSError`` when the scratch dir cannot be made.
    """
    base.mkdir(parents=True, exist_ok=True)
    _sweep_stale(base)
    provider_norm = provider.strip().lower()
    root = Path(tempfile.mkdtemp(prefix=f"{provider_norm or 'cli'}-", dir=str(base)))
    try:
        return _prepare_in(root, provider_norm, env, resume_id)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise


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
    sb = SandboxHome(root=root, env=new_env, provider=provider)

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
    _copy_tree(src, copy, "", profile)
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
    return sb


__all__ = ["SCRATCH_DIR_NAME", "SandboxHome", "prepare", "scratch_base"]
