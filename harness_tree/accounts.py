"""Multi-account credential pool and isolated CLI environment builder.

``accounts.json`` is the single source of truth. The server and every
``python -m harness_tree accounts ...`` run (and helper scripts) share it safely:

* Reads reload the file whenever its (inode, mtime, size) changed, so a change made
  by another process shows up on the next call instead of being overwritten.
* Every change is a read-modify-write on the newest file, done under an exclusive
  ``fcntl`` lock on ``accounts.json.lock`` and written atomically (fsync + rename +
  directory fsync). A bench, unbench, switch or add made from the CLI while the
  server runs therefore sticks.
* A file that is not valid JSON is moved aside as ``accounts.json.corrupt-<time>``.
  A process that already had a good copy writes it back; one that has none refuses
  to hand out slots (``AccountStateError``) instead of running with an empty pool.

Slot status is computed from the slot's own login files, so a slot without a
login is reported as ``no-credentials`` (never ``ready``) and, when the pool is
built with ``require_credentials=True`` (the server and CLI do this), never selected.
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit, urlunsplit

try:  # POSIX only; without it the pool still works, just without cross-process locking.
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_PROVIDER_ENV_KEYS: dict[str, frozenset[str]] = {
    "codex": frozenset(
        {
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_ORG_ID",
            "OPENAI_ORGANIZATION",
            "OPENAI_PROJECT",
            "CODEX_API_KEY",
            "CODEX_HOME",
        }
    ),
    "claude": frozenset(
        {
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
            "CLAUDE_API_KEY",
            "CLAUDE_CONFIG_DIR",
            "CLAUDE_CODE_OAUTH_TOKEN",
        }
    ),
    "agy": frozenset(
        {
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "GOOGLE_GENAI_API_KEY",
        }
    ),
}

_OTHER_PROVIDER_ENV_KEYS: frozenset[str] = frozenset(
    {
        "OPENROUTER_API_KEY",
        "XAI_API_KEY",
        "GROQ_API_KEY",
        "MISTRAL_API_KEY",
        "DEEPSEEK_API_KEY",
        "TOGETHER_API_KEY",
        "COHERE_API_KEY",
        "PERPLEXITY_API_KEY",
        "FIREWORKS_API_KEY",
        "CEREBRAS_API_KEY",
        "HUGGINGFACE_API_KEY",
        "HF_TOKEN",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AWS_BEDROCK_API_KEY",
        "CLAUDECODE",
    }
)

_ALL_PROVIDER_ENV_KEYS: frozenset[str] = _OTHER_PROVIDER_ENV_KEYS.union(
    *_PROVIDER_ENV_KEYS.values()
)

# Login files each CLI keeps inside a slot home (paths relative to home_dir).
# claude: `claude setup-token` token saved as .oauth-token, or `claude auth login` -> .credentials.json
# codex : CODEX_HOME/auth.json
# agy   : HOME/.gemini/... (file-based OAuth store used on headless Linux)
CREDENTIAL_FILES: dict[str, tuple[str, ...]] = {
    "claude": (".oauth-token", ".credentials.json"),
    "codex": ("auth.json",),
    "agy": (
        ".gemini/jetski-standalone-oauth-token",
        ".gemini/antigravity-cli/antigravity-oauth-token-unified",
    ),
}

# Short backoffs for errors that say nothing about the account itself.
OVERLOAD_COOLDOWN_S = 60.0
RATE_COOLDOWN_S = 300.0
# A rejected login keeps its slot out of rotation until the login files change, but is
# retried once per this period in case the rejection was a fluke (e.g. a flaky MCP auth
# message on stderr).
AUTH_RETRY_S = 6 * 3600.0
LOCK_TIMEOUT_S = 10.0
_MAX_CRED_FILE_BYTES = 1024 * 1024

_QUOTA_LONG_RE = re.compile(
    r"usage limit|quota|weekly limit|5-hour limit|session limit|limit reached"
    r"|hit your (?:weekly |session )?limit|credit balance|insufficient (?:credits?|quota|balance|funds)"
    r"|resource[_ ]exhausted|billing|exceeded your",
    re.IGNORECASE,
)
_OVERLOAD_RE = re.compile(
    r"overloaded|(?<!\d)529(?!\d)|(?<!\d)503(?!\d)|service unavailable|server is busy"
    r"|temporarily unavailable|at capacity|high demand",
    re.IGNORECASE,
)
_RATE_RE = re.compile(r"(?<!\d)429(?!\d)|too many requests|rate[ _-]?limit", re.IGNORECASE)
_AUTH_RE = re.compile(
    r"(?<!\d)401(?!\d)|invalid_grant|refresh token|sign in again|log ?in again|not logged in"
    r"|token (?:has )?expired|expired token|authentication|unauthori[sz]ed|invalid[ _]api[ _]key"
    r"|please run /login|oauth token",
    re.IGNORECASE,
)

BENCH_KINDS: frozenset[str] = frozenset({"quota", "rate", "overload", "auth", "manual", "other"})


class AccountStateError(ValueError):
    """accounts.json cannot be used safely (unreadable, quarantined, or locked too long)."""


@dataclass
class AccountSlot:
    """Single isolated credential slot for a provider CLI."""

    id: str
    provider: str
    label: str = ""
    home_dir: str = ""
    proxy_url: str = ""
    api_base_url: str = ""
    api_key: str = ""
    priority: int = 10
    reserve: bool = False
    benched_until: float = 0.0
    last_error: str = ""
    turns_used: int = 0
    # Why the slot was last benched: quota | rate | overload | auth | manual | other.
    bench_kind: str = ""
    # Fingerprint of the login files that were rejected. While the files are unchanged
    # the slot stays out of rotation; a fresh login (files change) or unbench clears it.
    auth_failed_cred: str = ""
    auth_failed_at: float = 0.0


_SLOT_FIELD_NAMES: frozenset[str] = frozenset(f.name for f in fields(AccountSlot))
_STR_FIELDS = ("label", "home_dir", "proxy_url", "api_base_url", "api_key", "last_error", "bench_kind", "auth_failed_cred")


@dataclass(frozen=True)
class CredentialState:
    """What a slot's local login files say. Never carries secret values."""

    ok: bool
    state: str  # ok | missing | expired | unreadable | unchecked
    source: str = ""
    detail: str = ""
    fingerprint: str = ""
    expires_at: float = 0.0


def _mask_url_credentials(url: str) -> str:
    """Redact any userinfo credentials embedded in a URL as ``***``."""
    if not url:
        return ""
    if "://" in url:
        parsed = urlsplit(url)
        if "@" not in parsed.netloc:
            return url
        _, hostport = parsed.netloc.rsplit("@", 1)
        return urlunsplit(
            (parsed.scheme, f"***@{hostport}", parsed.path, parsed.query, parsed.fragment)
        )
    if "@" in url:
        _, hostport = url.rsplit("@", 1)
        return f"***@{hostport}"
    return url


def _validate_identifier(value: str, name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must be non-empty")
    if "/" in cleaned or "\\" in cleaned or cleaned in (".", "..") or ".." in cleaned:
        raise ValueError(f"{name} contains invalid path characters: {value!r}")
    return cleaned


def format_duration(seconds: float) -> str:
    """Compact human duration: 45s, 12m, 3h05m, 2d4h, 364d."""
    secs = int(max(0, seconds))
    if secs < 60:
        return f"{secs}s"
    if secs < 3600:
        return f"{secs // 60}m"
    if secs < 86400:
        hours, rem = divmod(secs, 3600)
        return f"{hours}h{rem // 60:02d}m"
    days, rem = divmod(secs, 86400)
    return f"{days}d{rem // 3600}h" if days < 30 else f"{days}d"


def format_utc(epoch: float) -> str:
    try:
        return datetime.fromtimestamp(float(epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ")
    except (OverflowError, OSError, ValueError):
        return "?"


def classify_bench_reason(reason: str) -> str:
    """Classify a bench reason: quota | overload | rate | auth | other."""
    text = str(reason or "")
    if not text.strip():
        return "other"
    if _QUOTA_LONG_RE.search(text):
        return "quota"
    if _OVERLOAD_RE.search(text):
        return "overload"
    if _RATE_RE.search(text):
        return "rate"
    if _AUTH_RE.search(text):
        return "auth"
    try:  # keep in step with the runner's own auth detection
        from .projectors import is_auth_error

        if is_auth_error(text):
            return "auth"
    except Exception:  # pragma: no cover - defensive
        pass
    return "other"


# ------------------------------------------------------------------ credentials


def _file_fingerprint(paths: list[Path]) -> str:
    parts: list[str] = []
    for path in paths:
        try:
            st = path.stat()
        except OSError:
            continue
        parts.append(f"{path.name}:{st.st_ino}:{st.st_mtime_ns}:{st.st_size}")
    return ";".join(parts)


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _read_json_file(path: Path, *, retry: bool = True) -> tuple[Any, str]:
    """Return (parsed, "") or (None, error). Never includes file content in the error."""
    try:
        if path.stat().st_size > _MAX_CRED_FILE_BYTES:
            return None, "file too large"
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, exc.strerror or type(exc).__name__
    except UnicodeDecodeError:
        return None, "not UTF-8"
    try:
        return json.loads(raw), ""
    except json.JSONDecodeError as exc:
        if retry:  # the CLI may be rewriting it right now (token refresh)
            time.sleep(0.05)
            return _read_json_file(path, retry=False)
        return None, f"not JSON (line {exc.lineno})"


def _epoch_seconds(value: Any) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if num <= 0:
        return 0.0
    return num / 1000.0 if num > 1e11 else num  # Claude stores milliseconds


def _inspect_claude(home: Path, now: float) -> CredentialState:
    token_path = home / ".oauth-token"
    if _nonempty_file(token_path):
        return CredentialState(
            True, "ok", ".oauth-token", "setup-token login", _file_fingerprint([token_path])
        )
    creds_path = home / ".credentials.json"
    if not creds_path.is_file():
        return CredentialState(False, "missing", "", "no .oauth-token or .credentials.json")
    fingerprint = _file_fingerprint([creds_path])
    data, err = _read_json_file(creds_path)
    if data is None:
        return CredentialState(
            False, "unreadable", ".credentials.json", f".credentials.json {err}", fingerprint
        )
    oauth = data.get("claudeAiOauth") if isinstance(data, dict) else None
    if not isinstance(oauth, dict):
        return CredentialState(
            False, "missing", ".credentials.json", ".credentials.json holds no Claude login", fingerprint
        )
    refresh = str(oauth.get("refreshToken") or "").strip()
    access = str(oauth.get("accessToken") or "").strip()
    access_exp = _epoch_seconds(oauth.get("expiresAt"))
    refresh_exp = _epoch_seconds(oauth.get("refreshTokenExpiresAt"))
    if refresh_exp and refresh_exp <= now:
        return CredentialState(
            False, "expired", ".credentials.json", f"login expired {format_utc(refresh_exp)}",
            fingerprint, refresh_exp,
        )
    if refresh:
        detail = "oauth login"
        if refresh_exp:
            detail += f", expires {format_utc(refresh_exp)} (in {format_duration(refresh_exp - now)})"
        return CredentialState(True, "ok", ".credentials.json", detail, fingerprint, refresh_exp)
    if access:
        if access_exp and access_exp <= now:
            return CredentialState(
                False, "expired", ".credentials.json",
                f"access token expired {format_utc(access_exp)} and there is no refresh token",
                fingerprint, access_exp,
            )
        detail = "access token only (cannot refresh)"
        if access_exp:
            detail += f", expires {format_utc(access_exp)}"
        return CredentialState(True, "ok", ".credentials.json", detail, fingerprint, access_exp)
    return CredentialState(
        False, "missing", ".credentials.json", ".credentials.json holds no token", fingerprint
    )


def _inspect_codex(home: Path, now: float) -> CredentialState:
    auth_path = home / "auth.json"
    if not auth_path.is_file():
        return CredentialState(False, "missing", "", "no auth.json")
    fingerprint = _file_fingerprint([auth_path])
    data, err = _read_json_file(auth_path)
    if not isinstance(data, dict):
        return CredentialState(
            False, "unreadable", "auth.json", f"auth.json {err or 'is not an object'}", fingerprint
        )
    if str(data.get("OPENAI_API_KEY") or "").strip():
        return CredentialState(True, "ok", "auth.json", "API key login", fingerprint)
    tokens = data.get("tokens")
    if isinstance(tokens, dict) and (
        str(tokens.get("refresh_token") or "").strip() or str(tokens.get("access_token") or "").strip()
    ):
        detail = "ChatGPT login"
        last_refresh = str(data.get("last_refresh") or "").strip()
        if last_refresh:
            try:
                refreshed = datetime.fromisoformat(last_refresh.replace("Z", "+00:00")).timestamp()
                detail += f", refreshed {format_duration(now - refreshed)} ago"
            except ValueError:
                pass
        return CredentialState(True, "ok", "auth.json", detail, fingerprint)
    return CredentialState(False, "missing", "auth.json", "auth.json holds no login", fingerprint)


def _inspect_agy(home: Path, now: float) -> CredentialState:
    present: list[Path] = []
    usable = ""
    for rel in CREDENTIAL_FILES["agy"]:
        path = home / rel
        if not _nonempty_file(path):
            continue
        present.append(path)
        if usable:
            continue
        data, _err = _read_json_file(path)
        if data is None:
            usable = rel  # unknown format but non-empty: give it the benefit of the doubt
            continue
        token = data.get("token") if isinstance(data, dict) else None
        token = token if isinstance(token, dict) else data
        if isinstance(token, dict) and (
            str(token.get("refresh_token") or "").strip() or str(token.get("access_token") or "").strip()
        ):
            usable = rel
    fingerprint = _file_fingerprint(present)
    if usable:
        return CredentialState(True, "ok", usable, "oauth login", fingerprint)
    if present:
        return CredentialState(
            False, "unreadable", str(present[0].relative_to(home)), "token file holds no token", fingerprint
        )
    return CredentialState(False, "missing", "", f"no {CREDENTIAL_FILES['agy'][0]}")


def inspect_credentials(
    provider: str,
    home_dir: str,
    *,
    api_key: str = "",
    api_base_url: str = "",
    cliproxy_url: str = "",
    now: float | None = None,
) -> CredentialState:
    """Inspect a slot's local login without contacting the provider."""
    provider_norm = provider.strip().lower()
    when = time.time() if now is None else now
    if provider_norm in ("claude", "codex"):
        if api_key:
            return CredentialState(True, "ok", "api-key", "API key on the slot")
        if api_base_url.strip() or cliproxy_url.strip():
            return CredentialState(True, "ok", "proxy", "authenticated by the API proxy")
    if provider_norm not in CREDENTIAL_FILES:
        return CredentialState(True, "unchecked", "", "provider login not checked")
    if not home_dir.strip():
        return CredentialState(True, "unchecked", "host", "no home_dir: uses the host login")
    home = Path(home_dir)
    if provider_norm == "claude":
        return _inspect_claude(home, when)
    if provider_norm == "codex":
        return _inspect_codex(home, when)
    return _inspect_agy(home, when)


# ------------------------------------------------------------------ state file


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("", "0", "false", "no", "off", "none", "null"):
            return False
    raise ValueError(f"not a boolean: {value!r}")


def _slot_from_entry(item: dict[str, Any]) -> AccountSlot:
    slot_id = str(item.get("id") or "").strip()
    provider = str(item.get("provider") or "").strip().lower()
    if not slot_id or not provider:
        raise ValueError("entry without id/provider")
    kwargs: dict[str, Any] = {"id": slot_id, "provider": provider}
    for name in _STR_FIELDS:
        if name in item and item[name] is not None:
            kwargs[name] = str(item[name])
    if item.get("priority") is not None:
        kwargs["priority"] = int(item["priority"])
    if item.get("reserve") is not None:
        kwargs["reserve"] = _coerce_bool(item["reserve"])
    if item.get("benched_until") is not None:
        kwargs["benched_until"] = float(item["benched_until"])
    if item.get("turns_used") is not None:
        kwargs["turns_used"] = int(item["turns_used"])
    if item.get("auth_failed_at") is not None:
        kwargs["auth_failed_at"] = float(item["auth_failed_at"])
    return AccountSlot(**kwargs)


def _decode_state(data: bytes) -> tuple[dict[tuple[str, str], AccountSlot] | None, str]:
    """Parse accounts.json bytes. Returns (slots, "") or (None, reason)."""
    try:
        parsed = json.loads(data.decode("utf-8")) if data.strip() else None
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"not valid JSON: {exc}"
    if parsed is None:
        return None, "file is empty"
    if isinstance(parsed, dict):
        entries = parsed.get("slots", [])
        if not isinstance(entries, list):
            return None, "'slots' is not a list"
    elif isinstance(parsed, list):
        entries = parsed
    else:
        return None, f"top level is a {type(parsed).__name__}"
    slots: dict[tuple[str, str], AccountSlot] = {}
    for index, item in enumerate(entries):
        if not isinstance(item, dict):
            return None, f"slot #{index + 1} is not an object"
        try:
            slot = _slot_from_entry(item)
        except (TypeError, ValueError) as exc:
            label = item.get("id") or f"#{index + 1}"
            return None, f"slot {label!s}: {exc}"
        slots[(slot.provider, slot.id)] = slot
    return slots, ""


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class AccountPool:
    """Disk-backed, thread- and process-safe pool of provider CLI credential slots."""

    def __init__(
        self,
        state_path: Path,
        auth_root: Path | None = None,
        cliproxy_url: str = "",
        cliproxy_api_key: str = "",
        *,
        require_credentials: bool = False,
        lock_timeout_s: float = LOCK_TIMEOUT_S,
        overload_cooldown_s: float = OVERLOAD_COOLDOWN_S,
        rate_cooldown_s: float = RATE_COOLDOWN_S,
        auth_retry_s: float = AUTH_RETRY_S,
    ) -> None:
        self.state_path: Path = Path(state_path)
        self.lock_path: Path = self.state_path.with_name(self.state_path.name + ".lock")
        self.auth_root: Path | None = Path(auth_root) if auth_root is not None else None
        self.cliproxy_url: str = cliproxy_url.strip()
        self.cliproxy_api_key: str = cliproxy_api_key
        # When True, slots whose login files are missing/expired are never selected.
        self.require_credentials: bool = bool(require_credentials)
        self.lock_timeout_s: float = float(lock_timeout_s)
        self.overload_cooldown_s: float = float(overload_cooldown_s)
        self.rate_cooldown_s: float = float(rate_cooldown_s)
        self.auth_retry_s: float = float(auth_retry_s)
        # Set when accounts.json is unusable and no good copy is known; readers raise it.
        self.load_error: str = ""
        self._lock = threading.RLock()
        self._slots: dict[tuple[str, str], AccountSlot] = {}
        self._sig: tuple[int, int, int] | None = None
        self._sig_known = False
        self._good = False  # holds a state that was read from / written to a valid file
        self._flock_depth = 0
        with self._lock:
            try:
                self._reload_locked()
            except AccountStateError as exc:
                self.load_error = str(exc)
                logger.error("%s", exc)

    # ------------------------------------------------------------ disk sync

    def _read_disk(self) -> tuple[tuple[int, int, int] | None, bytes]:
        try:
            fd = os.open(str(self.state_path), os.O_RDONLY)
        except FileNotFoundError:
            return None, b""
        except OSError as exc:
            raise AccountStateError(f"cannot read {self.state_path}: {exc.strerror or exc}") from exc
        try:
            st = os.fstat(fd)
            chunks: list[bytes] = []
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
        finally:
            os.close(fd)
        return (st.st_ino, st.st_mtime_ns, st.st_size), b"".join(chunks)

    def _quarantined_copies(self) -> list[Path]:
        try:
            return sorted(self.state_path.parent.glob(self.state_path.name + ".corrupt-*"))
        except OSError:
            return []

    def _accept_locked(self, sig: tuple[int, int, int], slots: dict[tuple[str, str], AccountSlot]) -> None:
        changed_elsewhere = self._sig_known and self._good and sig != self._sig
        self._slots = slots
        self._sig = sig
        self._sig_known = True
        self._good = True
        self.load_error = ""
        if changed_elsewhere:
            logger.info(
                "%s changed on disk; reloaded %d slot(s)", self.state_path.name, len(slots)
            )

    def _accept_missing_locked(self) -> None:
        self._slots = {}
        self._sig = None
        self._sig_known = True
        copies = self._quarantined_copies()
        if copies:
            self.load_error = (
                f"{self.state_path.name} is missing and a quarantined copy exists "
                f"({copies[-1].name}). Fix it and move it back, or delete the .corrupt "
                "file(s) to start with an empty pool."
            )
        else:
            self.load_error = ""

    def _sync_locked(self) -> None:
        """Reload accounts.json if another process changed it since we last saw it."""
        if self._sig_known:
            try:
                st = os.stat(self.state_path)
                sig: tuple[int, int, int] | None = (st.st_ino, st.st_mtime_ns, st.st_size)
            except FileNotFoundError:
                sig = None
            except OSError as exc:
                raise AccountStateError(
                    f"cannot read {self.state_path}: {exc.strerror or exc}"
                ) from exc
            if sig == self._sig and (sig is not None or not self.load_error):
                return
        self._reload_locked()

    def _reload_locked(self) -> None:
        sig, data = self._read_disk()
        if sig is None:
            self._accept_missing_locked()
            return
        slots, err = _decode_state(data)
        if slots is None:
            # A writer that does not rename atomically may be mid-write: look once more.
            time.sleep(0.05)
            sig, data = self._read_disk()
            if sig is None:
                self._accept_missing_locked()
                return
            slots, err = _decode_state(data)
        if slots is not None:
            self._accept_locked(sig, slots)
            return
        self._handle_corrupt_locked(err)

    def _handle_corrupt_locked(self, first_error: str) -> None:
        with self._file_lock(required=False):
            sig, data = self._read_disk()
            if sig is None:
                self._accept_missing_locked()
                return
            slots, err = _decode_state(data)
            if slots is not None:  # fixed meanwhile
                self._accept_locked(sig, slots)
                return
            err = err or first_error
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            dest = self.state_path.with_name(f"{self.state_path.name}.corrupt-{stamp}-{os.getpid()}")
            suffix = 1
            while dest.exists():
                dest = self.state_path.with_name(
                    f"{self.state_path.name}.corrupt-{stamp}-{os.getpid()}-{suffix}"
                )
                suffix += 1
            try:
                os.replace(self.state_path, dest)
                _fsync_dir(self.state_path.parent)
            except OSError as exc:
                self._sig = sig
                self._sig_known = True
                if self._good:
                    logger.error(
                        "%s is unreadable (%s) and could not be moved aside (%s); "
                        "keeping the last good copy in memory",
                        self.state_path.name, err, exc,
                    )
                    self.load_error = ""
                else:
                    self._slots = {}
                    self.load_error = (
                        f"{self.state_path.name} is unreadable ({err}) and could not be moved "
                        f"aside ({exc.strerror or exc}). Fix or remove it."
                    )
                    logger.error("%s", self.load_error)
                return
            if self._good:
                logger.error(
                    "%s was unreadable (%s); moved it to %s and wrote back the last good "
                    "copy (%d slot(s))",
                    self.state_path.name, err, dest.name, len(self._slots),
                )
                try:
                    self._write_locked()
                except OSError as exc:
                    logger.error("could not restore %s: %s", self.state_path.name, exc)
                    self._sig = None
                    self._sig_known = True
                self.load_error = ""
            else:
                self._slots = {}
                self._sig = None
                self._sig_known = True
                self.load_error = (
                    f"{self.state_path.name} was unreadable ({err}); it was moved to "
                    f"{dest.name}. Fix it and move it back, or re-add the slots with "
                    "'accounts add'."
                )
                logger.error("%s", self.load_error)

    def _ensure_usable_locked(self) -> None:
        if self.load_error:
            raise AccountStateError(self.load_error)

    # ------------------------------------------------------------ file lock + write

    def _match_dir_owner(self, *, fd: int | None = None, path: Path | None = None) -> None:
        """When run as root (e.g. on the host), keep files owned by the state dir's owner."""
        if not hasattr(os, "geteuid") or os.geteuid() != 0:
            return
        try:
            st = os.stat(self.state_path.parent)
            if fd is not None:
                os.fchown(fd, st.st_uid, st.st_gid)
            elif path is not None:
                os.chown(path, st.st_uid, st.st_gid)
        except OSError:
            pass

    def _open_lock_fd(self, *, required: bool) -> int | None:
        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            existed = self.lock_path.exists()
            fd = os.open(str(self.lock_path), os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            try:  # created by another user: a read-only fd is enough for flock
                return os.open(str(self.lock_path), os.O_RDONLY)
            except OSError:
                pass
            if required:
                raise AccountStateError(
                    f"cannot open {self.lock_path}: {exc.strerror or exc}"
                ) from exc
            logger.warning("cannot open %s (%s); saving without the lock", self.lock_path, exc)
            return None
        if not existed:
            self._match_dir_owner(fd=fd)
        return fd

    def _acquire_flock(self, fd: int, *, required: bool) -> bool:
        deadline = time.monotonic() + max(0.0, self.lock_timeout_s)
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                    if required:
                        raise AccountStateError(f"cannot lock {self.lock_path}: {exc}") from exc
                    logger.warning("cannot lock %s (%s); saving without the lock", self.lock_path, exc)
                    return False
            if time.monotonic() >= deadline:
                message = (
                    f"{self.lock_path.name} has been held by another process for over "
                    f"{self.lock_timeout_s:g}s"
                )
                if required:
                    raise AccountStateError(message + "; try again")
                logger.warning("%s; saving without the lock", message)
                return False
            time.sleep(0.02)

    @contextlib.contextmanager
    def _file_lock(self, *, required: bool) -> Iterator[bool]:
        """Exclusive cross-process lock for a read-modify-write of accounts.json."""
        if self._flock_depth:
            self._flock_depth += 1
            try:
                yield True
            finally:
                self._flock_depth -= 1
            return
        fd = self._open_lock_fd(required=required) if fcntl is not None else None
        locked = False
        try:
            if fd is not None:
                locked = self._acquire_flock(fd, required=required)
            self._flock_depth = 1
            try:
                yield locked
            finally:
                self._flock_depth = 0
        finally:
            if fd is not None:
                if locked:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                os.close(fd)

    def _write_locked(self) -> None:
        parent = self.state_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(
            self._slots.values(),
            key=lambda s: (s.provider, s.reserve, s.priority, s.id),
        )
        payload = {"version": 1, "slots": [asdict(slot) for slot in ordered]}
        encoded = (json.dumps(payload, indent=2) + "\n").encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.state_path.name}.", suffix=".tmp", dir=str(parent)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                if hasattr(os, "fchmod"):
                    os.fchmod(handle.fileno(), 0o600)
                self._match_dir_owner(fd=handle.fileno())
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
                st = os.fstat(handle.fileno())
            os.replace(tmp_path, self.state_path)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        _fsync_dir(parent)
        self._sig = (st.st_ino, st.st_mtime_ns, st.st_size)
        self._sig_known = True
        self._good = True
        self.load_error = ""

    def _save_locked(self) -> None:
        """Write the in-memory state as is (kept for older helper scripts)."""
        with self._lock, self._file_lock(required=False):
            self._write_locked()

    def _mutate(self, op: Callable[[], tuple[Any, bool]], *, strict: bool) -> Any:
        """Apply ``op`` to the newest on-disk state under the file lock and save it.

        ``op`` returns ``(result, changed)``. With ``strict`` a lock or write failure
        raises AccountStateError; otherwise (runtime bookkeeping such as benches and
        turn counts) it is logged and the change stays in memory.
        """
        with self._lock:
            with self._file_lock(required=strict):
                try:
                    self._reload_locked()
                except AccountStateError:
                    if strict:
                        raise
                    logger.exception("could not reload %s before saving", self.state_path)
                result, changed = op()
                if changed:
                    try:
                        self._write_locked()
                    except OSError as exc:
                        if strict:
                            raise AccountStateError(
                                f"could not save {self.state_path}: {exc.strerror or exc}"
                            ) from exc
                        logger.error("could not save %s: %s", self.state_path, exc)
                return result

    # ------------------------------------------------------------ status

    def _credentials(self, slot: AccountSlot, now: float) -> CredentialState:
        return inspect_credentials(
            slot.provider,
            slot.home_dir,
            api_key=slot.api_key,
            api_base_url=slot.api_base_url,
            cliproxy_url=self.cliproxy_url,
            now=now,
        )

    def _status(self, slot: AccountSlot, now: float) -> dict[str, Any]:
        cred = self._credentials(slot, now)
        benched = slot.benched_until > now
        login_failed = self._login_rejected(slot, cred)
        retry_due = login_failed and now - slot.auth_failed_at >= self.auth_retry_s
        if not cred.ok:
            status = {
                "expired": "login-expired",
                "unreadable": "bad-credentials",
            }.get(cred.state, "no-credentials")
        elif login_failed:
            status = "login-failed"
        elif benched:
            status = "benched"
        else:
            status = "ready"
        selectable = (
            not benched
            and (not login_failed or retry_due)
            and (cred.ok or not self.require_credentials)
        )

        login_hint = f"run: accounts login {slot.provider} {slot.id}"
        bench_text = ""
        if benched:
            remaining = slot.benched_until - now
            until = "indefinitely" if remaining > 300 * 86400 else f"until {format_utc(slot.benched_until)}"
            bench_text = f"benched {format_duration(remaining)} ({until})"
            if slot.last_error:
                bench_text += f": {slot.last_error[:160]}"
        if status in ("no-credentials", "login-expired", "bad-credentials"):
            detail = f"{cred.detail} -> {login_hint}"
            if bench_text:
                detail += f"; {bench_text}"
        elif status == "login-failed":
            ago = format_duration(now - slot.auth_failed_at) + " ago" if slot.auth_failed_at else "earlier"
            detail = f"login rejected {ago} ({slot.last_error[:120] or 'auth error'}) -> {login_hint}"
            if retry_due and not benched:
                detail += "; will be retried once"
        elif status == "benched":
            detail = bench_text
        else:
            detail = cred.detail
            if slot.last_error:
                detail += f"; last error: {slot.last_error[:120]}"
        return {
            "status": status,
            "selectable": selectable,
            "status_detail": " ".join(detail.split()),
            "credentials": cred.source,
            "credentials_state": cred.state,
            "credentials_detail": cred.detail,
            "credentials_expire_at": cred.expires_at,
            "bench_remaining_s": int(max(0.0, slot.benched_until - now)) if benched else 0,
        }

    @staticmethod
    def _login_rejected(slot: AccountSlot, cred: CredentialState) -> bool:
        return bool(slot.auth_failed_cred) and slot.auth_failed_cred == cred.fingerprint

    def _selectable(self, slot: AccountSlot, now: float) -> bool:
        if slot.benched_until > now:
            return False
        if not self.require_credentials and not slot.auth_failed_cred:
            return True
        cred = self._credentials(slot, now)
        if self._login_rejected(slot, cred) and now - slot.auth_failed_at < self.auth_retry_s:
            return False
        return cred.ok or not self.require_credentials

    @staticmethod
    def _masked_dict(slot: AccountSlot) -> dict[str, Any]:
        data = asdict(slot)
        if data.get("api_key"):
            data["api_key"] = "***"
        if data.get("proxy_url"):
            data["proxy_url"] = _mask_url_credentials(str(data["proxy_url"]))
        if data.get("api_base_url"):
            data["api_base_url"] = _mask_url_credentials(str(data["api_base_url"]))
        return data

    # ------------------------------------------------------------ public API

    def list_slots(self, provider: str | None = None) -> list[dict[str, Any]]:
        """Serialized slots (secrets masked as ``***``) plus their computed status.

        Extra keys: status (ready | benched | no-credentials | login-expired |
        bad-credentials | login-failed), selectable, status_detail, credentials,
        credentials_state, credentials_detail, credentials_expire_at, bench_remaining_s.
        """
        provider_norm = provider.strip().lower() if provider is not None else None
        with self._lock:
            self._sync_locked()
            self._ensure_usable_locked()
            now = time.time()
            slots = [
                slot
                for slot in self._slots.values()
                if provider_norm is None or slot.provider == provider_norm
            ]
            slots.sort(key=lambda s: (s.provider, s.reserve, s.priority, s.turns_used, s.id))
            out: list[dict[str, Any]] = []
            for slot in slots:
                record = self._masked_dict(slot)
                record.update(self._status(slot, now))
                out.append(record)
            return out

    def get_slot(self, provider: str, slot_id: str) -> AccountSlot | None:
        """Unmasked copy of one slot (for login), regardless of bench or credentials."""
        with self._lock:
            self._sync_locked()
            self._ensure_usable_locked()
            slot = self._slots.get((provider.strip().lower(), slot_id.strip()))
            return replace(slot) if slot is not None else None

    def quarantined_copies(self) -> list[Path]:
        """``accounts.json.corrupt-*`` files left next to the state file."""
        return self._quarantined_copies()

    def add_slot(
        self,
        provider: str,
        slot_id: str,
        *,
        label: str | None = None,
        home_dir: str | None = None,
        proxy_url: str | None = None,
        api_base_url: str | None = None,
        api_key: str | None = None,
        priority: int | None = None,
        reserve: bool | None = None,
    ) -> AccountSlot:
        """Register a slot, or update an existing one in place.

        Arguments left as ``None`` keep the slot's current value (defaults for a new
        slot); an empty ``home_dir`` keeps the current one or creates
        ``<auth_root>/<provider>/<slot_id>``. Re-adding never resets the bench, last
        error or turn count: that takes an explicit unbench.
        """
        provider_norm = _validate_identifier(provider, "provider").lower()
        slot_id_norm = _validate_identifier(slot_id, "slot_id")
        new_priority = int(priority) if priority is not None else None
        home_text = (home_dir or "").strip()

        def op() -> tuple[AccountSlot, bool]:
            key = (provider_norm, slot_id_norm)
            existing = self._slots.get(key)
            slot = replace(existing) if existing is not None else AccountSlot(
                id=slot_id_norm, provider=provider_norm
            )
            if label is not None:
                slot.label = label
            if proxy_url is not None:
                slot.proxy_url = proxy_url.strip()
            if api_base_url is not None:
                slot.api_base_url = api_base_url.strip()
            if api_key is not None:
                slot.api_key = api_key
            if new_priority is not None:
                slot.priority = new_priority
            if reserve is not None:
                slot.reserve = bool(reserve)
            if home_text:
                slot.home_dir = home_text
            elif not slot.home_dir and self.auth_root is not None:
                slot_home = self.auth_root / provider_norm / slot_id_norm
                slot_home.mkdir(parents=True, exist_ok=True)
                os.chmod(slot_home, 0o700)
                self._match_dir_owner(path=slot_home.parent)
                self._match_dir_owner(path=slot_home)
                slot.home_dir = str(slot_home)
            changed = existing is None or slot != existing
            self._slots[key] = slot
            return replace(slot), changed

        result = self._mutate(op, strict=True)
        logger.info("account slot %s/%s registered", provider_norm, slot_id_norm)
        return result

    def remove_slot(self, provider: str, slot_id: str) -> bool:
        """Drop a slot from the pool. Its home directory (login files) is left alone."""
        key = (provider.strip().lower(), slot_id.strip())

        def op() -> tuple[bool, bool]:
            if key not in self._slots:
                return False, False
            del self._slots[key]
            return True, True

        removed = self._mutate(op, strict=True)
        if removed:
            logger.info("account slot %s/%s removed", *key)
        return removed

    def select_slot(
        self,
        provider: str,
        *,
        allow_reserve: bool = False,
        exclude_ids: set[str] | None = None,
    ) -> AccountSlot | None:
        """Select the highest-priority usable slot for ``provider``.

        Usable = not benched, not holding a login that was already rejected, and (when
        ``require_credentials``) with login files present. Passing every other slot id in
        ``exclude_ids`` returns the one remaining slot only if it is usable, which is how
        a resume gets pinned to the account that owns the conversation.
        """
        provider_norm = provider.strip().lower()
        excluded = exclude_ids or set()

        with self._lock:
            self._sync_locked()
            self._ensure_usable_locked()
            now = time.time()
            eligible = [
                slot
                for slot in self._slots.values()
                if slot.provider == provider_norm
                and slot.id not in excluded
                and self._selectable(slot, now)
            ]
            primary = [slot for slot in eligible if not slot.reserve]
            if primary:
                primary.sort(key=lambda s: (s.priority, s.turns_used, s.id))
                return replace(primary[0])

            if allow_reserve:
                reserves = [slot for slot in eligible if slot.reserve]
                if reserves:
                    reserves.sort(key=lambda s: (s.priority, s.turns_used, s.id))
                    return replace(reserves[0])

            return None

    def bench_slot(
        self,
        provider: str,
        slot_id: str,
        reason: str,
        cooldown_s: float = 3600.0,
        *,
        kind: str | None = None,
        strict: bool = False,
    ) -> bool:
        """Take a slot out of rotation for a while.

        ``kind`` (quota | rate | overload | auth | manual | other) defaults to a
        classification of ``reason``. Overload and plain rate limits get short backoffs
        (they say nothing about the account), so a provider incident cannot bench every
        slot for an hour. An auth failure also keeps the slot out until its login files
        change. Automatic benches never shorten a longer bench already in force; a
        ``manual`` bench sets exactly ``cooldown_s``.
        """
        key = (provider.strip().lower(), slot_id.strip())
        kind_norm = (kind or "").strip().lower() or classify_bench_reason(reason)
        if kind_norm not in BENCH_KINDS:
            kind_norm = "other"
        cooldown = max(0.0, float(cooldown_s))
        if kind_norm == "overload":
            cooldown = min(cooldown, self.overload_cooldown_s)
        elif kind_norm == "rate":
            cooldown = min(cooldown, self.rate_cooldown_s)
        reason_text = str(reason)[:500]
        applied: dict[str, float] = {}

        def op() -> tuple[bool, bool]:
            slot = self._slots.get(key)
            if slot is None:
                return False, False
            now = time.time()
            until = now + cooldown
            if kind_norm == "auth":
                fingerprint = self._credentials(slot, now).fingerprint
                if fingerprint:
                    slot.auth_failed_cred = fingerprint
                    slot.auth_failed_at = now
            if kind_norm != "manual" and slot.benched_until > until:
                # A longer bench is already in force; keep it and its reason.
                applied["until"] = slot.benched_until
                return True, kind_norm == "auth"
            slot.benched_until = until
            slot.last_error = reason_text
            slot.bench_kind = kind_norm
            applied["until"] = until
            return True, True

        ok = self._mutate(op, strict=strict)
        if ok:
            logger.warning(
                "benched %s/%s for %s (%s): %s",
                key[0], key[1], format_duration(round(applied.get("until", 0.0) - time.time())),
                kind_norm, reason_text[:200],
            )
        return ok

    def unbench_slot(self, provider: str, slot_id: str) -> bool:
        """Return a slot to rotation now and forget its last error / rejected login."""
        key = (provider.strip().lower(), slot_id.strip())

        def op() -> tuple[bool, bool]:
            slot = self._slots.get(key)
            if slot is None:
                return False, False
            slot.benched_until = 0.0
            slot.last_error = ""
            slot.bench_kind = ""
            slot.auth_failed_cred = ""
            slot.auth_failed_at = 0.0
            return True, True

        ok = self._mutate(op, strict=True)
        if ok:
            logger.info("unbenched %s/%s", *key)
        return ok

    def switch_preferred(self, provider: str, slot_id: str) -> bool:
        """Make ``slot_id`` the provider's first choice and clear its bench."""
        provider_norm = provider.strip().lower()
        key = (provider_norm, slot_id.strip())

        def op() -> tuple[bool, bool]:
            target = self._slots.get(key)
            if target is None:
                return False, False
            others = [
                s.priority for s in self._slots.values() if s.provider == provider_norm and s is not target
            ]
            if others:
                target.priority = min(target.priority, min(others) - 1)
            target.benched_until = 0.0
            target.last_error = ""
            target.bench_kind = ""
            target.auth_failed_cred = ""
            target.auth_failed_at = 0.0
            return True, True

        ok = self._mutate(op, strict=True)
        if ok:
            logger.info("preferred %s slot is now %s", provider_norm, key[1])
        return ok

    def record_turn(self, provider: str, slot_id: str) -> None:
        """Count a completed turn and clear the stale error of a slot that just worked."""
        key = (provider.strip().lower(), slot_id.strip())

        def op() -> tuple[None, bool]:
            slot = self._slots.get(key)
            if slot is None:
                return None, False
            slot.turns_used += 1
            if slot.benched_until <= time.time():
                slot.last_error = ""
                slot.bench_kind = ""
            slot.auth_failed_cred = ""
            slot.auth_failed_at = 0.0
            return None, True

        self._mutate(op, strict=False)

    def build_env(
        self,
        slot: AccountSlot | None,
        provider: str,
        base_env: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Build an isolated subprocess environment for a provider CLI invocation."""
        provider_norm = provider.strip().lower()
        source = dict(os.environ) if base_env is None else dict(base_env)
        host_home = source.get("HOME", "")

        if slot is not None:
            drop_keys = _ALL_PROVIDER_ENV_KEYS
        else:
            own_keys = _PROVIDER_ENV_KEYS.get(provider_norm, frozenset())
            drop_keys = _ALL_PROVIDER_ENV_KEYS - own_keys

        env: dict[str, str] = {}
        for key, value in source.items():
            # HERMES_* and the harness's own settings/secrets (HARNESS_TREE_API_KEY...) never
            # reach an agent CLI: they run commands unsandboxed under the same uid.
            if key.upper().startswith(("HERMES_", "HARNESS_TREE_")):
                continue
            if key in drop_keys:
                continue
            env[key] = value

        if slot is not None and slot.home_dir:
            if provider_norm == "codex":
                env["CODEX_HOME"] = slot.home_dir
            elif provider_norm == "claude":
                env["CLAUDE_CONFIG_DIR"] = slot.home_dir
                # A long-lived token from `claude setup-token` is an independent login:
                # it never rotates, so it cannot log out the same account elsewhere.
                token_file = Path(slot.home_dir) / ".oauth-token"
                try:
                    token = token_file.read_text(encoding="utf-8").strip() if token_file.is_file() else ""
                except OSError:
                    token = ""
                if token:
                    env["CLAUDE_CODE_OAUTH_TOKEN"] = token
            elif provider_norm == "agy":
                env["HOME"] = slot.home_dir
                if not env.get("DBUS_SESSION_BUS_ADDRESS") and not env.get("SSH_CONNECTION"):
                    # Headless Linux / Docker containers lack D-Bus keyring; SSH_CONNECTION tells agy
                    # to store OAuth tokens as files under $HOME/.gemini cleanly.
                    env["SSH_CONNECTION"] = "127.0.0.1 0 127.0.0.1 22"
                if "GIT_CONFIG_GLOBAL" not in env and host_home:
                    host_gitconfig = Path(host_home) / ".gitconfig"
                    slot_gitconfig = Path(slot.home_dir) / ".gitconfig"
                    if host_gitconfig.is_file() and not slot_gitconfig.exists():
                        env["GIT_CONFIG_GLOBAL"] = str(host_gitconfig)

        if slot is not None and slot.proxy_url:
            proxy = slot.proxy_url.strip()
            env["HTTPS_PROXY"] = proxy
            env["HTTP_PROXY"] = proxy
            env["ALL_PROXY"] = proxy
            env["https_proxy"] = proxy
            env["http_proxy"] = proxy
            env["all_proxy"] = proxy
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["no_proxy"] = "127.0.0.1,localhost"

        slot_base = slot.api_base_url.strip() if slot is not None else ""
        slot_key = slot.api_key if slot is not None else ""
        if slot_base:
            effective_base = slot_base
            effective_key = slot_key or (
                self.cliproxy_api_key
                if self.cliproxy_url and slot_base == self.cliproxy_url
                else ""
            )
        elif self.cliproxy_url:
            effective_base = self.cliproxy_url
            effective_key = slot_key or self.cliproxy_api_key
        else:
            effective_base = ""
            effective_key = slot_key

        if provider_norm == "claude":
            if effective_base:
                env["ANTHROPIC_BASE_URL"] = effective_base
            if effective_key:
                env["ANTHROPIC_AUTH_TOKEN"] = effective_key
        elif provider_norm == "codex":
            if effective_base:
                env["OPENAI_BASE_URL"] = effective_base
            if effective_key:
                env["OPENAI_API_KEY"] = effective_key

        return env


__all__ = [
    "AccountPool",
    "AccountSlot",
    "AccountStateError",
    "CREDENTIAL_FILES",
    "CredentialState",
    "classify_bench_reason",
    "format_duration",
    "format_utc",
    "inspect_credentials",
]
