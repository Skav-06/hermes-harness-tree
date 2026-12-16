"""Thread-safe multi-account credential pool and isolated CLI environment builder."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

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

_SLOT_FIELD_NAMES: frozenset[str] = frozenset()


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


_SLOT_FIELD_NAMES = frozenset(f.name for f in fields(AccountSlot))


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


class AccountPool:
    """Persistent, thread-safe pool of provider CLI credential slots."""

    def __init__(
        self,
        state_path: Path,
        auth_root: Path | None = None,
        cliproxy_url: str = "",
        cliproxy_api_key: str = "",
    ) -> None:
        self.state_path: Path = Path(state_path)
        self.auth_root: Path | None = Path(auth_root) if auth_root is not None else None
        self.cliproxy_url: str = cliproxy_url.strip()
        self.cliproxy_api_key: str = cliproxy_api_key
        self._lock = threading.RLock()
        self._slots: dict[tuple[str, str], AccountSlot] = {}
        self._load_locked()

    def _load_locked(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            raw_text = self.state_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except (OSError, json.JSONDecodeError):
            return

        entries: list[dict[str, Any]] = []
        if isinstance(parsed, dict) and isinstance(parsed.get("slots"), list):
            entries = [item for item in parsed["slots"] if isinstance(item, dict)]
        elif isinstance(parsed, list):
            entries = [item for item in parsed if isinstance(item, dict)]

        for item in entries:
            slot_id = str(item.get("id") or "").strip()
            provider = str(item.get("provider") or "").strip().lower()
            if not slot_id or not provider:
                continue
            filtered = {k: v for k, v in item.items() if k in _SLOT_FIELD_NAMES}
            filtered["id"] = slot_id
            filtered["provider"] = provider
            try:
                slot = AccountSlot(**filtered)
            except TypeError:
                continue
            self._slots[(provider, slot_id)] = slot

    def _save_locked(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(
            self._slots.values(),
            key=lambda s: (s.provider, s.reserve, s.priority, s.id),
        )
        payload = {
            "version": 1,
            "slots": [asdict(slot) for slot in ordered],
        }
        encoded = (json.dumps(payload, indent=2) + "\n").encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.state_path.name}.",
            suffix=".tmp",
            dir=str(self.state_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            try:
                os.fchmod(fd, 0o600)
            except AttributeError:
                os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, self.state_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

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

    def list_slots(self, provider: str | None = None) -> list[dict[str, Any]]:
        """Return serialized account slots with secrets masked as ``***``."""
        provider_norm = provider.strip().lower() if provider is not None else None
        with self._lock:
            slots = [
                slot
                for slot in self._slots.values()
                if provider_norm is None or slot.provider == provider_norm
            ]
            slots.sort(key=lambda s: (s.provider, s.reserve, s.priority, s.turns_used, s.id))
            return [self._masked_dict(slot) for slot in slots]

    def add_slot(
        self,
        provider: str,
        slot_id: str,
        *,
        label: str = "",
        home_dir: str = "",
        proxy_url: str = "",
        api_base_url: str = "",
        api_key: str = "",
        priority: int = 10,
        reserve: bool = False,
    ) -> AccountSlot:
        """Register or replace an account slot, creating an isolated home_dir when omitted."""
        provider_norm = _validate_identifier(provider, "provider").lower()
        slot_id_norm = _validate_identifier(slot_id, "slot_id")

        resolved_home = home_dir.strip()
        if not resolved_home and self.auth_root is not None:
            slot_home = self.auth_root / provider_norm / slot_id_norm
            slot_home.mkdir(parents=True, exist_ok=True)
            os.chmod(slot_home, 0o700)
            resolved_home = str(slot_home)

        slot = AccountSlot(
            id=slot_id_norm,
            provider=provider_norm,
            label=label,
            home_dir=resolved_home,
            proxy_url=proxy_url.strip(),
            api_base_url=api_base_url.strip(),
            api_key=api_key,
            priority=int(priority),
            reserve=bool(reserve),
        )

        with self._lock:
            self._slots[(provider_norm, slot_id_norm)] = slot
            self._save_locked()
            return replace(slot)

    def select_slot(
        self,
        provider: str,
        *,
        allow_reserve: bool = False,
        exclude_ids: set[str] | None = None,
    ) -> AccountSlot | None:
        """Select the highest-priority unbenched slot for ``provider``."""
        provider_norm = provider.strip().lower()
        excluded = exclude_ids or set()
        now = time.time()

        with self._lock:
            eligible = [
                slot
                for slot in self._slots.values()
                if slot.provider == provider_norm
                and slot.id not in excluded
                and slot.benched_until <= now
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
    ) -> bool:
        """Temporarily bench a slot after a quota/rate-limit error."""
        key = (provider.strip().lower(), slot_id.strip())
        with self._lock:
            slot = self._slots.get(key)
            if slot is None:
                return False
            slot.benched_until = time.time() + max(0.0, float(cooldown_s))
            slot.last_error = str(reason)
            self._save_locked()
            return True

    def unbench_slot(self, provider: str, slot_id: str) -> bool:
        """Immediately return a benched slot to active rotation."""
        key = (provider.strip().lower(), slot_id.strip())
        with self._lock:
            slot = self._slots.get(key)
            if slot is None:
                return False
            slot.benched_until = 0.0
            slot.last_error = ""
            self._save_locked()
            return True

    def switch_preferred(self, provider: str, slot_id: str) -> bool:
        """Promote ``slot_id`` below the current minimum priority and clear its bench."""
        provider_norm = provider.strip().lower()
        key = (provider_norm, slot_id.strip())
        with self._lock:
            target = self._slots.get(key)
            if target is None:
                return False
            min_priority = min(
                s.priority for s in self._slots.values() if s.provider == provider_norm
            )
            target.priority = min_priority - 1
            target.benched_until = 0.0
            target.last_error = ""
            self._save_locked()
            return True

    def record_turn(self, provider: str, slot_id: str) -> None:
        """Increment the completed turn counter for a slot and persist."""
        key = (provider.strip().lower(), slot_id.strip())
        with self._lock:
            slot = self._slots.get(key)
            if slot is None:
                return
            slot.turns_used += 1
            self._save_locked()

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
            if key.upper().startswith("HERMES_"):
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
    "AccountSlot",
    "AccountPool",
]
