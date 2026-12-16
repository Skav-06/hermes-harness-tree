"""Hermes Agent model-provider plugin for Hermes Harness Tree.

Zero-core-edit integration that registers ``harness-tree`` as a live-streaming
OpenAI-compatible model provider inside Hermes Agent and optionally exposes the
``harness_accounts`` chat tool for inspecting or switching CLI account slots.

Every chat request carries three extra_body fields for the harness:

- ``harness_session_id``: the physical Hermes session id (compression rotates it).
- ``harness_conversation_id``: the logical chat id, stable across compression and resets;
  the harness keys sessions, worktrees and branches on it.
- ``harness_chat_role``: ``"main"`` for the profile's hidden "Bot Chat" (the Javy Dev main
  chat), ``"task"`` for every other chat. Left out when it cannot be read, so the harness
  keeps its legacy behaviour.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://127.0.0.1:8320/v1"
DEFAULT_API_KEY_ENV = "HARNESS_TREE_API_KEY"
DEFAULT_MODEL = "harness-tree"
DEFAULT_AUX_MODEL = "agy-carbon-medium"
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "harness-tree",
    "javy-parallel-tree",
    "javy-deep-tree",
    "codex-plan",
    "codex-exec",
    "agy-neon-xhigh",
    "agy-carbon-medium",
    "agy-carbon-high",
    "claude-opus",
    "claude-fable",
)

try:
    from providers.base import ProviderProfile as _BaseProviderProfile  # type: ignore[import-not-found]
except ImportError:

    @dataclass
    class _BaseProviderProfile:  # type: ignore[no-redef]
        """Minimal stand-in for Hermes ``providers.base.ProviderProfile`` outside Hermes."""

        name: str
        api_mode: str = "chat_completions"
        aliases: tuple[str, ...] = ()
        display_name: str = ""
        description: str = ""
        env_vars: tuple[str, ...] = ()
        base_url: str = ""
        auth_type: str = "api_key"
        supports_health_check: bool = True
        supports_model_listing: bool = True
        fallback_models: tuple[str, ...] = ()
        default_aux_model: str = ""

        def build_extra_body(
            self, *, session_id: str | None = None, **context: Any
        ) -> dict[str, Any]:
            return {}


@dataclass
class HarnessTreeProviderProfile(_BaseProviderProfile):
    """Hermes Agent provider profile for the Harness Tree multi-CLI server."""

    def build_extra_body(
        self, *, session_id: str | None = None, **context: Any
    ) -> dict[str, Any]:
        """Forward the chat identity so Harness Tree keeps CLI thread state per chat.

        Hermes calls this for every chat-completions request with the agent's physical
        ``session_id`` (agent/transports/chat_completions.py:599-603, fed by
        agent/chat_completion_helpers.py:1454). Auxiliary calls (titles, compression) pass
        no session id and get no harness fields.
        """
        del context
        if not session_id:
            return {}
        body: dict[str, Any] = {"harness_session_id": session_id}
        try:
            conversation_id, role = resolve_chat_identity(str(session_id))
        except Exception:  # never let identity lookup break a model call
            logger.debug("harness-tree: chat identity lookup failed", exc_info=True)
            conversation_id, role = None, None
        if conversation_id:
            body["harness_conversation_id"] = conversation_id
        if role in CHAT_ROLES:
            body["harness_chat_role"] = role
        return body


# ---------------------------------------------------------------------------
# Chat identity: logical conversation id and main/task role.
#
# Kept in sync with hermes_plugins/javy-task-router/__init__.py (same rules; the two
# plugins load from separate directories and cannot import each other).
# Only stable Hermes plugin APIs are used (hermes_cli/data/plugin_api.json):
# ``gateway.session_context:get_session_env`` and ``persistence_assembly``.
# ---------------------------------------------------------------------------

#: Bot Mode's canonical chat title (persistence/conversation/sessions.py:137-138). The
#: Javy Dev main chat is the hidden row that holds it.
BOT_CHAT_TITLE = "Bot Chat"
#: Chat-id prefix of a locally created session (persistence/conversation/sessions.py:140-141).
LOCAL_CHAT_PREFIX = "local-"
CHAT_ROLES = ("main", "task")
_ROLE_CACHE_TTL_S = 60.0
_STORE_PATIENCE_S = 2.0
_CACHE_MAX = 4096

_identity_lock = threading.Lock()
# physical session id -> logical conversation id (a physical id never changes conversation)
_conversation_cache: dict[str, str] = {}
# logical conversation id -> (monotonic expiry, role)
_role_cache: dict[str, tuple[float, str]] = {}


def _session_env(name: str) -> str:
    """A session variable of the running turn via the stable ``get_session_env``; '' outside Hermes."""
    try:
        from gateway.session_context import get_session_env  # type: ignore[import-not-found]
    except Exception:
        return ""
    try:
        return str(get_session_env(name, "") or "").strip()
    except Exception:
        return ""


def _bound_chat_id() -> str:
    """The running turn's logical chat id, '' when unknown.

    For a local (CLI/TUI/Desktop) session the gateway binds ``HERMES_SESSION_CHAT_ID`` to the
    logical session id (gateway/run.py:3681-3715 binds ``source.chat_id``;
    gateway/session_local_recovery.py:45-54 builds local sources with that id).
    """
    value = _session_env("HERMES_SESSION_CHAT_ID")
    return value if value.startswith(LOCAL_CHAT_PREFIX) else ""


@contextlib.contextmanager
def _open_store() -> Iterator[Any]:
    """A read-only handle on the profile's session store (apps/docs/.../developer-guide/plugins/index.md:327,377)."""
    from persistence_assembly import open_persistence_reader, profile_scope  # type: ignore[import-not-found]

    profile = _session_env("HERMES_SESSION_PROFILE")  # set only for a served secondary profile
    scope = profile_scope(profile) if profile else profile_scope()
    with open_persistence_reader(
        scope.profile_dir, patience_s=_STORE_PATIENCE_S, record_init_error=False
    ) as store:
        yield store


def _logical_conversation_id(store: Any, session_id: str) -> tuple[str, list[str]]:
    """``(logical id, every id of the conversation)`` for a physical session id.

    ``bindings.conversation_ids`` lists the creation id first, then each compression/reset
    segment (persistence/authority/bindings.py:312-314). A row no receipt covers falls back to
    its ``chat_id`` (compression children carry the owner there:
    persistence/sqlite/conversation/_store/local.py:54-66), then the compression root.
    """
    ids = [str(x) for x in (store.bindings.conversation_ids(session_id) or ()) if x]
    if not ids:
        ids = [session_id]
    logical = ids[0]
    if logical == session_id and len(ids) == 1:
        row = store.sessions.get(session_id)
        owner = str(getattr(row, "chat_id", "") or "") if row is not None else ""
        if owner.startswith(LOCAL_CHAT_PREFIX) and owner != session_id and store.sessions.get(owner) is not None:
            logical = owner
        else:
            chain = [str(x) for x in (store.lineage.lineage(session_id) or ()) if x]
            if chain:
                logical = chain[0]
        if logical not in ids:
            ids.insert(0, logical)
    return logical, ids


def _is_main_chat(store: Any, session_id: str, conversation_ids: list[str]) -> bool:
    """Whether the session is the profile's hidden canonical "Bot Chat".

    Hermes's own rule (gateway/session_local_migration.py:159-176, ``canonical_bot_chat``):
    the row holding the exact title, or a later segment of that conversation. Restricted to a
    hidden holder: a visible "Bot Chat" (minted by a delivery or ``chat -c``) is an ordinary
    chat. ``get_by_title`` already skips a deliberately archived (retired) Bot Chat
    (persistence/conversation/sessions.py:1159-1161).
    """
    titled = store.sessions.get_by_title(BOT_CHAT_TITLE)
    if titled is None or not bool(getattr(titled, "hidden", False)):
        return False
    holder = str(titled.session_id)
    if holder == session_id or holder in conversation_ids:
        return True
    return session_id in {str(x) for x in (store.lineage.chain(titled.session_id) or ())}


def resolve_chat_identity(session_id: str) -> tuple[Optional[str], Optional[str]]:
    """``(conversation_id, role)`` for a physical Hermes session id.

    ``role`` is ``"main"``, ``"task"`` or ``None`` when the store cannot be read.
    ``conversation_id`` is ``None`` only when neither the store nor the turn's bound chat id
    names one (outside Hermes); the harness then keys on ``harness_session_id``.
    """
    sid = str(session_id or "").strip()
    if not sid:
        return None, None
    now = time.monotonic()
    with _identity_lock:
        conversation = _conversation_cache.get(sid)
        cached = _role_cache.get(conversation) if conversation else None
    if conversation and cached and cached[0] > now:
        return conversation, cached[1]
    try:
        with _open_store() as store:
            conversation, ids = _logical_conversation_id(store, sid)
            role = "main" if _is_main_chat(store, sid, ids) else "task"
    except Exception as exc:
        logger.debug("harness-tree: session store unreadable for %s: %s", sid, exc)
        conversation = conversation or _bound_chat_id() or None
        # The last role seen for this chat, even past its TTL, beats no role at all: without
        # one the harness would treat the main chat like a legacy chat and run the tree there.
        with _identity_lock:
            stale = _role_cache.get(conversation) if conversation else None
            if stale is None:
                stale = _role_cache.get(sid)
        return conversation, (stale[1] if stale else None)
    with _identity_lock:
        if len(_conversation_cache) > _CACHE_MAX:
            _conversation_cache.clear()
        if len(_role_cache) > _CACHE_MAX:
            _role_cache.clear()
        _conversation_cache[sid] = conversation
        _role_cache[conversation] = (now + _ROLE_CACHE_TTL_S, role)
    return conversation, role


def _clear_identity_cache() -> None:
    """Forget cached identities (tests; a renamed or retired Bot Chat is re-read after the TTL anyway)."""
    with _identity_lock:
        _conversation_cache.clear()
        _role_cache.clear()


def _strip_yaml_scalar(raw_value: str) -> str:
    """Strip inline YAML comments and matching surrounding quotes from a scalar string."""
    value = raw_value.strip()
    if not value:
        return ""
    if value[0] in ("'", '"'):
        quote = value[0]
        end = value.find(quote, 1)
        if end != -1:
            return value[1:end]
        return value.strip(quote)
    # Remove trailing inline comment preceded by whitespace.
    value = re.sub(r"\s+#.*$", "", value).strip()
    return value


def _parse_harness_tree_section_stdlib(raw_text: str) -> dict[str, Any]:
    """Pure-stdlib fallback parser that extracts the top-level ``harness_tree:`` mapping."""
    result: dict[str, Any] = {}
    in_section = False
    section_indent: int | None = None

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(line) - len(line.lstrip(" "))
        if not in_section:
            if indent == 0 and re.match(r"^harness_tree\s*:\s*(?:#.*)?$", stripped):
                in_section = True
                section_indent = None
            continue

        # Left the top-level harness_tree mapping.
        if indent == 0:
            break

        if section_indent is None:
            section_indent = indent
        if indent != section_indent:
            continue

        match = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", stripped)
        if not match:
            continue
        key, raw_val = match.group(1), match.group(2)
        val = _strip_yaml_scalar(raw_val)
        if val != "":
            result[key] = val

    return result


def _hermes_config_path() -> Path:
    hermes_home = os.environ.get("HERMES_HOME", "").strip()
    if hermes_home:
        return Path(hermes_home).expanduser() / "config.yaml"
    return Path.home() / ".hermes" / "config.yaml"


def _load_harness_tree_config() -> dict[str, Any]:
    """Read the ``harness_tree:`` section from ``$HERMES_HOME/config.yaml`` if present."""
    config_path = _hermes_config_path()
    if not config_path.is_file():
        return {}

    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError:
        return {}

    if not raw_text.strip():
        return {}

    parsed: Any = None
    parser_used = False

    try:
        from ruamel.yaml import YAML  # type: ignore[import-not-found]

        parser_used = True
        parsed = YAML(typ="safe").load(raw_text)
    except ImportError:
        pass
    except Exception:
        return {}

    if not parser_used:
        try:
            import yaml  # type: ignore[import-not-found]

            parser_used = True
            parsed = yaml.safe_load(raw_text)
        except ImportError:
            pass
        except Exception:
            return {}

    if parser_used:
        if isinstance(parsed, dict) and isinstance(parsed.get("harness_tree"), dict):
            return dict(parsed["harness_tree"])
        return {}

    return _parse_harness_tree_section_stdlib(raw_text)


def _resolve_settings() -> dict[str, str]:
    """Resolve effective Harness Tree plugin settings from env and Hermes config."""
    cfg = _load_harness_tree_config()

    env_base_url = os.environ.get("HARNESS_TREE_BASE_URL", "").strip()
    cfg_base_url = str(cfg.get("base_url") or "").strip()
    base_url = (env_base_url or cfg_base_url or DEFAULT_BASE_URL).rstrip("/")

    api_key_env = str(cfg.get("api_key_env") or "").strip() or DEFAULT_API_KEY_ENV
    default_model = str(cfg.get("default_model") or "").strip() or DEFAULT_MODEL

    return {
        "base_url": base_url,
        "api_key_env": api_key_env,
        "default_model": default_model,
    }


def _v1_endpoint(base_url: str, path: str) -> str:
    """Build a ``/v1/<path>`` URL cleanly whether or not ``base_url`` ends in ``/v1``."""
    root = base_url.rstrip("/")
    if not root.endswith("/v1"):
        root = f"{root}/v1"
    return f"{root}/{path.lstrip('/')}"


def _auth_headers(api_key_env: str) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    token = os.environ.get(api_key_env, "").strip() or os.environ.get(
        DEFAULT_API_KEY_ENV, ""
    ).strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def build_profile() -> HarnessTreeProviderProfile:
    """Construct the ``HarnessTreeProviderProfile`` from current env and Hermes config."""
    settings = _resolve_settings()
    base_url = settings["base_url"]
    api_key_env = settings["api_key_env"]
    default_model = settings["default_model"]

    env_vars: list[str] = []
    for var_name in (api_key_env, "HARNESS_TREE_API_KEY", "HARNESS_TREE_BASE_URL"):
        if var_name and var_name not in env_vars:
            env_vars.append(var_name)

    fallback_models: list[str] = [default_model]
    for model_id in DEFAULT_FALLBACK_MODELS:
        if model_id not in fallback_models:
            fallback_models.append(model_id)

    return HarnessTreeProviderProfile(
        name="harness-tree",
        api_mode="chat_completions",
        aliases=("htree", "harness_tree"),
        display_name="Harness Tree (Native Codex · AGY · Claude)",
        description=(
            "Native Codex, Antigravity, and Claude Code harnesses with live streaming, "
            "isolated Docker sandbox, and multi-account failover"
        ),
        env_vars=tuple(env_vars),
        base_url=base_url,
        auth_type="api_key",
        fallback_models=tuple(fallback_models),
        default_aux_model=DEFAULT_AUX_MODEL,
    )


HARNESS_ACCOUNTS_SCHEMA: dict[str, Any] = {
    "name": "harness_accounts",
    "description": (
        "Inspect configured CLI account slots and quota cooldowns on the Harness Tree "
        "server, or switch the active slot for a provider (codex, agy, claude)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "switch"],
                "description": "Use 'list' to query account slots or 'switch' to activate a slot.",
            },
            "provider": {
                "type": "string",
                "description": (
                    "CLI provider name ('codex', 'agy', or 'claude'). Optional filter for "
                    "'list'; required for 'switch'."
                ),
            },
            "slot_id": {
                "type": "string",
                "description": "Account slot ID to activate (required when action is 'switch').",
            },
        },
        "required": ["action"],
    },
}


def harness_accounts_handler(
    args: dict[str, Any] | None = None, **kwargs: Any
) -> str:
    """Call ``GET /v1/accounts`` or ``POST /v1/accounts/switch`` on the Harness Tree server."""
    params: dict[str, Any] = {}
    if isinstance(args, dict):
        params.update(args)
    params.update(kwargs)

    action = str(params.get("action") or "list").strip().lower()
    provider = str(params.get("provider") or "").strip()
    slot_id = str(
        params.get("slot_id")
        or params.get("id")
        or params.get("label")
        or params.get("account")
        or ""
    ).strip()

    settings = _resolve_settings()
    headers = _auth_headers(settings["api_key_env"])

    if action == "list":
        url = _v1_endpoint(settings["base_url"], "accounts")
        if provider:
            query = urllib.parse.urlencode({"provider": provider})
            url = f"{url}?{query}"
        req = urllib.request.Request(url, headers=headers, method="GET")
    elif action == "switch":
        if not provider or not slot_id:
            return json.dumps(
                {
                    "ok": False,
                    "error": "Both 'provider' and 'slot_id' are required when action='switch'.",
                }
            )
        url = _v1_endpoint(settings["base_url"], "accounts/switch")
        payload = json.dumps({"provider": provider, "slot_id": slot_id}).encode("utf-8")
        req_headers = {**headers, "Content-Type": "application/json"}
        req = urllib.request.Request(url, data=payload, headers=req_headers, method="POST")
    else:
        return json.dumps(
            {
                "ok": False,
                "error": f"Unsupported action {action!r}; expected 'list' or 'switch'.",
            }
        )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        return json.dumps(
            {
                "ok": False,
                "status": exc.code,
                "error": err_body or str(exc.reason),
            }
        )
    except urllib.error.URLError as exc:
        return json.dumps(
            {
                "ok": False,
                "error": f"Unable to reach Harness Tree server at {url}: {exc.reason}",
            }
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)})

    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError:
        return json.dumps({"ok": True, "raw": raw_body})

    return json.dumps(parsed)


HARNESS_TREE_CONFIG_SCHEMA: dict[str, Any] = {
    "name": "harness_tree_config",
    "description": (
        "Inspect or live-update Agent Tree pipelines (stages, providers, models, efforts, "
        "fallbacks, and parallel branches) on the Harness Tree server."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["get", "upsert_pipeline", "delete_pipeline"],
                "description": "Use 'get' to read current trees, 'upsert_pipeline' to save/create a tree, or 'delete_pipeline' to remove one.",
            },
            "pipeline_id": {
                "type": "string",
                "description": "Pipeline preset name (e.g. 'harness-tree', 'javy-parallel-tree', 'javy-deep-tree').",
            },
            "stages": {
                "type": "array",
                "description": (
                    "Ordered list of stage objects ({name, provider, model, effort, mode, sandbox, "
                    "fallback_providers?, branches?}) required when action='upsert_pipeline'."
                ),
                "items": {"type": "object"},
            },
        },
        "required": ["action"],
    },
}


def harness_tree_config_handler(
    args: dict[str, Any] | None = None, **kwargs: Any
) -> str:
    """Call ``GET /v1/tree`` or ``POST /v1/tree`` to view or hot-reload Agent Tree pipelines."""
    params: dict[str, Any] = {}
    if isinstance(args, dict):
        params.update(args)
    params.update(kwargs)

    action = str(params.get("action") or "get").strip().lower()
    pipeline_id = str(params.get("pipeline_id") or "").strip()
    stages = params.get("stages")

    settings = _resolve_settings()
    headers = _auth_headers(settings["api_key_env"])
    url = _v1_endpoint(settings["base_url"], "tree")

    if action == "get":
        req = urllib.request.Request(url, headers=headers, method="GET")
    elif action == "upsert_pipeline":
        if not pipeline_id or not isinstance(stages, list) or not stages:
            return json.dumps(
                {
                    "ok": False,
                    "error": "'pipeline_id' and non-empty 'stages' list are required for action='upsert_pipeline'.",
                }
            )
        payload = json.dumps(
            {"action": "upsert_pipeline", "pipeline_id": pipeline_id, "stages": stages}
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={**headers, "Content-Type": "application/json"},
            method="POST",
        )
    elif action == "delete_pipeline":
        if not pipeline_id:
            return json.dumps(
                {
                    "ok": False,
                    "error": "'pipeline_id' is required for action='delete_pipeline'.",
                }
            )
        payload = json.dumps(
            {"action": "delete_pipeline", "pipeline_id": pipeline_id}
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={**headers, "Content-Type": "application/json"},
            method="POST",
        )
    else:
        return json.dumps(
            {
                "ok": False,
                "error": f"Unsupported action {action!r}; expected 'get', 'upsert_pipeline', or 'delete_pipeline'.",
            }
        )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        return json.dumps(
            {
                "ok": False,
                "status": exc.code,
                "error": err_body or str(exc.reason),
            }
        )
    except urllib.error.URLError as exc:
        return json.dumps(
            {
                "ok": False,
                "error": f"Unable to reach Harness Tree server at {url}: {exc.reason}",
            }
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)})

    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError:
        return json.dumps({"ok": True, "raw": raw_body})

    return json.dumps(parsed)


def _profile_uses_harness_provider() -> bool:
    """Return True if ``$HERMES_HOME/config.yaml`` explicitly selects harness-tree as model provider."""
    config_path = _hermes_config_path()
    if not config_path.is_file():
        return False
    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError:
        return False
    if not raw_text.strip():
        return False

    provider_aliases = {"harness-tree", "harness_tree", "htree"}
    parsed: Any = None
    parser_used = False
    try:
        from ruamel.yaml import YAML  # type: ignore[import-not-found]

        parser_used = True
        parsed = YAML(typ="safe").load(raw_text)
    except ImportError:
        pass
    except Exception:
        return False

    if not parser_used:
        try:
            import yaml  # type: ignore[import-not-found]

            parser_used = True
            parsed = yaml.safe_load(raw_text)
        except ImportError:
            pass
        except Exception:
            return False

    if parser_used:
        if isinstance(parsed, dict):
            model_cfg = parsed.get("model")
            if isinstance(model_cfg, dict):
                prov = str(model_cfg.get("provider") or "").strip().lower()
                if prov in provider_aliases:
                    return True
        return False

    for line in raw_text.splitlines():
        if re.match(
            r"^\s*provider\s*:\s*['\"]?(harness-tree|harness_tree|htree)['\"]?\s*(?:#.*)?$",
            line,
            re.IGNORECASE,
        ):
            return True
    return False


def _is_active_in_current_profile() -> bool:
    """Return True only when the active Hermes profile actually configures Harness Tree."""
    cfg = _load_harness_tree_config()
    tools_flag = cfg.get("tools_enabled")
    if tools_flag is False or (
        isinstance(tools_flag, str)
        and tools_flag.strip().lower() in {"0", "false", "no", "off"}
    ):
        return False

    if (
        os.environ.get("HARNESS_TREE_API_KEY", "").strip()
        or os.environ.get("HARNESS_TREE_BASE_URL", "").strip()
    ):
        return True

    if cfg:
        return True

    return _profile_uses_harness_provider()


def register(ctx: Any) -> None:
    """Hermes plugin hook: register ``harness_accounts`` and ``harness_tree_config`` tools."""
    if ctx is None or not callable(getattr(ctx, "register_tool", None)):
        return
    if not _is_active_in_current_profile():
        return
    ctx.register_tool(
        name="harness_accounts",
        toolset="harness-tree",
        schema=HARNESS_ACCOUNTS_SCHEMA,
        handler=harness_accounts_handler,
        description=HARNESS_ACCOUNTS_SCHEMA["description"],
    )
    ctx.register_tool(
        name="harness_tree_config",
        toolset="harness-tree",
        schema=HARNESS_TREE_CONFIG_SCHEMA,
        handler=harness_tree_config_handler,
        description=HARNESS_TREE_CONFIG_SCHEMA["description"],
    )


PROVIDER_PROFILE: HarnessTreeProviderProfile = build_profile()

try:
    from providers import register_provider as _register_provider  # type: ignore[import-not-found]
except ImportError:
    _register_provider = None

if callable(_register_provider):
    _register_provider(PROVIDER_PROFILE)

__all__ = [
    "DEFAULT_API_KEY_ENV",
    "DEFAULT_AUX_MODEL",
    "DEFAULT_BASE_URL",
    "DEFAULT_FALLBACK_MODELS",
    "DEFAULT_MODEL",
    "HARNESS_ACCOUNTS_SCHEMA",
    "HARNESS_TREE_CONFIG_SCHEMA",
    "BOT_CHAT_TITLE",
    "CHAT_ROLES",
    "HarnessTreeProviderProfile",
    "PROVIDER_PROFILE",
    "build_profile",
    "resolve_chat_identity",
    "harness_accounts_handler",
    "harness_tree_config_handler",
    "register",
]
