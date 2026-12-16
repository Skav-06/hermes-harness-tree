"""javy-task-router: open a Javy Dev task in a new Hermes chat, without a model call.

Flow (Javy Dev profile, harness-tree model provider):

1. A dev task typed in the profile's hidden main chat ("Bot Chat") gets the harness reply
   ``Dev task → run it in a `new` chat or `here`?`` with a ``::javy-route{title="…"}`` directive.
2. The answer ``new`` (also ``n``, ``2``, ``new chat``) or ``!new <task>`` reaches this
   plugin's ``pre_llm_call`` hook before any model call. The hook opens a titled, visible
   chat in the same profile through the gateway's documented client route
   (``hermes gateway attach --json``, then ``session.create`` and ``prompt.submit`` on the
   ``hermes-gateway-v1`` WebSocket), submits the task as that chat's first message and ends
   the main-chat turn with a one-line confirmation (``{"action": "block", "message": …}``,
   agent/turn_context.py:1011-1016; no inference request: agent/conversation_loop.py:1610-1617).
3. ``here`` is left alone: the harness runs the tree in the main chat.

Failure rules:

- Every failure before the task was submitted returns ``None``. The message then reaches the
  harness, which answers with its "Couldn't open a new chat automatically…" fallback.
- Nothing opens twice. The create ``request_id`` and the submit ``submission_id`` come from
  the main chat, the chat title and the task, so a Hermes retry, a double click or a second
  ``new`` resumes the same chat (titles are unique: gateway/session_controls.py:598-613) and
  re-sends the same admission, which the gateway admits at most once.
- The hook runs on the agent's turn thread, off the gateway's event loop
  (gateway/run_turn_runner.py:1301, "run_sync is off-loop"), so the gateway can serve this
  plugin's own attach and WebSocket calls while the turn waits.
- The work stays well under ``plugins.hook_callback_timeout`` (default 30 s,
  hermes_cli/plugins_dispatch.py:211). Hermes abandons a hook that overruns and lets the
  message through (hermes_cli/plugins_dispatch.py:486-499); this hook must not still be
  working, and maybe submitting, at that point.
- If the submit left but its answer did not arrive, the outcome is unknown: the hook says the
  chat is still opening (no fallback, which would invite a second copy of the task) and a
  later ``new`` re-checks with the same ids.

Only stable Hermes plugin APIs are imported (hermes_cli/data/plugin_api.json):
``gateway.session_context:get_session_env``, ``persistence_assembly``,
``hermes_cli.chat_launch:hermes_command``, ``hermes_constants`` and ``hermes_yaml:safe_load``,
plus ``websockets`` (a pinned Hermes core dependency, pyproject.toml:145).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

PLUGIN_ID = "javy-task-router"

# --- Contract with the harness (pipeline main-chat routing) --------------------------------------
ROUTE_DIRECTIVE = "::javy-route{"
#: Start of the harness's reply when a `new` reached it (this plugin passed or failed).
FALLBACK_PREFIX = "Couldn't open a new chat automatically"
_ROUTE_TITLE_RE = re.compile(r'::javy-route\{[^{}]*?\btitle="([^"{}\n]*)"[^{}]*\}')
# Must equal the harness's sets (harness_tree/pipeline.py NEW_ANSWERS / HERE_ANSWERS; a test checks).
NEW_ANSWERS = frozenset({"new", "n", "2", "new chat", "in a new chat"})
HERE_ANSWERS = frozenset({"here", "h", "1", "do it here", "here please", "run it here"})
_BANG_NEW_RE = re.compile(r"^\s*!new\b[ \t]*(?P<task>.*)$", re.S | re.I)
_ANSWER_MAX_CHARS = 40

#: What Hermes stores in place of a prompt a pre_llm_call hook blocked (agent/message_metadata.py:96).
WITHHELD_PREFIX = "[Message withheld"
#: Bot Mode's canonical chat title (persistence/conversation/sessions.py:137-138).
BOT_CHAT_TITLE = "Bot Chat"
#: Chat-id prefix of a locally created session (persistence/conversation/sessions.py:140-141).
LOCAL_CHAT_PREFIX = "local-"

# This plugin's own replies in the main chat. The title sits in **bold** so a later `new`
# can read it back and reuse the exact same chat.
CONFIRM_PREFIX = "✓ New chat "
PENDING_PREFIX = "⏳ New chat "
_BOLD_TITLE_RE = re.compile(r"\*\*([^*\n]+)\*\*")

# --- Titles ---------------------------------------------------------------------------------------
GIST_MAX = 60
TITLE_MAX = 100  # persistence/conversation/sessions.py:134-135 (MAX_TITLE_LENGTH)
_TITLE_DROP_RE = re.compile(r"[\x00-\x1f\x7f\"'{}`*\[\]<>|\\]")
_DEFAULT_GIST = "Dev task"

# --- Time budget ----------------------------------------------------------------------------------
DEFAULT_HOOK_TIMEOUT_S = 30.0  # hermes_cli/plugins_dispatch.py:211
MAX_BUDGET_S = 20.0
HOOK_MARGIN_S = 8.0
ATTACH_TIMEOUT_S = 14.0
MIN_ATTACH_S = 2.0
WS_OPEN_TIMEOUT_S = 5.0
MIN_CREATE_S = 2.0
MIN_SUBMIT_S = 1.5

GATEWAY_PROTOCOL = "hermes-gateway-v1"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# Per-turn session routing must not leak into the attach child (it would read as "inside a turn").
_SESSION_ENV_PREFIXES = ("HERMES_SESSION_", "HERMES_CRON_")
_SESSION_ENV_NAMES = frozenset({"HERMES_UI_SESSION_ID", "HERMES_SINGLE_QUERY_SESSION"})

_CTX: Any = None


# =================================================================================================
# Message parsing
# =================================================================================================

def flatten_text(content: Any) -> str:
    """Text of a message ``content``: a string, or the text parts of a multimodal list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        return text if isinstance(text, str) else ""
    if isinstance(content, (list, tuple)):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                if part.get("type") in (None, "text", "input_text", "output_text"):
                    parts.append(part["text"])
        return "\n".join(parts)
    return str(content)


def normalize_answer(text: str) -> str:
    """``" `New`. "`` → ``"new"``: case, surrounding markdown and trailing punctuation ignored."""
    value = re.sub(r"\s+", " ", text or "").strip().strip("`*_\"' ").strip()
    return value.rstrip(".!?,;: ").lower()


def classify_message(user_message: Any) -> tuple[Optional[str], str]:
    """``("new", "")`` for a new-chat answer, ``("bang", task)`` for ``!new <task>``, else ``(None, "")``."""
    text = flatten_text(user_message)
    match = _BANG_NEW_RE.match(text)
    if match:
        task = match.group("task").strip()
        return ("bang", task) if task else ("new", "")
    if len(text) <= _ANSWER_MAX_CHARS and normalize_answer(text) in NEW_ANSWERS:
        return "new", ""
    return None, ""


def route_title(reply: str) -> str:
    """The ``title`` attribute of a ``::javy-route{…}`` directive, '' when absent."""
    match = _ROUTE_TITLE_RE.search(reply or "")
    return match.group(1).strip() if match else ""


def _role(message: Any) -> Optional[str]:
    return message.get("role") if isinstance(message, dict) else None


def _message_key(message: Any, index: int) -> str:
    """A stable identity for a stored message, so a retry derives the same chat.

    ``timestamp`` first: it is stamped when the message is appended in memory
    (agent/message_metadata.py:330-342) and survives a reload from the store
    (persistence/sqlite/conversation/messages.py:107-108), while ``_row_id`` and ``message_uid``
    only appear once the row is persisted.
    """
    if isinstance(message, dict):
        stamp = message.get("timestamp")
        if isinstance(stamp, (int, float)) and not isinstance(stamp, bool):
            return f"ts={float(stamp)!r}"
        for key in ("message_uid", "_row_id", "message_id"):
            value = message.get(key)
            if value not in (None, ""):
                return f"{key}={value}"
    return f"index={index}"


def _user_text(message: dict[str, Any]) -> Optional[str]:
    """What the user typed; ``None`` for a withheld row whose typed text is gone.

    A turn a ``pre_llm_call`` hook vetoed keeps the withheld placeholder as its content and the
    typed text in ``display_metadata["withheld_prompt"]`` (agent/turn_context.py:920-947), so an
    earlier ``!new <task>`` stays readable.
    """
    text = flatten_text(message.get("content"))
    if WITHHELD_PREFIX not in text:
        return text
    metadata = message.get("display_metadata")
    typed = metadata.get("withheld_prompt") if isinstance(metadata, dict) else None
    return typed if isinstance(typed, str) else None


def _is_task_text(text: str) -> bool:
    """A user message that carries a task: not an answer word, not a withheld placeholder."""
    stripped = (text or "").strip()
    if not stripped or stripped.startswith(WITHHELD_PREFIX):
        return False
    normalized = normalize_answer(stripped)
    if normalized in NEW_ANSWERS or normalized in HERE_ANSWERS:
        return False
    match = _BANG_NEW_RE.match(stripped)
    return not (match and not match.group("task").strip())


_FORCE_TREE_PREFIX_RE = re.compile(r"^\s*!(?:code|tree)[ \t]+", re.I)


def _task_of(text: str) -> str:
    match = _BANG_NEW_RE.match(text)
    task = match.group("task").strip() if match else text.strip()
    # `!code X` / `!tree X` asked in the main chat: the new chat's first message runs the tree
    # anyway, so the prefix is dropped.
    stripped = _FORCE_TREE_PREFIX_RE.sub("", task, count=1).strip()
    return stripped or task


# Earlier main-chat messages handed to the new chat with its task: a short follow-up such as
# "ok fix it" means nothing without the discussion it follows.
CONTEXT_HEADER = "Context from the main chat (earlier messages, for reference):"
CONTEXT_MAX_ROWS = 6
CONTEXT_ROW_CHARS = 1200
CONTEXT_TOTAL_CHARS = 5000


def _is_routing_row(role: Optional[str], text: str) -> bool:
    """A routing question/answer row (the harness's or this plugin's), not part of the discussion."""
    stripped = (text or "").strip()
    if role == "assistant":
        return (ROUTE_DIRECTIVE in stripped or stripped.startswith(FALLBACK_PREFIX)
                or stripped.startswith(CONFIRM_PREFIX) or stripped.startswith(PENDING_PREFIX))
    normalized = normalize_answer(stripped)
    return (normalized in NEW_ANSWERS or normalized in HERE_ANSWERS
            or stripped.startswith(WITHHELD_PREFIX) or bool(_BANG_NEW_RE.match(stripped)))


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def main_chat_context(messages: list[Any], before: int) -> str:
    """The last few user/assistant rows before ``messages[before]``, minus routing rows."""
    rows: list[str] = []
    total = 0
    for index in range(min(before, len(messages)) - 1, -1, -1):
        message = messages[index]
        role = _role(message)
        if role not in ("user", "assistant"):
            continue
        text = _user_text(message) if role == "user" else flatten_text(message.get("content"))
        if not text or not text.strip() or _is_routing_row(role, text):
            continue
        row = f"{'User' if role == 'user' else 'Assistant'}: {_clip(text, CONTEXT_ROW_CHARS)}"
        if total + len(row) > CONTEXT_TOTAL_CHARS:
            break
        rows.append(row)
        total += len(row)
        if len(rows) >= CONTEXT_MAX_ROWS:
            break
    return "\n\n".join(reversed(rows))


def task_with_context(task: str, context: str) -> str:
    """What the new chat receives: the task, then the main-chat discussion it came from."""
    if not context.strip():
        return task
    return f"{task}\n\n---\n{CONTEXT_HEADER}\n\n{context}"


@dataclass(frozen=True)
class RouteRequest:
    """A task to open in a new chat."""

    task: str
    task_key: str
    gist: str = ""
    title: str = ""  # set when an earlier attempt already named the chat
    context: str = ""  # earlier main-chat messages, sent along with the task (not part of the ids)


@dataclass(frozen=True)
class Echo:
    """A repeated ``new`` after this plugin already confirmed the chat: answer the same again."""

    message: str


def find_route_request(history: list[Any], kind: str, bang_task: str = "",
                       turn_id: Any = None) -> RouteRequest | Echo | None:
    """What a ``new`` / ``!new`` turn asks for, read from the hook's ``conversation_history``.

    The history ends with the current user message (agent/turn_context.py:987-999 passes
    ``list(messages)``). ``new`` only counts right after the harness's route question, or
    after this plugin's own pending or confirmation reply for the same task.
    """
    messages = [m for m in history if isinstance(m, dict)]
    if kind == "bang":
        current = len(messages) - 1
        if current >= 0 and _role(messages[current]) == "user":
            key = _message_key(messages[current], current)
        else:
            key = f"turn={turn_id}" if turn_id else f"index={len(messages)}"
            current = len(messages)
        return RouteRequest(task=_task_of(bang_task), task_key=key, context=main_chat_context(messages, current))
    end = len(messages)
    while end > 0 and _role(messages[end - 1]) == "user":
        end -= 1
    reply_at = end - 1
    while reply_at >= 0 and not (_role(messages[reply_at]) == "assistant"
                                 and flatten_text(messages[reply_at].get("content")).strip()):
        reply_at -= 1
    if reply_at < 0:
        return None
    reply = flatten_text(messages[reply_at].get("content")).strip()
    title = ""
    while reply.startswith(FALLBACK_PREFIX):
        # `new` again after the harness's fallback: retry what failed, with the same title and
        # ids as the failed attempt (a chat it half-opened is resumed, not doubled). That is a
        # `!new <task>` right before the fallback, or else the route question before it.
        users_end = reply_at
        reply_at -= 1
        while reply_at >= 0 and _role(messages[reply_at]) == "user":
            reply_at -= 1
        for index in range(users_end - 1, reply_at, -1):
            text = _user_text(messages[index]) or ""
            bang = _BANG_NEW_RE.match(text)
            if bang and bang.group("task").strip():
                return RouteRequest(task=_task_of(bang.group("task").strip()),
                                    task_key=_message_key(messages[index], index),
                                    context=main_chat_context(messages, index))
        if reply_at < 0 or _role(messages[reply_at]) != "assistant":
            return None
        reply = flatten_text(messages[reply_at].get("content")).strip()
        if not (ROUTE_DIRECTIVE in reply or reply.startswith(FALLBACK_PREFIX)
                or reply.startswith(PENDING_PREFIX) or reply.startswith(CONFIRM_PREFIX)):
            return None
    if reply.startswith(CONFIRM_PREFIX):
        return Echo(reply)
    if reply.startswith(PENDING_PREFIX):
        bold = _BOLD_TITLE_RE.search(reply)
        if not bold:
            return None
        title = bold.group(1).strip()
    elif ROUTE_DIRECTIVE not in reply:
        return None
    gist = route_title(reply)
    for index in range(reply_at - 1, -1, -1):
        message = messages[index]
        if _role(message) != "user":
            continue
        text = _user_text(message)
        if text is None:
            return None  # can't tell what was asked there: never reach past it to an older ask
        if _is_task_text(text):
            task = _task_of(text)
            return RouteRequest(task=task, task_key=_message_key(message, index), gist=gist, title=title,
                                context=main_chat_context(messages, index))
    return None


# =================================================================================================
# Titles and ids
# =================================================================================================

def clean_gist(text: str, limit: int = GIST_MAX) -> str:
    """First non-empty line, without quotes, braces, markdown marks or control characters, ≤ limit."""
    line = next((part for part in (text or "").splitlines() if part.strip()), "")
    line = _TITLE_DROP_RE.sub(" ", line)
    line = re.sub(r"\s+", " ", line).strip(" -:#>.")
    if len(line) > limit:
        cut = line[: limit - 1]
        if " " in cut[limit // 2:]:
            cut = cut.rsplit(" ", 1)[0]
        line = cut.rstrip(" ,;:-") + "…"
    return line


def build_title(gist: str, seed: str) -> str:
    """``<gist> · <8 hex>``: unique per task (a duplicate title would resume another chat),
    ≤ 100 chars, never the canonical "Bot Chat"."""
    base = clean_gist(gist) or _DEFAULT_GIST
    suffix = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
    title = f"{base} · {suffix}"[:TITLE_MAX]
    if title.strip().casefold() == BOT_CHAT_TITLE.casefold():  # unreachable with the suffix; kept as a guard
        title = f"Task {suffix}"
    return title


@dataclass(frozen=True)
class ChatIds:
    request_id: str
    submission_id: str


def derive_ids(main_conversation: str, title: str, task: str) -> ChatIds:
    """Idempotency keys: the same main chat, title and task always give the same ids."""
    digest = hashlib.sha256(f"{main_conversation}\n{title}\n{task}".encode("utf-8")).hexdigest()[:32]
    return ChatIds(request_id=f"javy-task-{digest}", submission_id=f"javy-task-{digest}-1")


def confirmation_message(title: str, session_id: str) -> str:
    # `@session:<id>` is linkified by the Desktop transcript (apps/desktop/src/lib/session-refs.ts:13).
    return f"{CONFIRM_PREFIX}**{title}** started → @session:{session_id}"


def pending_message(title: str) -> str:
    return f"{PENDING_PREFIX}**{title}** still opening. Reply `new` to check."


# =================================================================================================
# Chat identity (kept in sync with the harness-tree provider plugin's root __init__.py)
# =================================================================================================

_ROLE_CACHE_TTL_S = 60.0
_STORE_PATIENCE_S = 2.0
_CACHE_MAX = 4096
_identity_lock = threading.Lock()
_conversation_cache: dict[str, str] = {}
_role_cache: dict[str, tuple[float, str]] = {}


def _session_env(name: str) -> str:
    """A session variable of the running turn (stable ``get_session_env``); '' outside Hermes."""
    try:
        from gateway.session_context import get_session_env  # type: ignore[import-not-found]
    except Exception:
        return ""
    try:
        return str(get_session_env(name, "") or "").strip()
    except Exception:
        return ""


def _bound_chat_id() -> str:
    """The turn's logical chat id: gateway/run.py:3681-3715 binds ``source.chat_id``, which is the
    logical session id for a local session (gateway/session_local_recovery.py:45-54)."""
    value = _session_env("HERMES_SESSION_CHAT_ID")
    return value if value.startswith(LOCAL_CHAT_PREFIX) else ""


@contextlib.contextmanager
def _open_store() -> Iterator[Any]:
    """Read-only store handle (apps/docs/.../developer-guide/plugins/index.md:327,377)."""
    from persistence_assembly import open_persistence_reader, profile_scope  # type: ignore[import-not-found]

    profile = _session_env("HERMES_SESSION_PROFILE")
    scope = profile_scope(profile) if profile else profile_scope()
    with open_persistence_reader(
        scope.profile_dir, patience_s=_STORE_PATIENCE_S, record_init_error=False
    ) as store:
        yield store


def _logical_conversation_id(store: Any, session_id: str) -> tuple[str, list[str]]:
    """``(logical id, conversation ids)``: creation id first (persistence/authority/bindings.py:312-314),
    else the row's owner ``chat_id`` (persistence/sqlite/conversation/_store/local.py:54-66), else
    the compression root."""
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
    """Hermes's canonical-Bot-Chat rule (gateway/session_local_migration.py:159-176), hidden holder only."""
    titled = store.sessions.get_by_title(BOT_CHAT_TITLE)
    if titled is None or not bool(getattr(titled, "hidden", False)):
        return False
    holder = str(titled.session_id)
    if holder == session_id or holder in conversation_ids:
        return True
    return session_id in {str(x) for x in (store.lineage.chain(titled.session_id) or ())}


def resolve_chat_identity(session_id: str) -> tuple[Optional[str], Optional[str]]:
    """``(conversation_id, role)``; role ``"main"`` / ``"task"``, ``None`` when the store is unreadable."""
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
        logger.debug("%s: session store unreadable for %s: %s", PLUGIN_ID, sid, exc)
        conversation = conversation or _bound_chat_id() or None
        # The last role seen for this chat, even past its TTL, beats no role at all.
        with _identity_lock:
            stale = _role_cache.get(conversation) if conversation else None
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
    with _identity_lock:
        _conversation_cache.clear()
        _role_cache.clear()


# =================================================================================================
# Gateway client (user-guide/features/plugins.md "A plugin with its own chat client")
# =================================================================================================

class RouterError(Exception):
    """Opening the chat failed before the task was submitted: safe to pass the message on."""


class _Unanswered(Exception):
    """The request may have left, but no answer arrived."""


class _Refused(Exception):
    """The gateway answered with an error."""


class Deadline:
    """A wall-clock budget shared by every step of one attempt."""

    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._end = clock() + max(0.0, float(seconds))

    def remaining(self) -> float:
        return self._end - self._clock()

    def require(self, seconds: float, step: str) -> None:
        if self.remaining() < seconds:
            raise RouterError(f"out of time before {step}")


def configured_hook_timeout() -> float:
    """``plugins.hook_callback_timeout`` from the profile's config.yaml (Hermes default 30 s)."""
    try:
        from hermes_constants import get_hermes_home  # type: ignore[import-not-found]

        text = (get_hermes_home() / "config.yaml").read_text(encoding="utf-8")
        try:
            from hermes_yaml import safe_load  # type: ignore[import-not-found]
        except Exception:
            from yaml import safe_load  # type: ignore[import-not-found,no-redef]
        plugins = (safe_load(text) or {}).get("plugins") or {}
        value = plugins.get("hook_callback_timeout") if isinstance(plugins, dict) else None
        return DEFAULT_HOOK_TIMEOUT_S if value is None else float(value)
    except Exception:
        return DEFAULT_HOOK_TIMEOUT_S


def hook_budget(timeout: Optional[float]) -> float:
    """Seconds this hook may spend: at most 20, and always clearly under Hermes's own cap."""
    if timeout is None or timeout <= 0:  # ``<= 0`` runs hooks inline with no cap
        return MAX_BUDGET_S
    return max(0.0, min(MAX_BUDGET_S, max(timeout - HOOK_MARGIN_S, timeout * 0.6)))


def child_env(base: Optional[dict[str, str]] = None, hermes_home: str = "") -> dict[str, str]:
    """The attach child's environment: this process's, minus per-turn session routing."""
    env = dict(os.environ if base is None else base)
    for name in list(env):
        if name.startswith(_SESSION_ENV_PREFIXES) or name in _SESSION_ENV_NAMES:
            env.pop(name, None)
    if hermes_home:
        env["HERMES_HOME"] = hermes_home
    return env


def _first_line(text: str, limit: int = 200) -> str:
    line = next((part.strip() for part in (text or "").splitlines() if part.strip()), "")
    return line[:limit]


def gateway_attach(deadline: Deadline, *, run: Callable[..., Any] = subprocess.run,
                   command: Optional[list[str]] = None, env: Optional[dict[str, str]] = None) -> dict[str, Any]:
    """``hermes gateway attach --json`` (developer-guide/gateway-internals.md:623-664).

    No ``--start``: an absent gateway is a failure, never a launch. The ticket in the answer is
    the socket's only credential, so stdout is never logged or put in an error.
    """
    timeout = min(ATTACH_TIMEOUT_S, deadline.remaining() - MIN_CREATE_S - 1.0)
    if timeout < MIN_ATTACH_S:
        raise RouterError("no time left to attach to the gateway")
    if command is None:
        from hermes_cli.chat_launch import hermes_command  # type: ignore[import-not-found]

        command = hermes_command(["gateway", "attach", "--json"])
    try:
        proc = run(list(command), capture_output=True, text=True, timeout=timeout,
                   env=env if env is not None else child_env(), stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:  # run() kills the child before raising
        raise RouterError(f"gateway attach timed out after {timeout:.0f}s") from None
    except OSError as exc:
        raise RouterError(f"gateway attach could not start: {exc.strerror or exc}") from None
    stdout = proc.stdout or ""
    if proc.returncode != 0:  # the verdict is on stdout, and it carries no ticket
        reason = _first_line(stdout) or _first_line(proc.stderr or "") or "no output"
        raise RouterError(f"gateway attach exit {proc.returncode}: {reason}")
    data: Any = None
    for line in reversed(stdout.splitlines()):
        if line.strip().startswith("{"):
            with contextlib.suppress(ValueError):
                data = json.loads(line)
                break
    if not isinstance(data, dict):
        raise RouterError("gateway attach printed no JSON")
    url, protocols = data.get("url"), data.get("protocols")
    protocol = data.get("protocol") or GATEWAY_PROTOCOL
    if not isinstance(url, str) or not isinstance(protocols, list) or not protocols:
        raise RouterError("gateway attach answer has no url/protocols")
    parts = urlsplit(url)
    if parts.scheme not in ("ws", "wss") or (parts.hostname or "") not in _LOOPBACK_HOSTS:
        raise RouterError("gateway attach url is not a loopback WebSocket")
    return {"url": url, "protocols": [str(p) for p in protocols], "protocol": str(protocol)}


@contextlib.contextmanager
def gateway_socket(attach: dict[str, Any], deadline: Deadline,
                   connect: Optional[Callable[..., Any]] = None) -> Iterator[Any]:
    """The ``hermes-gateway-v1`` socket: loopback, no Origin header, never through a proxy
    (same rules as hermes_cli/gateway_client.py:405-412)."""
    open_timeout = min(WS_OPEN_TIMEOUT_S, deadline.remaining() - MIN_CREATE_S)
    if open_timeout <= 0.5:
        raise RouterError("no time left to open the gateway socket")
    if connect is None:
        from websockets.sync.client import connect  # type: ignore[import-not-found,no-redef]
    kwargs: dict[str, Any] = {"subprotocols": attach["protocols"], "open_timeout": open_timeout,
                              "max_size": None, "proxy": None}
    try:
        try:
            ws = connect(attach["url"], **kwargs)
        except TypeError:  # a websockets release without ``proxy`` (15.0.1 has it)
            kwargs.pop("proxy", None)
            ws = connect(attach["url"], **kwargs)
    except Exception as exc:
        raise RouterError(f"gateway socket failed: {type(exc).__name__}: {exc}"[:200]) from None
    try:
        if getattr(ws, "subprotocol", None) != attach["protocol"]:
            raise RouterError("gateway protocol mismatch")
        yield ws
    finally:
        with contextlib.suppress(Exception):
            ws.close()


def _error_text(error: Any) -> str:
    if isinstance(error, dict):
        message = str(error.get("message") or error.get("code") or "error")
        data = error.get("data")
        if isinstance(data, dict) and data.get("reason"):
            message = f"{message} ({data['reason']})"
        return message[:200]
    return str(error)[:200]


def gateway_rpc(ws: Any, rpc_id: int, method: str, params: dict[str, Any], deadline: Deadline) -> Any:
    """One JSON-RPC request; frames for other ids (``gateway.ready``, events) are skipped."""
    try:
        ws.send(json.dumps({"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params}))
    except Exception as exc:
        raise _Unanswered(f"{method}: send failed ({type(exc).__name__})") from None
    while True:
        remaining = deadline.remaining()
        if remaining <= 0:
            raise _Unanswered(f"{method}: no answer in time")
        try:
            raw = ws.recv(timeout=remaining)
        except TimeoutError:
            raise _Unanswered(f"{method}: no answer in time") from None
        except Exception as exc:
            raise _Unanswered(f"{method}: connection lost ({type(exc).__name__})") from None
        try:
            frame = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if not isinstance(frame, dict) or frame.get("id") != rpc_id:
            continue
        if "error" in frame:
            raise _Refused(f"{method} refused: {_error_text(frame['error'])}")
        return frame.get("result")


def open_task_chat(*, task: str, title: str, ids: ChatIds, profile: str, deadline: Deadline,
                   attach_fn: Callable[..., dict[str, Any]] = gateway_attach,
                   socket_fn: Callable[..., Any] = gateway_socket) -> tuple[str, str]:
    """Create the titled chat and submit the task: ``(session_id, "admitted" | "unknown")``.

    Raises :class:`RouterError` when nothing was submitted. Contracts:
    tui_gateway/contracts/canonical_sessions.py:22-58 (``session.create``; ``source: "gui"`` is
    what Desktop's "+" sends, apps/desktop/src/api/canonical-protocol.ts:544-575) and :257-286
    (``prompt.submit``; the creating socket is subscribed, gateway/session_controls.py:662, :852
    and :1024-1036). Closing the socket leaves a ``gui`` session's turn running: only ``oneshot``
    sessions are stopped on a dropped client (gateway/session_controls.py:1220-1248).
    """
    attach = attach_fn(deadline)
    with socket_fn(attach, deadline) as ws:
        deadline.require(MIN_CREATE_S, "session.create")
        create: dict[str, Any] = {"request_id": ids.request_id, "source": "gui", "title": title}
        if profile:
            create["profile"] = profile
        try:
            snapshot = gateway_rpc(ws, 1, "session.create", create, deadline)
        except (_Unanswered, _Refused) as exc:
            raise RouterError(str(exc)) from None
        session_id = ""
        if isinstance(snapshot, dict):
            session_id = str(snapshot.get("session_id") or snapshot.get("stored_session_id") or "")
        if not session_id:
            raise RouterError("session.create returned no session id")
        deadline.require(MIN_SUBMIT_S, "prompt.submit")
        submit = {"session_id": session_id, "text": task, "submission_id": ids.submission_id}
        try:
            gateway_rpc(ws, 2, "prompt.submit", submit, deadline)
        except _Refused as exc:
            raise RouterError(str(exc)) from None
        except _Unanswered as exc:
            logger.warning("%s: %s; chat %s may still start its task", PLUGIN_ID, exc, session_id)
            return session_id, "unknown"
    return session_id, "admitted"


# =================================================================================================
# Hook
# =================================================================================================

_inflight_lock = threading.Lock()
_inflight: set[str] = set()


@contextlib.contextmanager
def _claim(key: str) -> Iterator[bool]:
    """One attempt per chat at a time (a worker Hermes abandoned may still be running)."""
    with _inflight_lock:
        if key in _inflight:
            mine = False
        else:
            _inflight.add(key)
            mine = True
    try:
        yield mine
    finally:
        if mine:
            with _inflight_lock:
                _inflight.discard(key)


def _block(message: str) -> dict[str, str]:
    return {"action": "block", "message": message}


def _not_a_user_turn() -> bool:
    """A delegated child or a detached fork (side question, review) never routes
    (hermes_cli/plugins_context.py:489-500)."""
    ctx = _CTX
    if ctx is None:
        return False
    try:
        fork_origin = getattr(ctx, "fork_origin", None)
        if callable(fork_origin) and fork_origin():
            return True
        in_child = getattr(ctx, "in_delegated_child", None)
        return bool(callable(in_child) and in_child())
    except Exception:
        return False


def route_turn(session_id: Any, user_message: Any, conversation_history: Any, turn_id: Any = None, *,
               identity: Callable[[str], tuple[Optional[str], Optional[str]]] = resolve_chat_identity,
               opener: Callable[..., tuple[str, str]] = open_task_chat,
               budget: Optional[float] = None) -> Optional[dict[str, str]]:
    """The ``pre_llm_call`` decision: a block directive, or ``None`` to let the turn through."""
    kind, bang_task = classify_message(user_message)
    if kind is None:
        return None  # every ordinary turn leaves here, before any store read
    if _not_a_user_turn():
        return None
    request = find_route_request(list(conversation_history or ()), kind, bang_task, turn_id)
    if request is None:
        return None
    sid = str(session_id or "").strip()
    if not sid:
        return None
    conversation, role = identity(sid)
    if role != "main" or not conversation:
        return None
    if isinstance(request, Echo):
        return _block(request.message)
    title = request.title or build_title(request.gist or request.task,
                                         f"{conversation}\n{request.task_key}\n{request.task}")
    ids = derive_ids(conversation, title, request.task)
    with _claim(ids.request_id) as mine:
        if not mine:
            return _block(pending_message(title))
        seconds = hook_budget(configured_hook_timeout()) if budget is None else budget
        try:
            new_session, status = opener(task=task_with_context(request.task, request.context),
                                         title=title, ids=ids,
                                         profile=_session_env("HERMES_SESSION_PROFILE"),
                                         deadline=Deadline(seconds))
        except RouterError as exc:
            logger.warning("%s: couldn't open a new chat for %r (%s); the harness answers instead",
                           PLUGIN_ID, title, exc)
            return None
    if status == "admitted":
        logger.info("%s: opened %s (%r) from main chat %s", PLUGIN_ID, new_session, title, conversation)
        return _block(confirmation_message(title, new_session))
    return _block(pending_message(title))


def on_pre_llm_call(session_id: Any = None, user_message: Any = None, conversation_history: Any = None,
                    turn_id: Any = None, **_: Any) -> Optional[dict[str, str]]:
    """``pre_llm_call`` hook (kwargs: agent/turn_context.py:987-999). Fails open."""
    try:
        return route_turn(session_id, user_message, conversation_history, turn_id)
    except Exception:
        logger.warning("%s: unexpected error; the message goes to the harness", PLUGIN_ID, exc_info=True)
        return None


def register(ctx: Any) -> None:
    """Hermes general-plugin entry point."""
    global _CTX
    _CTX = ctx
    ctx.register_hook("pre_llm_call", on_pre_llm_call)


__all__ = [
    "BOT_CHAT_TITLE",
    "ChatIds",
    "Deadline",
    "Echo",
    "RouteRequest",
    "RouterError",
    "build_title",
    "classify_message",
    "clean_gist",
    "confirmation_message",
    "derive_ids",
    "find_route_request",
    "main_chat_context",
    "task_with_context",
    "gateway_attach",
    "gateway_rpc",
    "gateway_socket",
    "hook_budget",
    "on_pre_llm_call",
    "open_task_chat",
    "pending_message",
    "register",
    "resolve_chat_identity",
    "route_turn",
]
