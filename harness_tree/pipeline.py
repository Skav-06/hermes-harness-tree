"""Multi-stage Agent Tree orchestration and session state management."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Generator, Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import failures as F
from . import fanout, landing, procs
from .accounts import AccountPool, AccountStateError
from .config import HarnessConfig, StageConfig
from .failures import StageFailure
from .projectors import StreamDelta
from .runner import (
    _matches_forbidden_prefix,
    enforce_forbidden_paths,
    stream_stage,
    terminate_all_cli,
)

QUESTION_MARKER = "[QUESTION_FOR_USER]"
FORWARD_MARKER = "[FORWARD_TO_TREE]"
_MAX_CONTEXT_MSG_CHARS = 2500
_MAX_PLAN_INLINE_CHARS = 12000
_MAX_EXEC_SUMMARY_CHARS = 6000
_CHAT_SLUG_MAX = 48
_WORKTREE_RETENTION_S = 14 * 24 * 3600
_LAND_POLL_INTERVAL_S = 0.5
_LAND_KEEPALIVE_S = 15.0
_COMMIT_SUBJECT_MAX = 72
_TEST_OUTPUT_TAIL = 3000
_TEST_OUTPUT_KEEP = 512_000  # bytes of a test command's output kept for the base comparison
_NO_MAIN_GATE = (
    "✗ This chat is the main chat (answers only), but no read-only gate model is set up: "
    "add a gate stage to the pipeline or set `main_gate_model` in the harness config."
)
_FINAL_REPORT_NOTE_CHARS = 3000


class SessionStore:
    """Thread-safe persistent mapping from harness session IDs to CLI session IDs."""

    def __init__(self, state_path: Path) -> None:
        self._path = state_path
        self._lock = threading.RLock()
        self._data: dict[str, dict[str, str]] = {}
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self._path.is_file():
                self._data = {}
                return
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cleaned: dict[str, dict[str, str]] = {}
                    for sid, record in raw.items():
                        if isinstance(record, dict):
                            cleaned[str(sid)] = {str(k): str(v) for k, v in record.items() if v is not None}
                    self._data = cleaned
                else:
                    self._data = {}
            except (OSError, json.JSONDecodeError):
                self._data = {}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".sessions.",
            suffix=".tmp",
            dir=str(self._path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self._data, handle, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(tmp_name, self._path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _default_record(self) -> dict[str, str]:
        return {
            "codex": "",
            "agy": "",
            "claude": "",
            "worktree": "",
        }

    def get(self, session_id: str) -> dict[str, str]:
        with self._lock:
            record = self._data.get(session_id)
            if record is None:
                return self._default_record()
            merged = self._default_record()
            merged.update(record)
            return merged

    def get_provider_session(self, session_id: str, provider: str) -> str:
        with self._lock:
            record = self._data.get(session_id)
            if not record:
                return ""
            return str(record.get(provider, ""))

    def update(self, session_id: str, **fields: str) -> dict[str, str]:
        with self._lock:
            record = self._data.get(session_id)
            if record is None:
                record = self._default_record()
                self._data[session_id] = record
            # Activity stamp used by stale chat-worktree cleanup; explicit values win.
            record["updated_at"] = str(int(time.time()))
            for key, value in fields.items():
                record[str(key)] = str(value)
            self._save()
            return dict(record)

    def snapshot(self) -> dict[str, dict[str, str]]:
        with self._lock:
            return {sid: dict(record) for sid, record in self._data.items()}

    def set_provider_session(self, session_id: str, provider: str, provider_session_id: str) -> None:
        if not session_id or not provider or not provider_session_id:
            return
        self.update(session_id, **{provider: provider_session_id})

    def adopt(self, session_id: str, old_ids: tuple[str, ...] | list[str]) -> str:
        """Copy an older key's record to ``session_id`` when it has none yet; returns the key adopted.

        Hermes compression rotates the physical session id while the logical conversation id
        stays; chats that were keyed on the physical id keep their CLI sessions and worktree.
        """
        with self._lock:
            if not session_id or session_id in self._data:
                return ""
            for old in old_ids:
                old = str(old or "").strip()
                if old and old != session_id and old in self._data:
                    self._data[session_id] = dict(self._data[old])
                    self._save()
                    return old
        return ""


TURN_RUNNING = "running"
TURN_DONE = "done"
TURN_FAILED = "failed"
TURN_CANCELLED = "cancelled"
TURN_INTERRUPTED = "interrupted"
TURN_QUESTION = "question"
# Every stage finished (the Reviewer included); only the commit/land step is left. A stop, a
# restart or a hard kill in that window leaves this status, and `continue` (or a client retry
# of the same message) then runs just the commit/land step.
TURN_REVIEWED = "reviewed"
_RESUMABLE = (TURN_FAILED, TURN_CANCELLED, TURN_INTERRUPTED, TURN_REVIEWED)
_MAX_RECORD_TEXT = 200_000


class TurnStateStore:
    """One JSON record per chat for its last tree turn: progress, failure, what can be resumed.

    Written after every stage, so a crash, a restart, a Stop or a failed stage always leaves a
    record saying where the turn got to; the next message can resume from the last finished
    stage instead of re-running the Planner.
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        self._lock = threading.RLock()

    def path_for(self, chat_key: str) -> Path:
        return self._root / f"{_chat_slug(chat_key)}.json"

    def load(self, chat_key: str) -> dict[str, Any]:
        if not chat_key:
            return {}
        with self._lock:
            data = landing.read_json(self.path_for(chat_key))
        return data if isinstance(data, dict) and data.get("chat") == chat_key else {}

    def save(self, chat_key: str, record: dict[str, Any]) -> None:
        if not chat_key:
            return
        record = dict(record)
        record["chat"] = chat_key
        record["version"] = 1
        record["updated"] = time.time()
        for key in ("plan_text", "exec_summary", "prompt_ctx", "prompt_plain", "final_text"):
            value = record.get(key)
            if isinstance(value, str) and len(value) > _MAX_RECORD_TEXT:
                record[key] = value[:_MAX_RECORD_TEXT] + "\n...[truncated]"
        with self._lock:
            try:
                landing.write_json_atomic(self.path_for(chat_key), record, mode=0o600)
            except OSError:
                pass  # progress records are best effort; the turn itself goes on

    def update(self, chat_key: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            record = self.load(chat_key)
            record.update(fields)
            self.save(chat_key, record)
            return record

    def all_records(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            try:
                entries = sorted(self._root.glob("*.json"))
            except OSError:
                return out
            for path in entries:
                data = landing.read_json(path)
                if isinstance(data, dict) and data.get("chat"):
                    out.append(data)
        return out


def _message_role_text(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).strip().lower()
        out.append((role, _extract_text_content(msg.get("content")).strip()))
    return out


def turn_fingerprint(model: str, messages: list[dict[str, Any]]) -> str:
    """Identity of one user turn: the model plus every non-system message up to the last user one.

    A Hermes retry of a cut stream re-sends the same history (maybe with the partial reply
    after the last user message), so it gets the same fingerprint; any new turn adds a
    user message and gets a new one. System prompts are left out (they carry the time).
    """
    pairs = [(role, text) for role, text in _message_role_text(messages) if role not in {"system", "developer"}]
    last_user = max((i for i, (role, text) in enumerate(pairs) if role == "user" and text), default=-1)
    if last_user >= 0:
        pairs = pairs[: last_user + 1]
    raw = json.dumps([model, pairs], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:32]


def last_user_text(messages: list[dict[str, Any]]) -> str:
    for role, text in reversed(_message_role_text(messages)):
        if role == "user" and text:
            return text
    return ""


def _normalize_answer(text: str) -> str:
    cleaned = re.sub(r"[`*_.!?,;:'\"()\[\]]+", " ", (text or "").strip().lower())
    return " ".join(cleaned.split())


HERE_ANSWERS = frozenset({"here", "h", "1", "do it here", "here please", "run it here"})
NEW_ANSWERS = frozenset({"new", "n", "2", "new chat", "in a new chat"})
CONTINUE_ANSWERS = frozenset({
    "continue", "retry", "resume", "go on", "try again", "keep going", "carry on", "continue please",
    "retry please", "please continue", "please retry", "continue the tree", "resume the tree",
})
RESTART_ANSWERS = frozenset({"start over", "restart", "retry from scratch", "from scratch", "redo all"})
STOP_ANSWERS = frozenset({"stop", "cancel", "abort", "stop it", "cancel it", "stop the tree", "/stop", "!stop"})
STATUS_ANSWERS = frozenset({"status", "/status", "!status", "progress"})
ROUTE_DIRECTIVE = "::javy-route{"
_WITHHELD_PREFIX = "[message withheld"
_NEW_TASK_RE = re.compile(r"^\s*!new\s+(.+)$", re.IGNORECASE | re.DOTALL)
_FORWARD_RE = re.compile(r"\\?\[?\s*\\?\*?\s*FORWARD[\s\\_-]*TO[\s\\_-]*TREE\s*\\?\]?", re.IGNORECASE)


def gate_wants_tree(text: str) -> bool:
    """True when gate output asks to forward, however the model escaped or bolded the marker."""
    return bool(text) and bool(_FORWARD_RE.search(text))


def strip_forward_marker(text: str) -> str:
    return _FORWARD_RE.sub("", text or "").strip()


def route_title(task: str) -> str:
    """Gist of a task for ``::javy-route{title="..."}``: one line, <= 60 chars, no quotes/braces."""
    first = ""
    for line in (task or "").splitlines():
        if line.strip():
            first = line
            break
    cleaned = re.sub(r"[\"'{}\\`]+", "", first)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > 60:
        cut = cleaned[:60]
        space = cut.rfind(" ")
        cleaned = (cut[:space] if space >= 30 else cut).rstrip(" ,.;:-")
    return cleaned or "Dev task"


def route_question(task: str) -> str:
    return (
        "Dev task → run it in a `new` chat or `here`?\n\n"
        f'{ROUTE_DIRECTIVE}title="{route_title(task)}"}}'
    )


def new_chat_fallback(task: str) -> str:
    return (
        "Couldn't open a new chat automatically. Click + next to Javy Editing and paste:\n\n"
        + (task or "").strip()
    )


# Rows the Hermes javy-task-router plugin leaves in the main chat's history.
_NEW_CHAT_FALLBACK_PREFIX = "couldn't open a new chat automatically"
_ROUTER_DONE_PREFIXES = ("✓ new chat ", "⏳ new chat ")


def _is_routing_noise(role: str, text: str) -> bool:
    """A withheld user row or a router status reply: never a task, never chat context."""
    low = (text or "").strip().lower()
    if role == "user":
        return low.startswith(_WITHHELD_PREFIX)
    if role == "assistant":
        return low.startswith(_ROUTER_DONE_PREFIXES)
    return False


def _is_answer_or_placeholder(text: str) -> bool:
    norm = _normalize_answer(text)
    return (
        not norm
        or norm in HERE_ANSWERS
        or norm in NEW_ANSWERS
        or text.strip().lower().startswith(_WITHHELD_PREFIX)
    )


def parse_main_route(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]], str]:
    """Main-chat answers to the route question.

    Returns ``(action, messages, task)``: ``("here", <messages cut back to the task>, task)``,
    ``("new", [], task)`` (the new-chat plugin did not catch it), ``("nothing_pending", [], "")``
    or ``("", messages, "")`` for an ordinary message.
    """
    idx_user = -1
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, dict) and str(msg.get("role", "")).strip().lower() == "user":
            if _extract_text_content(msg.get("content")).strip():
                idx_user = idx
                break
    if idx_user == -1:
        return "", messages, ""
    raw = _extract_text_content(messages[idx_user].get("content")).strip()
    bang = _NEW_TASK_RE.match(raw)
    if bang:
        return "new", [], bang.group(1).strip()
    norm = _normalize_answer(raw)
    if norm not in HERE_ANSWERS and norm not in NEW_ANSWERS:
        return "", messages, ""

    # The pending route question: the last assistant reply, looking past the harness's own
    # "couldn't open a new chat" fallback (and the answers/withheld rows around it), so
    # `here` after a failed `new` still runs the task here. A router reply ("✓/⏳ New chat")
    # means the task already went to a new chat: nothing is pending here then.
    idx_route = -1
    bang_task: tuple[int, str] | None = None
    for idx in range(idx_user - 1, -1, -1):
        msg = messages[idx]
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).strip().lower()
        text = _extract_text_content(msg.get("content")).strip()
        if not text or role not in {"user", "assistant"}:
            continue
        if role == "assistant":
            if ROUTE_DIRECTIVE in text:
                idx_route = idx
                break
            if text.lower().startswith(_NEW_CHAT_FALLBACK_PREFIX):
                continue
            if text.lower().startswith("⏳ new chat ") and norm in NEW_ANSWERS:
                continue
            break
        bang_prev = _NEW_TASK_RE.match(text)
        if bang_prev:
            bang_task = (idx, bang_prev.group(1).strip())
            break
        if _is_answer_or_placeholder(text):
            continue
        break
    if bang_task is not None:
        # `here` / `new` after the fallback for a `!new <task>` message.
        b_idx, b_text = bang_task
        if norm in NEW_ANSWERS:
            return "new", [], b_text
        cut = list(messages[:b_idx]) + [{**messages[b_idx], "content": b_text}]
        return "here", cut, b_text
    if idx_route == -1:
        if norm in {"new", "new chat"}:
            return "nothing_pending", [], ""
        return "", messages, ""

    idx_task = -1
    for idx in range(idx_route - 1, -1, -1):
        msg = messages[idx]
        if not isinstance(msg, dict) or str(msg.get("role", "")).strip().lower() != "user":
            continue
        text = _extract_text_content(msg.get("content")).strip()
        if text and not _is_answer_or_placeholder(text):
            idx_task = idx
            break
    if idx_task == -1:
        return ("nothing_pending" if norm in NEW_ANSWERS else ""), [], ""
    task = _extract_text_content(messages[idx_task].get("content")).strip()
    if norm in NEW_ANSWERS:
        return "new", [], task
    return "here", list(messages[: idx_task + 1]), task


def _is_first_user_turn(messages: list[dict[str, Any]]) -> bool:
    """True when no assistant reply precedes the (only) user message: a task chat's opening task."""
    pairs = _message_role_text(messages)
    users = [text for role, text in pairs if role == "user" and text]
    assistants = [text for role, text in pairs if role == "assistant" and text]
    return len(users) == 1 and not assistants


def estimate_tokens(text: str) -> int:
    """Rough token count (bytes / 4), the same order Hermes uses for its own estimates."""
    if not text:
        return 0
    return max(1, len(text.encode("utf-8", errors="replace")) // 4)


def request_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    """Size of the conversation Hermes sent: the only context Hermes's compression can shrink."""
    total = 0
    for _role, text in _message_role_text(messages):
        total += estimate_tokens(text) + 4
    return total


def report_usage(
    messages: list[dict[str, Any]],
    content_text: str,
    cli_usage: dict[str, Any] | None,
) -> dict[str, Any]:
    """OpenAI ``usage`` for a harness turn.

    ``prompt_tokens`` is the size of the request Hermes sent (not the CLIs' cumulative usage:
    summing every stage's calls, cache reads included, reported tens of millions of tokens and
    made Hermes compress a tiny chat). The CLIs' real totals go in ``harness_usage``.
    """
    prompt = request_prompt_tokens(messages)
    completion = estimate_tokens(content_text)
    usage: dict[str, Any] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    norm = _normalize_usage(cli_usage) if cli_usage else None
    if norm or (isinstance(cli_usage, dict) and cli_usage.get("stages")):
        usage["harness_usage"] = {
            "cli_prompt_tokens": (norm or {}).get("prompt_tokens", 0),
            "cli_completion_tokens": (norm or {}).get("completion_tokens", 0),
            "cli_total_tokens": (norm or {}).get("total_tokens", 0),
            "stages": list((cli_usage or {}).get("stages") or []),
        }
    return usage


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                item_type = item.get("type")
                if item_type in {"text", "input_text", "output_text"} and item.get("text"):
                    parts.append(str(item["text"]))
                elif "content" in item and isinstance(item["content"], str):
                    parts.append(item["content"])
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


_SOUL_MARKERS: tuple[str, ...] = (
    "# Javy Editing Dev Agent",
    "# JAVY Dev Profile",
)
_HERMES_VOLATILE_BLOCK_RE = re.compile(
    r"<(?:available_skills|memory_context|user_profile|external_memory|skills_guidance)\b[^>]*>.*?"
    r"</(?:available_skills|memory_context|user_profile|external_memory|skills_guidance)>",
    re.DOTALL | re.IGNORECASE,
)
_HERMES_VOLATILE_TIME_RE = re.compile(
    r"^\s*\[?Current (?:time|date):.*$",
    re.MULTILINE | re.IGNORECASE,
)


def _clean_system_note(text: str) -> str:
    """Strip outer Hermes boilerplate around JAVY SOUL.md while preserving non-Hermes system notes."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    marker_idx = -1
    for marker in _SOUL_MARKERS:
        pos = cleaned.find(marker)
        if pos != -1 and (marker_idx == -1 or pos < marker_idx):
            marker_idx = pos
    if marker_idx == -1:
        return cleaned
    cleaned = cleaned[marker_idx:]
    cleaned = _HERMES_VOLATILE_BLOCK_RE.sub("", cleaned)
    cleaned = _HERMES_VOLATILE_TIME_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_user_prompt(messages: list[dict[str, Any]], *, include_context: bool) -> str:
    if not messages:
        return ""

    system_notes: list[str] = []
    history_pairs: list[tuple[str, str]] = []
    last_user_idx = -1

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).strip().lower()
        text = _extract_text_content(msg.get("content")).strip()
        if not text:
            continue
        if role in {"system", "developer"}:
            cleaned_sys = _clean_system_note(text)
            if cleaned_sys:
                system_notes.append(cleaned_sys)
        else:
            if _is_routing_noise(role, text):
                continue
            if role == "user":
                last_user_idx = len(history_pairs)
            history_pairs.append((role or "user", text))

    if not history_pairs:
        return "\n\n".join(system_notes).strip()

    if last_user_idx == -1:
        latest_text = history_pairs[-1][1]
        prior = history_pairs[:-1]
    else:
        latest_text = history_pairs[last_user_idx][1]
        prior = history_pairs[:last_user_idx]

    if not include_context:
        return latest_text

    sections: list[str] = []
    if system_notes:
        sys_blob = "\n\n".join(system_notes)
        if len(sys_blob) > _MAX_CONTEXT_MSG_CHARS * 2:
            sys_blob = sys_blob[: _MAX_CONTEXT_MSG_CHARS * 2] + "\n...[truncated]"
        sections.append(f"System instructions:\n{sys_blob}")

    if prior:
        recent = prior[-6:]
        formatted: list[str] = []
        for role, text in recent:
            snippet = text
            if len(snippet) > _MAX_CONTEXT_MSG_CHARS:
                snippet = snippet[:_MAX_CONTEXT_MSG_CHARS] + "\n...[truncated]"
            formatted.append(f"[{role}]: {snippet}")
        sections.append("Recent conversation context:\n" + "\n\n".join(formatted))

    sections.append(latest_text)
    return "\n\n---\n\n".join(sections)


def _strip_prefix_from_content(content: Any, prefix_len: int) -> Any:
    if isinstance(content, str):
        return content.lstrip()[prefix_len:].lstrip()
    if isinstance(content, list):
        copied = [dict(item) if isinstance(item, dict) else item for item in content]
        for i, item in enumerate(copied):
            if isinstance(item, str) and item.strip():
                copied[i] = item.lstrip()[prefix_len:].lstrip()
                return copied
            if isinstance(item, dict):
                item_type = item.get("type")
                if item_type in {"text", "input_text", "output_text"} and isinstance(item.get("text"), str) and item["text"].strip():
                    item["text"] = item["text"].lstrip()[prefix_len:].lstrip()
                    return copied
                if isinstance(item.get("content"), str) and item["content"].strip():
                    item["content"] = item["content"].lstrip()[prefix_len:].lstrip()
                    return copied
        return copied
    return content


def _parse_routing_override(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Detect optional leading `!code `/`!tree ` (skip gate) or `? `/`/ask ` (force Q&A)."""
    last_user_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict) and str(msg.get("role", "")).strip().lower() == "user":
            if _extract_text_content(msg.get("content")).strip():
                last_user_idx = idx
    if last_user_idx == -1:
        return messages, ""

    raw_text = _extract_text_content(messages[last_user_idx].get("content")).lstrip()
    low = raw_text.lower()

    override = ""
    prefix_len = 0
    for pref in ("!code ", "!tree "):
        if low.startswith(pref):
            override = "force_tree"
            prefix_len = len(pref)
            break
    if not override:
        for pref in ("? ", "/ask "):
            if low.startswith(pref):
                override = "force_qa"
                prefix_len = len(pref)
                break

    if not override:
        return messages, ""

    copied_msgs = [dict(m) if isinstance(m, dict) else m for m in messages]
    stripped_content = _strip_prefix_from_content(copied_msgs[last_user_idx].get("content"), prefix_len)
    if _extract_text_content(stripped_content).strip():
        copied_msgs[last_user_idx]["content"] = stripped_content
    return copied_msgs, override


def _safe_session_slug(session_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", session_id).strip("._-")
    if not cleaned:
        cleaned = "default"
    return cleaned[:64]


def _chat_slug(session_id: str) -> str:
    """Worktree/branch slug for a chat: ``_safe_session_slug`` capped at 48 chars.

    Ids that had to be shortened or rewritten get a short hash suffix so two chats
    can never share a worktree, and the result is always a valid ref component.
    """
    slug = _safe_session_slug(session_id)
    slug = re.sub(r"\.{2,}", "_", slug)
    if slug.lower().endswith(".lock"):
        slug = slug[: -len(".lock")] + "_lock"
    if len(slug) <= _CHAT_SLUG_MAX and slug == session_id.strip():
        return slug
    digest = hashlib.sha1(session_id.encode("utf-8")).hexdigest()[:8]
    head = slug[: _CHAT_SLUG_MAX - 9].rstrip("._-") or "chat"
    return f"{head}-{digest}"


def _stage_writes(stage: StageConfig) -> bool:
    """True when a stage (or any of its parallel branches) may modify the workspace."""
    if stage.branches:
        return any(_stage_writes(branch) for branch in stage.branches)
    return stage.mode not in {"plan", "gate"} and stage.sandbox != "read-only"


def _load_blockers(raw: Any) -> list[str]:
    """Texts stored on a chat's session record as a JSON list in a string field (landing
    blockers, test waiver notes)."""
    if isinstance(raw, list):
        items = raw
    else:
        try:
            items = json.loads(str(raw or "") or "[]")
        except ValueError:
            return []
    return [str(item) for item in items if str(item).strip()] if isinstance(items, list) else []


# A chat's rebuild after a land conflict, on its session record: refork_state is "" (none),
# "applying" (backup saved, the worktree is being reset onto the base: a crash in this window
# is finished or undone at the next attach), "applied" (the rebuilt work is in the worktree) or
# "restoring" (an applied rebuild's files are being put back after a resolution that left
# nothing was not accepted: the next attach puts them back, or else returns the branch to its
# old head and the lander's 'conflict' answer, so it is rebuilt again). refork_prev_fork is the
# chat's fork before the rebuild (what that return restores).
_REFORK_FIELDS = (
    "refork_state",
    "refork_head",
    "refork_tip",
    "refork_from",
    "refork_tree",
    "refork_backup",
    "refork_backup_sha",
    "refork_conflicts",
    "refork_other",
    "refork_last",
    "refork_prev_fork",
)
# Rebuild states the next attach must finish or undo before anything else (`_refork_recover`).
_REFORK_UNFINISHED = ("applying", "restoring")


def _refork_cleared(*, keep_last: bool = False) -> dict[str, str]:
    """Session fields that drop a chat's rebuild state (``keep_last``: still refuse to rebuild
    the same head onto the same base again)."""
    return {name: "" for name in _REFORK_FIELDS if not (keep_last and name == "refork_last")}


_REFORK_KINDS = ("base_deleted", "chat_deleted", "binary")


def _load_refork_other(raw: Any) -> list[dict[str, str]]:
    """The session's ``refork_other``: files a rebuild could not merge line by line, each
    ``{"path", "kind"}`` (kind ``base_deleted``, ``chat_deleted`` or ``binary``; ``""`` when
    unknown, e.g. a bare path)."""
    if isinstance(raw, list):
        items = raw
    else:
        try:
            items = json.loads(str(raw or "") or "[]")
        except ValueError:
            return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict):
            path = str(item.get("path") or "").strip()
            kind = str(item.get("kind") or "").strip()
        else:
            path, kind = str(item).strip(), ""
        if path and path not in seen:
            seen.add(path)
            out.append({"path": path, "kind": kind if kind in _REFORK_KINDS else ""})
    return out


def _path_digest(path: Path) -> str:
    """Digest of what a worktree path holds ("" when it is missing or unreadable): a symlink's
    target, else the file's bytes. Only compared with an earlier digest of the same path."""
    try:
        if path.is_symlink():
            return "link:" + hashlib.sha1(os.fsencode(os.readlink(path))).hexdigest()
        if not path.is_file():
            return ""
        return hashlib.sha1(path.read_bytes()).hexdigest()
    except OSError:
        return ""


# Parts of a test command's output that change from one run to the next without meaning
# anything (clock times, durations, commit ids, addresses, temp names, progress): they are
# masked before the change's output is compared with the base's. Each entry is (pattern,
# placeholder, name-like); ``{n}`` in a placeholder is the masked text's length.
#
# A name-like mask matches text that could also be a real name (a file called
# ``tmpl_render.py`` or ``deadbeef1.py``, a constant ``0x10``). Masking two different names to
# one placeholder would let a change that fixes the base's failure in one of them and adds the
# same failure in the other pass as "the same failure". So these masks match only the exact
# shapes the noise has (Python's ``tmp`` + 8, Node's ``tmp`` + 6 and mktemp's ``tmp.`` + 10
# random characters; ids keep their length; addresses have at least 6 hex digits), and never
# a name the base's own tree uses (see ``_name_like_noise``).
_TEST_OUTPUT_NOISE = (
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"), "<time>", False),
    (re.compile(r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b"), "<time>", False),
    (re.compile(r"\b\d+(?:[.,]\d+)?\s?(?:ns|us|µs|ms|s|secs?|seconds?|mins?|minutes?|h|hours?)\b"), "<duration>", False),
    (re.compile(r"\b0x[0-9a-fA-F]{6,}\b"), "0x<addr>", True),
    (re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{7,64}\b"), "<sha{n}>", True),
    (re.compile(r"\btmp(?:[a-z0-9_]{8}|[A-Za-z0-9]{6}|\.[A-Za-z0-9]{10})(?![A-Za-z0-9_])"), "tmp<name>", True),
    (re.compile(r"\bpytest-\d+\b"), "pytest-<n>", False),
    (re.compile(r"\[\s*\d{1,3}%\]"), "[<pct>]", False),
    (re.compile(r"\bpid[ =:]*\d+", re.IGNORECASE), "pid <n>", False),
)
# A line that reports one check as passed ("ok G1 ...", "PASS C16 ...", "test_x PASSED [ 50%]",
# "test_x ... ok") is not a failure line, whatever the check's name says ...
_TEST_PASS_LINE = re.compile(
    r"^\[?\s*(?i:ok|pass|passed|success|✓|✔)(?![\w-])|\bPASSED(?:\s*\[<pct>\])?$|(?i:\.\.\.\s*ok)$"
)
# ... unless it also names a failure or carries a count. Then it is a summary ("2 failed, 410
# passed", "OK: 410, FAILED: 2", "Passed 410 of 414", "success=False errors=3") or a mixed
# report, and it is compared like every other line: a count that differs from the base's is
# new. A count is a number on its own, not part of a name ("G1", "test_x[1]", "3.12").
_TEST_NOT_ONLY_PASS = re.compile(
    r"(?i:fail|error|problem|issue|violation|warn|broken|crash|panic|abort|exception|traceback|"
    r"timeout|timed out|missing|\bfalse\b|\bnot\b)"
    r"|(?<![\w.\-])(?<!\w\[)\d+(?![\w.])"
)
_TEST_ROOT_CUT_MIN = 8  # shortest piece of a checkout path, cut off at a line's end, that is masked


def _test_root_variants(roots: list[str]) -> list[str]:
    """The checkout paths as a test may print them: as given, resolved, and with every
    character other than a letter or digit turned into ``-`` (per-project folder names)."""
    variants: set[str] = set()
    for root in roots:
        if not root:
            continue
        forms = {root}
        try:
            forms.add(str(Path(root).resolve()))
        except OSError:
            pass
        for form in list(forms):
            forms.add(re.sub(r"[^A-Za-z0-9]", "-", form))
        variants.update(form for form in forms if len(form) > 1)
    return sorted(variants, key=len, reverse=True)


def _name_like_noise(paths: Iterable[str]) -> frozenset[str]:
    """The parts of these file paths (a tree's file list) that a name-like noise mask would
    match: they are names, so ``_test_failure_lines`` leaves them as they are."""
    found: set[str] = set()
    for path in paths:
        for part in str(path).split("/"):
            for pattern, _repl, name_like in _TEST_OUTPUT_NOISE:
                if name_like:
                    found.update(m.group(0) for m in pattern.finditer(part))
    return frozenset(found)


def _tree_names(cwd: Path, sha: str) -> frozenset[str]:
    """``_name_like_noise`` of every path in the tree of commit ``sha`` (empty when git cannot
    list it)."""
    try:
        proc = subprocess.run(
            landing.git_cmd("ls-tree", "-r", "-z", "--name-only", sha),
            cwd=str(cwd), capture_output=True, timeout=60, env=landing.git_env(),
        )
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    if proc.returncode != 0:
        return frozenset()
    return _name_like_noise(p for p in proc.stdout.decode("utf-8", errors="replace").split("\0") if p)


_LEFT_CUT_BOUNDARY = re.compile(r"(?:^|(?<=[\s'\"`(\[=:,]))(?=[^\s/])")


def _mask_left_cut_root(line: str, root: str) -> str:
    """Mask a checkout path whose start was cut off. Where a token begins at a word boundary
    (line start, blank, quote, bracket, ``=``, ``:`` or ``,``), the longest piece of it that
    is a proper tail of ``root`` and ends right before a ``/`` (the path inside the checkout
    goes on there) becomes ``<root>``. The cut can fall in any of the root's folders
    (``nes/813ec8a52df/tools/...`` or ``21/tools/...``). Both checkouts' paths have the same
    length (``_same_length_dir``), so the base's run and the change's run cut them at the same
    place and both pieces mask to the same text."""
    if "/" not in line or len(root) < 2:
        return line
    out: list[str] = []
    pos = 0
    for match in _LEFT_CUT_BOUNDARY.finditer(line):
        start = match.start()
        if start < pos:
            continue
        best = -1
        slash = line.find("/", start)
        while 0 < slash - start < len(root):
            piece = line[start:slash]
            if any(ch.isspace() for ch in piece):
                break
            if root.endswith(piece):
                best = slash
            slash = line.find("/", slash + 1)
        if best < 0:
            continue
        out.append(line[pos:start])
        out.append("<root>")
        pos = best
    if not out:
        return line
    out.append(line[pos:])
    return "".join(out)


def _test_failure_lines(text: str, roots: list[str], names: frozenset[str] = frozenset()) -> list[str]:
    """The lines of a test command's output that may report a failure, normalized.

    The checkout's own path becomes ``<root>`` (also when a line was cut off inside it) and
    run-to-run noise is masked, except text in ``names`` (names the base's tree uses, see
    ``_name_like_noise``). Blank lines and lines that only report a passed check are dropped.
    Every other line counts (a summary such as "608 files, 2 problems" or "2 failed, 410
    passed" included), so nothing else a check prints is ignored."""
    variants = _test_root_variants(roots)

    def _mask(match: re.Match[str], repl: str, name_like: bool) -> str:
        text = match.group(0)
        if name_like and text in names:
            return text
        return repl.format(n=len(text))

    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        for root in variants:
            line = line.replace(root, "<root>")
        for root in variants:
            # A tool that cuts long lines at a fixed width may stop in the middle of the path.
            cut = line.rfind(root[:_TEST_ROOT_CUT_MIN])
            if cut >= 0 and root.startswith(line[cut:]):
                line = line[:cut] + "<root>"
        for root in variants:
            # A tool that keeps only a path's tail (``str(p)[-70:]``) may start in the middle of it.
            line = _mask_left_cut_root(line, root)
        for pattern, repl, name_like in _TEST_OUTPUT_NOISE:
            line = pattern.sub(lambda m, r=repl, n=name_like: _mask(m, r, n), line)
        line = " ".join(line.split())
        if not line or (_TEST_PASS_LINE.search(line) and not _TEST_NOT_ONLY_PASS.search(line)):
            continue
        lines.append(line)
    return lines


def _lines_not_in(lines: list[str], base_lines: list[str]) -> list[str]:
    """The ``lines`` that ``base_lines`` does not have, each occurrence counted: a line the
    change's output has twice and the base's once is new once."""
    budget: dict[str, int] = {}
    for line in base_lines:
        budget[line] = budget.get(line, 0) + 1
    new: list[str] = []
    for line in lines:
        if budget.get(line, 0) > 0:
            budget[line] -= 1
        else:
            new.append(line)
    return new


def _same_length_dir(parent: Path, like: Path) -> Path:
    """A new empty directory in ``parent`` whose path is exactly as long as ``like``'s when
    that fits (otherwise any new directory there).

    The base's test run happens in it: some checks cut long lines at a fixed width, and with
    both checkouts' paths the same length the base's output and the change's are cut at the
    same place, so the two stay comparable once the paths are masked."""
    want = len(str(like)) - len(str(parent)) - 1
    if want >= 1:
        for _ in range(20):
            name = (uuid.uuid4().hex * (want // 32 + 1))[:want]
            path = parent / name
            try:
                path.mkdir()
            except FileExistsError:
                continue
            return path
    return Path(tempfile.mkdtemp(prefix="base-", dir=str(parent)))


def _commit_subject(user_request: str) -> str:
    first_line = ""
    for line in (user_request or "").splitlines():
        cleaned = " ".join(line.split())
        if cleaned:
            first_line = cleaned
            break
    subject = f"hermes: {first_line or 'update'}"
    if len(subject) > _COMMIT_SUBJECT_MAX:
        subject = subject[: _COMMIT_SUBJECT_MAX - 3].rstrip() + "..."
    return subject


def _ensure_git_exclude(cwd: Path, pattern: str = ".harness_tree/") -> None:
    if not (cwd / ".git").exists():
        return
    exclude_path: Path | None = None
    try:
        proc = subprocess.run(
            landing.git_cmd("rev-parse", "--git-path", "info/exclude"),
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
            env=landing.git_env(),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            raw = proc.stdout.strip()
            candidate = Path(raw)
            exclude_path = candidate if candidate.is_absolute() else (cwd / candidate)
    except FileNotFoundError:
        return

    if exclude_path is None:
        if (cwd / ".git").is_dir():
            exclude_path = cwd / ".git" / "info" / "exclude"
        else:
            return

    try:
        exclude_path.parent.mkdir(parents=True, exist_ok=True)
        existing = exclude_path.read_text(encoding="utf-8") if exclude_path.is_file() else ""
        lines = {line.strip() for line in existing.splitlines()}
        if pattern not in lines:
            prefix = "" if (not existing or existing.endswith("\n")) else "\n"
            with exclude_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{prefix}{pattern}\n")
    except OSError:
        pass


_MAX_SNAPSHOT_SECTION_CHARS = 6000


def _git_range_snapshot(cwd: Path, since: str) -> list[str]:
    """Commits and file changes since ``since`` (this chat's fork point), committed work included."""
    head = landing.rev_parse(cwd, "HEAD")
    since_sha = landing.rev_parse(cwd, since) if since else ""
    if not head or not since_sha or since_sha == head:
        return []
    parts = [
        f"Your verdict covers everything that lands with this turn: this chat's commits since "
        f"{since_sha[:7]} that are not on the base branch yet AND the uncommitted changes below. "
        "Earlier turns' commits may have failed review or never been reviewed, so review them too."
    ]
    log = landing.run_git(cwd, "log", "--format=%h %s%x1f%b%x1e", f"{since_sha}..HEAD")
    if log.returncode == 0 and log.stdout.strip():
        rows: list[str] = []
        for entry in log.stdout.split("\x1e"):
            title, _, body = entry.strip().partition("\x1f")
            if not title:
                continue
            review = next(
                (ln.strip()[len("Review:"):].strip() for ln in body.splitlines() if ln.strip().startswith("Review:")),
                "",
            )
            rows.append(f"{title}  [{review}]" if review else title)
        parts.append(
            f"Commits since {since_sha[:7]} (newest first, with the verdict each one got):\n"
            + _truncate("\n".join(rows), _MAX_SNAPSHOT_SECTION_CHARS)
        )
    stat = landing.run_git(cwd, "diff", "--stat", since_sha)
    if stat.returncode == 0 and stat.stdout.strip():
        parts.append(
            f"git diff --stat {since_sha[:7]} (committed + uncommitted, tracked files):\n"
            + _truncate(stat.stdout.strip(), _MAX_SNAPSHOT_SECTION_CHARS)
        )
    return parts


def _git_change_snapshot(cwd: Path, since: str = "") -> str:
    if not (cwd / ".git").exists():
        return "(not a git repository)"
    parts: list[str] = _git_range_snapshot(cwd, since) if since else []
    try:
        diff_stat = subprocess.run(
            landing.git_cmd("diff", "--stat"),
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
            env=landing.git_env(),
        )
        if diff_stat.returncode == 0 and diff_stat.stdout.strip():
            parts.append("git diff --stat:\n" + diff_stat.stdout.strip())

        staged_stat = subprocess.run(
            landing.git_cmd("diff", "--cached", "--stat"),
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
            env=landing.git_env(),
        )
        if staged_stat.returncode == 0 and staged_stat.stdout.strip():
            parts.append("git diff --cached --stat:\n" + staged_stat.stdout.strip())

        status_proc = subprocess.run(
            landing.git_cmd("status", "--short"),
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
            env=landing.git_env(),
        )
        if status_proc.returncode == 0 and status_proc.stdout.strip():
            parts.append("git status --short:\n" + status_proc.stdout.strip())
    except FileNotFoundError:
        return "(git executable not available)"

    return "\n\n".join(parts) if parts else "(no working tree changes detected)"


def _stderr_tail(proc: subprocess.CompletedProcess[bytes]) -> str:
    text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return " / ".join(lines[-3:])


def _apply_patch_bytes(cwd: Path, patch: bytes, *, three_way: bool) -> subprocess.CompletedProcess[bytes]:
    args = landing.git_cmd("apply", "--whitespace=nowarn", *(["--3way"] if three_way else []))
    try:
        return subprocess.run(args, cwd=str(cwd), input=patch, capture_output=True, check=False, env=landing.git_env())
    except (FileNotFoundError, NotADirectoryError) as exc:
        return subprocess.CompletedProcess(args, 127, b"", str(exc).encode("utf-8"))


def _branch_file_patch(temp_wt: Path, since: list[str], path: str) -> bytes:
    """One file's part of a branch patch (binary-safe, no rename detection)."""
    try:
        proc = subprocess.run(
            landing.git_cmd("diff", "--cached", "--binary", "--no-renames", *since, "--", f":(literal){path}"),
            cwd=str(temp_wt),
            capture_output=True,
            check=False,
            env=landing.git_env(),
        )
    except (FileNotFoundError, NotADirectoryError):
        return b""
    return proc.stdout or b""


def _backup_files(cwd: Path, files: list[str]) -> dict[str, bytes | None]:
    """Current bytes of each path (``None`` = missing) so a failed merge can put them back."""
    out: dict[str, bytes | None] = {}
    for path in files:
        target = cwd / path
        try:
            out[path] = target.read_bytes() if target.is_file() and not target.is_symlink() else None
        except OSError:
            out[path] = None
    return out


def _undo_conflicted(cwd: Path, paths: list[str], backup: dict[str, bytes | None]) -> None:
    """Put conflicted files back exactly as they were before the merge (no conflict markers)."""
    for path in paths:
        landing.run_git(cwd, "reset", "-q", "--", f":(literal){path}")
        target = cwd / path
        original = backup.get(path)
        try:
            if original is None:
                if target.is_file() or target.is_symlink():
                    target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(original)
        except OSError:
            pass


def _merge_branch_patch(
    cwd: Path,
    temp_wt: Path,
    since: list[str],
    patch_bytes: bytes,
    files: list[str],
    *,
    stage_first: bool,
) -> dict[str, Any]:
    """Merge one parallel branch's patch into ``cwd`` without ever dropping the whole package.

    Files whose 3-way merge conflicts with another branch's edits are put back exactly as they
    were (never left with conflict markers) and reported as not applied. Returns ``failed``
    (files not applied), ``conflicted`` (the subset of ``failed`` that conflicted), ``error``
    (git's own words) and ``conflict_digests`` (always empty now; kept for callers).
    """
    before = set(landing.unmerged_paths(cwd))
    if stage_first:
        # Stage everything except files still in conflict (staging would mark them resolved).
        keep = [f":(exclude,literal){path}" for path in sorted(before)]
        landing.run_git(cwd, "add", "-A", "--", ".", *keep)
    info: dict[str, Any] = {"conflicted": [], "failed": [], "error": "", "conflict_digests": {}}
    backup = _backup_files(cwd, files)
    whole = _apply_patch_bytes(cwd, patch_bytes, three_way=True)
    if whole.returncode == 0:
        return info
    conflicted = sorted(set(landing.unmerged_paths(cwd)) - before)
    failed: list[str] = []
    if conflicted:
        # `--3way` applied the patch and left conflict markers where both sides edited the same
        # lines: the clean files stay merged, the conflicting ones go back to their pre-merge state.
        _undo_conflicted(cwd, conflicted, backup)
        failed.extend(conflicted)
        error = _stderr_tail(whole)
    else:
        # Nothing was applied (git apply is all-or-nothing): go file by file so one file that
        # cannot be merged does not drop the rest of the package.
        errors: list[str] = []
        for path in files:
            file_patch = _branch_file_patch(temp_wt, since, path)
            if not file_patch.strip():
                continue
            three = _apply_patch_bytes(cwd, file_patch, three_way=True)
            if three.returncode == 0:
                continue
            if path in set(landing.unmerged_paths(cwd)) - before:
                _undo_conflicted(cwd, [path], backup)
                conflicted.append(path)
                failed.append(path)
                errors.append(_stderr_tail(three))
                continue
            plain = _apply_patch_bytes(cwd, file_patch, three_way=False)
            if plain.returncode == 0:
                continue
            failed.append(path)
            errors.append(_stderr_tail(plain) or _stderr_tail(three))
        error = " / ".join(err for err in errors if err) or _stderr_tail(whole)
    info["conflicted"] = sorted(set(conflicted))
    info["failed"] = sorted(set(failed))
    info["error"] = error[:600]
    return info


def _save_branch_patch(cwd: Path, slug: str, stage_num: int, name: str, patch: bytes) -> Path | None:
    """Keep a parallel branch's patch under ``.harness_tree/fanout/`` (never committed)."""
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-") or "branch"
    out_dir = cwd / ".harness_tree" / "fanout" / slug
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        _ensure_git_exclude(cwd, ".harness_tree/")
        path = out_dir / f"stage{stage_num}-{safe_name}-{stamp}-{uuid.uuid4().hex[:4]}.patch"
        path.write_bytes(patch)
    except OSError:
        return None
    return path


def _normalize_usage(usage: dict[str, Any] | None) -> dict[str, int] | None:
    if not isinstance(usage, dict) or not usage:
        return None
    prompt_tokens = int(
        usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
    )
    completion_tokens = int(
        usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
    )
    total_tokens = int(usage.get("total_tokens", 0) or 0)
    if total_tokens <= 0 and (prompt_tokens > 0 or completion_tokens > 0):
        total_tokens = prompt_tokens + completion_tokens
    if prompt_tokens == 0 and completion_tokens == 0 and total_tokens == 0:
        return None
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _add_usage(acc: dict[str, int], stage_usage: dict[str, Any] | None) -> None:
    norm = _normalize_usage(stage_usage)
    if not norm:
        return
    acc["prompt_tokens"] = acc.get("prompt_tokens", 0) + norm["prompt_tokens"]
    acc["completion_tokens"] = acc.get("completion_tokens", 0) + norm["completion_tokens"]
    acc["total_tokens"] = acc.get("total_tokens", 0) + norm["total_tokens"]


def _format_stage_header(stage_num: int, total_stages: int, stage: StageConfig) -> str:
    return (
        f"\n━━━ Stage {stage_num}/{total_stages} · {stage.name} "
        f"({stage.provider} / {stage.model} · {stage.effort}) ━━━\n"
    )


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n...[truncated; see full file on disk]"


def _short(text: str, limit: int = 240) -> str:
    """One line, at most ``limit`` chars (for status lines and logs)."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: max(0, limit - 1)].rstrip() + "…"


def _no_ai_credits(stage: StageConfig) -> StageConfig:
    """agy candidates always run with Google AI credits off (``useG1Credits: false``)."""
    if stage.provider != "agy":
        return stage
    extra = dict(stage.extra_settings or {})
    if extra.get("useG1Credits") is False:
        return stage
    extra["useG1Credits"] = False
    return replace(stage, extra_settings=extra)


# Failure kinds after which the runner has already tried every account of the provider:
# another attempt of the same provider in this stage cannot help.
_PROVIDER_DEAD_KINDS: frozenset[str] = F.ACCOUNT_KINDS | {F.CLI_MISSING}
# Failure kinds the runner does not retry itself but a fresh run of the same candidate may fix.
_PIPELINE_RETRY_KINDS: frozenset[str] = frozenset({F.READONLY_VIOLATION})


class _HarnessProblem(ValueError):
    """A stage attempt the CLI finished but the harness rejects (no usable output...)."""


def _stopping(cancel_event: threading.Event | None, meta: dict[str, Any] | None = None) -> bool:
    """Stop pressed, client gone, server shutting down, or the runner reported a cancel."""
    if cancel_event is not None and cancel_event.is_set():
        return True
    if procs.shutting_down():
        return True
    return bool(meta) and meta.get("outcome") == "cancelled"


def _attempt_policy(exc: BaseException) -> tuple[str, bool, bool, bool]:
    """``(kind, retry_same_candidate, provider_dead, fallback_ok)`` for a failed stage attempt.

    The runner already retried the provider's other accounts (quota/auth/rate), a missing
    resume session, and one crash/stall/empty answer before it raised, so the pipeline only
    retries the same candidate for failures the runner leaves alone (a read-only stage that
    edited files) or for problems it found itself (harness errors, no usable output).
    """
    kind = F.failure_kind_of(exc)
    if not isinstance(exc, StageFailure):
        if isinstance(exc, FileNotFoundError):
            return F.CLI_MISSING, False, True, True
        return kind, True, False, True
    return kind, kind in _PIPELINE_RETRY_KINDS, kind in _PROVIDER_DEAD_KINDS, F.should_fallback(exc)


def _attempt_reason(exc: BaseException) -> str:
    """One line (secrets masked) saying why a stage attempt failed."""
    if isinstance(exc, StageFailure):
        text = str(exc) or exc.summary()
        if exc.attempts > 1:
            text = f"{text.rstrip('. ')} ({exc.attempts} tries)"
        return _short(text, 300)
    text = F.redact(str(exc) or type(exc).__name__)
    if isinstance(exc, (FileNotFoundError, ValueError)):
        return _short(text, 300)
    return _short(f"harness error {type(exc).__name__}: {text}", 300)


def _mid_answer_note(stage_name: str, provider: str, why: str) -> str:
    why = F.one_line(why.replace("⟳", "").strip(), 200).rstrip(" .…")
    return f"\n\n⚠ {stage_name} ({provider}) stopped mid-answer{': ' + why if why else ''}. Its answer starts over below.\n\n"


@dataclass
class _RunOptions:
    """How one request runs: routing role, resume point, bookkeeping ids."""

    model: str = ""
    chat_role: str = ""
    fingerprint: str = ""
    run_id: str = ""
    force_tree: bool = False
    gate_only: bool = False  # main chat: the gate answers, dev tasks get the route question
    route_task: str = ""  # task text the route question names
    resume: dict[str, Any] | None = None
    restart: bool = False
    gate_note: str = ""
    offer_line: str = ""  # appended once to a gate answer: the last tree turn can be resumed


def _provider_session_key(provider: str, mode: str) -> str:
    """Isolate gate/plan/review CLI sessions from exec so sandboxes and efforts never bleed."""
    norm_mode = (mode or "exec").strip().lower()
    if norm_mode == "exec":
        return provider
    return f"{provider}:{norm_mode}"


_READ_ONLY_RULE = (
    "Operate strictly in READ-ONLY mode: never create, edit, move or delete files, never run git "
    "commands that change anything, and never read credential, token, account or `.env` files. "
    "The harness checks the workspace after you and fails this stage if anything changed."
)


def _build_gate_prompt(
    user_prompt: str,
    *,
    force_qa: bool = False,
    image_root: Path | str = "/workspace/v3",
    context_note: str = "",
) -> str:
    fmt_rule = (
        "Formatting: Write file and code references in plain backticks (e.g. `cdp.py`), "
        f"NEVER as markdown file:// links. Only use `![alt]({image_root}/path.png)` when displaying an image."
    )
    note_lines = ["", context_note.strip()] if context_note.strip() else []
    if force_qa:
        lines = [
            "You are the Front-Door Q&A & Repo Memory Concierge for software development.",
            _READ_ONLY_RULE,
            "Inspect the workspace (`CLAUDE.md`, `AGENTS.md`, docs, `git log`, relevant source files) as needed so your answer is grounded in exact repo state.",
            fmt_rule,
            f"Answer the user directly and concisely. NEVER output `{FORWARD_MARKER}`.",
            *note_lines,
            "",
            "User Request:",
            user_prompt,
        ]
        return "\n".join(lines)

    lines = [
        "You are Stage 1 (Front-Door Q&A & Memory Gate) of a multi-stage software engineering pipeline.",
        _READ_ONLY_RULE,
        "",
        "STEP 1 — INSTANT ROUTING CHECK (decide BEFORE calling any tools):",
        "Classify the user's latest message into (A) or (B):",
        "(A) Implementation / coding / bugfix / UI / refactor / config / test / deploy request — including short approvals like 'yes build it', 'apply that fix', or 'do it', and answers to a question the Planner asked.",
        "(B) Catch-up question, repo/history memory lookup ('how did we build X?', 'what changed?', 'did it pass?', 'remind me'), status check, or architectural discussion where no file changes are requested yet.",
        "When unsure between (A) and (B), choose (A).",
        "",
        "Rules:",
        f"- If (A): DO NOT read files or run any tools. Immediately output ONLY `{FORWARD_MARKER}` and stop.",
        f"- If (B): Inspect workspace files, docs (`CLAUDE.md`, `AGENTS.md`), or `git log` read-only as needed for accuracy, then answer the user directly and concisely. Do NOT output `{FORWARD_MARKER}`.",
        f"- {fmt_rule}",
        *note_lines,
        "",
        "User Request:",
        user_prompt,
    ]
    return "\n".join(lines)


def _build_planner_prompt(
    user_prompt: str,
    forbidden_prefixes: list[str],
    *,
    fanout_max: int = 0,
) -> str:
    lines = [
        "You are Stage 1 (Planner) of a 3-stage software engineering pipeline.",
        "Operate in READ-ONLY planning mode. Inspect the relevant codebase files and produce a",
        "concrete, actionable implementation plan for the Executor stage.",
        _READ_ONLY_RULE,
        "",
        "Requirements for your plan:",
        "1. Summarize the goal and exact files/symbols to inspect or change.",
        "2. Provide ordered, unambiguous implementation steps and key edge cases.",
        "3. Define concrete verification / test checks for the Reviewer stage.",
        f"4. ONLY if critical user clarification is strictly required before writing code, output "
        f"`{QUESTION_MARKER}` followed by concise, specific questions and stop.",
    ]
    step = 5
    if forbidden_prefixes:
        lines.append(
            f"{step}. Forbidden paths (must NEVER be modified or deleted): "
            + ", ".join(forbidden_prefixes)
        )
        step += 1
    if fanout_max >= 2:
        lines.extend(fanout.planner_instructions(step, fanout_max))
    lines.extend(["", "User Request:", user_prompt])
    return "\n".join(lines)


_HARNESS_GIT_RULE = (
    "Git: this chat works in its own git worktree of a repository other chats use at the same time. "
    "Do NOT run git commit, push, checkout, switch, restore, rebase, reset, merge, cherry-pick, "
    "branch, tag, stash, worktree, gc or prune commands; the harness commits and lands your changes. "
    "Never use `git stash`: the stash is shared by every chat's worktree, so it can move another "
    "chat's edits into yours. Read-only git (status, diff, log, show, blame) is fine."
)


def _build_executor_prompt(
    user_prompt: str,
    plan_path: Path | None,
    plan_text: str,
    forbidden_prefixes: list[str],
    *,
    harness_commits: bool = False,
) -> str:
    lines = [
        "You are Stage 2 (Executor) of a 3-stage software engineering pipeline.",
        "Implement the approved plan thoroughly in the workspace using your native tools",
        "(and parallel subagents where appropriate for independent tasks).",
    ]
    if forbidden_prefixes:
        lines.append(
            "Forbidden paths (do NOT create, edit, or delete): " + ", ".join(forbidden_prefixes)
        )
    if harness_commits:
        lines.append(_HARNESS_GIT_RULE)
    lines.extend(["", "Original User Request:", user_prompt])
    if plan_path is not None:
        lines.extend(["", f"Stage 1 Plan File: {plan_path}"])
    if plan_text.strip():
        lines.extend(["", "Stage 1 Plan:", _truncate(plan_text.strip(), _MAX_PLAN_INLINE_CHARS)])
    lines.extend(
        [
            "",
            "Execute the edits cleanly and conclude with a concise summary of files changed "
            "and any local checks performed.",
        ]
    )
    return "\n".join(lines)


def _build_reviewer_prompt(
    user_prompt: str,
    plan_path: Path | None,
    plan_text: str,
    exec_summary: str,
    git_snapshot: str,
    test_commands: list[str],
    forbidden_prefixes: list[str],
    reverted_paths: list[str],
    *,
    harness_commits: bool = False,
    image_root: Path | str = "/workspace/v3",
    test_feedback: str = "",
    known_problems: list[str] | None = None,
    test_notes: list[str] | None = None,
) -> str:
    lines = [
        "You are Stage 3 (Reviewer & Tester) of a 3-stage software engineering pipeline.",
        "Review every changed line against the user request and Stage 1 plan, run tests/checks,",
        "fix any bugs, edge cases, or regressions directly, and re-verify until clean.",
    ]
    if forbidden_prefixes:
        lines.append(
            "Forbidden paths (do NOT create, edit, or delete): " + ", ".join(forbidden_prefixes)
        )
    if harness_commits:
        lines.append(_HARNESS_GIT_RULE)
    if reverted_paths:
        lines.append(
            "Note: The harness automatically reverted unauthorized modifications to forbidden "
            "paths after Stage 2: " + ", ".join(reverted_paths)
        )

    lines.extend(["", "Original User Request:", user_prompt])
    if plan_path is not None:
        lines.extend(["", f"Stage 1 Plan File: {plan_path}"])
    if plan_text.strip():
        lines.extend(["", "Stage 1 Plan:", _truncate(plan_text.strip(), _MAX_PLAN_INLINE_CHARS)])
    if exec_summary.strip():
        lines.extend(
            [
                "",
                "Stage 2 Executor Summary:",
                _truncate(exec_summary.strip(), _MAX_EXEC_SUMMARY_CHARS),
            ]
        )

    lines.extend(["", "Current Workspace Diff Snapshot:", git_snapshot])

    if known_problems:
        lines.append("")
        lines.append(
            "Problems the harness recorded for this chat's unlanded work (landing stays blocked until a "
            "review passes with them resolved; check each one, and FAIL if any is still true):"
        )
        for problem in known_problems[:12]:
            lines.append(f"- {_short(problem, 400)}")

    if test_commands:
        lines.append("")
        lines.append(
            "Configured Test / Verification Commands (run them; the harness also runs every one of them "
            "itself after you finish, and a failure fails the turn):"
        )
        for cmd in test_commands:
            lines.append(f"- `{cmd}`")
    if test_notes:
        lines.append("")
        lines.append(
            "Test failures the harness found on this chat's base as well (it re-ran them on the commit "
            "this chat forked from). They are not counted against this change while it adds nothing new "
            "to their output; any new failure line, or a changed count in a summary, fails the turn:"
        )
        for note in test_notes[:8]:
            lines.append(f"- {_short(note, 600)}")
    if test_feedback.strip():
        lines.extend(["", test_feedback.strip()])

    lines.extend(
        [
            "",
            "Formatting: Write file and code references in plain backticks (e.g. `cdp.py`), "
            f"NEVER as markdown file:// links. Only use `![alt]({image_root}/path.png)` when displaying an image.",
            "Conclude with a clear, factual final response summarizing:",
            "- What was implemented or fixed",
            "- Verification commands run and their exact results",
            "- Any remaining risks or follow-ups (if any)",
            "",
            "Verdict (REQUIRED): the very last line of your response must be exactly",
            f"`{landing.REVIEW_MARKER} PASS` when the request is fully implemented and every check passes, or",
            f"`{landing.REVIEW_MARKER} FAIL — <short reason>` otherwise. Nothing may follow that line;",
            "a missing verdict line counts as FAIL.",
        ]
    )
    return "\n".join(lines)


def _extract_user_question(plan_text: str) -> str:
    idx = plan_text.find(QUESTION_MARKER)
    if idx == -1:
        return plan_text.strip()
    after = plan_text[idx + len(QUESTION_MARKER) :].strip()
    if after:
        return after
    return plan_text.replace(QUESTION_MARKER, "").strip()


# Why the lander answered 'conflict' (its result fields reason / base_sha / from_sha / refreshed):
# kept for the chat's latest 'conflict' answer only.
_LAND_CONFLICT_FIELDS = ("land_reason", "land_base_sha", "land_from_sha", "land_refreshed")
_LAND_CONFLICT_REASONS = ("merge", "held", "push")


@dataclass
class _ChatTurn:
    """Per-request state for a chat running under ``worktree_isolation``."""

    session_id: str
    slug: str
    branch: str
    worktree_path: Path
    main_dir: Path
    cwd: Path
    base_branch: str = ""
    holds_writer: bool = False  # this turn holds the chat's writer lock (until it ends)
    bookkept: bool = False  # late lander answers / refresh / re-queue handled under the writer lock
    in_worktree: bool = False  # working (and allowed to write) in the chat's worktree
    fork_sha: str = ""
    turn_start_sha: str = ""
    wrote: bool = False
    completed: bool = False
    review_line: str | None = None  # None = no review yet; "" = writes since the last review
    land_blockers: list[str] = field(default_factory=list)  # reasons that force verdict FAIL
    merge_conflicts: dict[str, str] = field(default_factory=dict)  # path -> digest right after merge-back
    stash_token: Any = None
    run_id: str = ""  # the request's run id (matches the chat's turn record while this turn owns it)
    exec_ran: bool = False  # a writing Executor stage finished in this turn (a resumed run restores it)
    commit_done: bool = False  # the commit/land step ran to a decision (committed, nothing to commit...)
    land_status: str = ""  # the lander's answer for this turn's latest commit ("" = none received)
    refork_checked: bool = False  # the pre-write rebuild check ran in this turn (once per turn)
    refork_stuck: str = ""  # an interrupted rebuild left the branch in an unknown state: nothing writes
    # Rebuilt files the base's ignore rules hide, as the last Reviewer was shown them (path ->
    # content digest): only these are staged again at the commit without forcing FAIL.
    refork_seen: dict[str, str] = field(default_factory=dict)


class HarnessOrchestrator:
    """Orchestrates single-model native CLI turns and multi-stage Agent Tree pipelines."""

    def __init__(
        self,
        cfg: HarnessConfig,
        pool: AccountPool,
        session_store: SessionStore | None = None,
    ) -> None:
        self.cfg = cfg
        self.pool = pool
        self.sessions = session_store or SessionStore(cfg.sessions_state_path)
        self._created_ts = int(time.time())
        self._turns_lock = threading.Lock()
        self._active_turns: dict[str, int] = {}
        self._prep_locks: dict[str, threading.Lock] = {}
        self._land_locks: dict[str, threading.Lock] = {}
        # (fork commit, test command) → its result on a clean checkout of that commit.
        self._baseline_results: dict[tuple[str, str], dict[str, Any]] = {}
        # One writing turn per chat: held from entering the chat worktree until the turn ends.
        self._writer_locks: dict[str, threading.Lock] = {}
        # Serializes repo-level git admin (worktree add/remove, branch -D) across chats.
        self._git_admin_lock = threading.Lock()
        self._stash_watch = landing.StashWatch()
        # Temporary parallel-branch worktrees in use right now (never swept).
        self._active_branch_wts: set[Path] = set()
        # Chats with a pipeline/single-model run in progress (read-only checks in a shared
        # checkout only fail a stage when no other chat could have changed the files).
        self._running_chats: dict[str, int] = {}
        self._shutting_down = False
        self.turn_states = TurnStateStore(cfg.turns_state_dir)
        self.interrupted_on_boot = self._mark_interrupted_turns()

    def list_models(self) -> list[dict[str, Any]]:
        """Return OpenAI /v1/models compatible descriptors for pipelines and single models."""
        models: list[dict[str, Any]] = []
        for pipeline_id in self.cfg.pipelines:
            models.append(
                {
                    "id": pipeline_id,
                    "object": "model",
                    "created": self._created_ts,
                    "owned_by": "harness-tree",
                }
            )
        for model_id, stage in self.cfg.single_models.items():
            models.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": self._created_ts,
                    "owned_by": stage.provider,
                }
            )
        context_length = int(self.cfg.context_length or 0)
        if context_length > 0:
            for entry in models:
                entry["context_length"] = context_length
        return models

    # ------------------------------------------------------------ turn records / restarts

    def _mark_interrupted_turns(self) -> list[str]:
        """Turns recorded as running belong to a harness process that is gone: mark them interrupted."""
        marked: list[str] = []
        for record in self.turn_states.all_records():
            if record.get("status") != TURN_RUNNING:
                continue
            chat = str(record.get("chat") or "")
            self.turn_states.update(
                chat,
                status=TURN_INTERRUPTED,
                error="the harness restarted while this turn was running",
                interrupted_at=time.time(),
                interrupt_undone=False,
            )
            marked.append(chat)
        if marked:
            self._log(f"marked {len(marked)} in-flight turn(s) interrupted after a restart: {', '.join(marked)}")
        return marked

    def begin_shutdown(self) -> None:
        """Turns stopped from now on are recorded as interrupted (resumable), not cancelled."""
        self._shutting_down = True

    def shutdown(self, timeout_s: float = 8.0) -> int:
        """Process exit: mark running turns interrupted, then kill every agent CLI tree still alive.

        Running turns see the runner's shutdown flag as a cancel: their stage ends, the chat's
        worktree goes back to the last finished stage and the turn record says ``interrupted``,
        so ``continue`` resumes it after the restart. Returns the number of CLI trees killed.
        Only for the server's exit path: the runner refuses to start CLIs afterwards.
        """
        self.begin_shutdown()
        killed = terminate_all_cli("harness shutdown")
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while time.monotonic() < deadline:
            with self._turns_lock:
                busy = any(count > 0 for count in self._running_chats.values())
            if not busy:
                break
            time.sleep(0.1)
        return killed

    @staticmethod
    def _log(message: str) -> None:
        try:
            print(f"[harness-tree] {message}", file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass

    def turn_status_line(self, chat_key: str) -> str:
        """``Stage 3/4 · Executor, 12 min`` for a chat's running (or last) tree turn."""
        record = self.turn_states.load(chat_key)
        if not record:
            return ""
        parts: list[str] = []
        if record.get("stage_name"):
            parts.append(
                f"Stage {int(record.get('stage_idx', 0)) + 1}/{record.get('total_stages', '?')} · {record['stage_name']}"
            )
        started = float(record.get("started") or 0)
        if started:
            minutes = int(max(0.0, time.time() - started) // 60)
            parts.append(f"{minutes} min")
        return ", ".join(parts)

    # ------------------------------------------------------------ per-chat worktree isolation

    def _isolation_active(self) -> bool:
        return bool(self.cfg.worktree_isolation) and (self.cfg.workspace_dir / ".git").exists()

    def _land_mode(self) -> str:
        mode = str(self.cfg.land_mode or "off").strip().lower()
        return mode if mode in {"auto", "branch"} else "off"

    def _resolve_cwd(self, session_id: str) -> tuple[Path, str]:
        """Working directory for non-isolated turns (isolated turns use ``_ChatTurn.cwd``)."""
        del session_id
        base_cwd = self.cfg.workspace_dir
        if self.cfg.worktree_isolation and not (base_cwd / ".git").exists():
            return base_cwd, (
                f"\n⚠ worktree_isolation is on but {base_cwd} is not a git repository; "
                "running in place\n"
            )
        return base_cwd, ""

    def _keyed_lock(self, table: dict[str, threading.Lock], key: str) -> threading.Lock:
        with self._turns_lock:
            lock = table.get(key)
            if lock is None:
                lock = threading.Lock()
                table[key] = lock
            return lock

    def _session_active(self, session_id: str) -> bool:
        with self._turns_lock:
            return self._active_turns.get(session_id, 0) > 0

    def _open_turn(self, session_id: str) -> _ChatTurn:
        with self._turns_lock:
            self._active_turns[session_id] = self._active_turns.get(session_id, 0) + 1
        slug = _chat_slug(session_id)
        main_dir = self.cfg.workspace_dir
        return _ChatTurn(
            session_id=session_id,
            slug=slug,
            branch=f"{landing.BRANCH_PREFIX}{slug}",
            worktree_path=self.cfg.resolved_worktree_root / slug,
            main_dir=main_dir,
            cwd=main_dir,
        )

    def _close_turn(self, turn: _ChatTurn) -> None:
        if turn.stash_token is not None:
            self._stash_watch.end(turn.stash_token)
            turn.stash_token = None
        if turn.holds_writer:
            turn.holds_writer = False
            self._keyed_lock(self._writer_locks, turn.session_id).release()
        with self._turns_lock:
            count = self._active_turns.get(turn.session_id, 1) - 1
            if count <= 0:
                self._active_turns.pop(turn.session_id, None)
            else:
                self._active_turns[turn.session_id] = count

    def _record_worktree(self, record: dict[str, str]) -> Path | None:
        """The chat's registered worktree if it lives under worktree_root and exists on disk."""
        raw = str(record.get("worktree", "")).strip()
        if not raw:
            return None
        path = Path(raw)
        root = self.cfg.resolved_worktree_root
        try:
            inside = path.resolve().is_relative_to(root.resolve())
        except OSError:
            inside = False
        if not inside or not path.is_dir() or not (path / ".git").exists():
            return None
        return path

    def _acquire_writer(
        self, turn: _ChatTurn, cancel_event: threading.Event | None
    ) -> Generator[StreamDelta, None, bool]:
        """Become the only turn of this chat that works in its worktree (queues behind an older turn).

        Held until the turn ends, so two requests of one chat never edit, commit or land the
        same worktree at the same time.
        """
        if turn.holds_writer:
            return True
        lock = self._keyed_lock(self._writer_locks, turn.session_id)
        if not lock.acquire(blocking=False):
            yield StreamDelta(
                reasoning="\n⏳ An earlier turn of this chat is still working in its worktree; waiting for it to finish...\n"
            )
            started = time.monotonic()
            next_keepalive = started + _LAND_KEEPALIVE_S
            while not lock.acquire(timeout=0.25):
                if cancel_event is not None and cancel_event.is_set():
                    return False
                now = time.monotonic()
                if now >= next_keepalive:
                    next_keepalive = now + _LAND_KEEPALIVE_S
                    yield StreamDelta(
                        reasoning=f"\n… still waiting for this chat's earlier turn ({int(now - started)} s)\n"
                    )
        turn.holds_writer = True
        return True

    def _enter_worktree(self, turn: _ChatTurn, worktree: Path) -> None:
        """Make ``worktree`` the turn's working directory (caller holds the chat's writer lock)."""
        turn.worktree_path = worktree
        turn.cwd = worktree
        turn.in_worktree = True
        turn.turn_start_sha = landing.rev_parse(worktree, "HEAD")
        if turn.stash_token is None:
            turn.stash_token = self._stash_watch.begin(worktree)

    def _apply_land_result(self, session_id: str, result: dict[str, Any], *, superseded: bool = False) -> None:
        """Record a lander answer. ``superseded``: it answers an older head than the chat's newest commit."""
        status = str(result.get("status") or "").strip()
        if status not in landing.LAND_RESULT_STATUSES:
            status = "error"
        head = str(result.get("head_sha") or "")
        fields = {
            "land_message": str(result.get("message") or "")[:500],
            "landed_sha": str(result.get("landed_sha") or ""),
            "land_head": head,
        }
        if not superseded:
            fields["last_land_status"] = status
            fields["land_intent"] = ""
            # Why it conflicted and what the lander compared (a rebuild uses exactly that). An
            # answer without them (an older lander) or with malformed ones never rebuilds.
            if status == "conflict":
                reason = str(result.get("reason") or "").strip()
                base_sha = str(result.get("base_sha") or "").strip()
                from_sha = str(result.get("from_sha") or "").strip()
                fields.update(
                    land_reason=reason if reason in _LAND_CONFLICT_REASONS else "",
                    land_base_sha=base_sha if landing.is_full_sha(base_sha) else "",
                    land_from_sha=from_sha if landing.is_full_sha(from_sha) else "",
                    land_refreshed="1" if result.get("refreshed") in (True, "true", "1") else "",
                )
            else:
                fields.update({name: "" for name in _LAND_CONFLICT_FIELDS})
        if status == "landed":
            # fork..head is on the base branch now; later diffs must start after it.
            fields["fork_sha"] = head
            # A rebuild's state goes once a commit made after it has landed, also when that
            # answer arrives late, for an older head than the chat's newest commit. Never
            # mid-apply or mid-restore: the recovery at the next attach needs it.
            record = self.sessions.get(session_id)
            if record.get("refork_state") not in _REFORK_UNFINISHED and (
                not superseded or self._landed_after_rebuild(record, head)
            ):
                fields.update({name: "" for name in _REFORK_FIELDS})
        self.sessions.update(session_id, **fields)

    def _landed_after_rebuild(self, record: dict[str, Any], head: str) -> bool:
        """True when ``head`` (a landed commit) was made after the chat's rebuild: it descends
        from the base the branch was rebuilt on. False without a rebuild state."""
        tip = str(record.get("refork_tip") or "")
        if not tip or not head or head == tip:
            return False
        worktree = self._record_worktree(record)
        return worktree is not None and landing.is_ancestor(worktree, tip, head)

    def _absorb_land_result(self, turn: _ChatTurn, result: dict[str, Any], prev_verdict: str = "") -> str:
        """Apply a lander answer for this chat's newest head or an earlier one; returns the outcome text.

        Returns "" for answers that are stale (already applied, or for a head this chat's
        branch no longer contains).
        """
        res_head = str(result.get("head_sha") or "")
        if not res_head:
            return ""
        record = self.sessions.get(turn.session_id)
        cur_head = record.get("head_sha", "")
        base = record.get("base_branch") or turn.base_branch or "base"
        if res_head == cur_head:
            if record.get("last_land_status") not in {"queued", "committed"}:
                return ""
            self._apply_land_result(turn.session_id, result)
            verdict = record.get("verdict", "")
        else:
            worktree = self._record_worktree(record)
            if worktree is None or not cur_head or not landing.is_ancestor(worktree, res_head, cur_head):
                return ""
            fork = record.get("fork_sha", "")
            if fork and landing.is_ancestor(worktree, res_head, fork):
                return ""  # the fork already moved past this head
            self._apply_land_result(turn.session_id, result, superseded=True)
            verdict = prev_verdict
        return landing.land_outcome_text(result, base=base, branch=turn.branch, verdict=verdict)

    def _reconcile_land_result(self, turn: _ChatTurn) -> Iterator[StreamDelta]:
        """Pick up a lander answer that arrived after the turn that queued it stopped waiting.

        The caller holds the chat's writer lock, so no other turn of this chat waits on that file.
        """
        res_path = landing.result_path(self.cfg.land_queue_dir, turn.slug)
        if not res_path.is_file():
            return
        result = landing.read_json(res_path)
        if result is None:
            return
        text = self._absorb_land_result(turn, result)
        if text:
            yield StreamDelta(reasoning=f"\n⎇ Previous turn: {text}\n")
        landing.unlink_quiet(res_path)

    def _prepare_turn(self, turn: _ChatTurn) -> Iterator[StreamDelta]:
        """Attach the chat's worktree; land bookkeeping only while no other turn of this chat writes."""
        lock = self._keyed_lock(self._writer_locks, turn.session_id)
        if lock.acquire(blocking=False):
            turn.holds_writer = True
            yield from self._attach_worktree(turn)
            return
        # An earlier turn of this chat is working in the worktree: read-only use (gate / Q&A)
        # until this turn needs to write, then `_ensure_turn_worktree` queues behind it.
        worktree = self._record_worktree(self.sessions.get(turn.session_id))
        turn.cwd = worktree if worktree is not None else turn.main_dir

    def _attach_worktree(self, turn: _ChatTurn) -> Iterator[StreamDelta]:
        """Reconcile late lander answers, refresh after a landing and enter the worktree (writer lock held)."""
        turn.bookkept = True
        with self._keyed_lock(self._prep_locks, turn.session_id):
            # Before anything else: a rebuild a hard kill cut short is finished or undone.
            yield from self._refork_recover(turn)
            if turn.refork_stuck:
                turn.cwd = turn.main_dir
                return
            yield from self._reconcile_land_result(turn)
            record = self.sessions.get(turn.session_id)
            worktree = self._record_worktree(record)
            if worktree is None:
                turn.cwd = turn.main_dir
                return

            turn.worktree_path = worktree
            turn.branch = record.get("branch") or turn.branch
            turn.base_branch = record.get("base_branch") or landing.resolve_base_branch(
                turn.main_dir, self.cfg.base_branch
            )
            # An agent of an earlier turn may have left the worktree on another branch.
            yield from self._reattach(turn, worktree, "an earlier turn")
            if record.get("last_land_status") == "landed":
                yield from self._refresh_landed_worktree(turn, record)
            # A 'conflict' left by an earlier turn is rebuilt only right before this turn's
            # writing stages run (`_refork_before_write`), never for gate answers, read-only
            # turns or the commit of a resumed, already reviewed turn.
            yield from self._requeue_committed(turn)
            turn.fork_sha = self.sessions.get(turn.session_id).get("fork_sha", "")
            self._enter_worktree(turn, worktree)
            yield from self._undo_interrupted_stage(turn)

    def _refresh_landed_worktree(self, turn: _ChatTurn, record: dict[str, str]) -> Iterator[StreamDelta]:
        worktree = turn.worktree_path
        dirty = landing.dirty_paths(worktree)
        if dirty is None or dirty:
            return
        if landing.current_branch(worktree) != turn.branch:
            return
        landed_sha = record.get("landed_sha", "")
        landed_local = landing.rev_parse(worktree, landed_sha) if landed_sha else ""
        if not landed_local:
            # The lander landed on GitHub but this repo never saw the commit (its origin/<base>
            # is stale): resetting would drop the chat's own landed work from its tree. Keep the
            # branch; fork_sha already points at the landed head.
            if record.get("refresh_note") != landed_sha:
                self.sessions.update(turn.session_id, refresh_note=landed_sha)
                yield StreamDelta(
                    reasoning=(
                        f"\n⚠ {turn.branch} kept as is: landed commit {landed_sha[:7] or '(unknown)'} is not in "
                        f"this repository yet (origin/{turn.base_branch} not updated)\n"
                    )
                )
            return
        label, target = landing.base_start_point(turn.main_dir, turn.base_branch)
        if not target or not landing.is_ancestor(worktree, landed_local, target):
            label, target = landed_local[:12], landed_local
        head = landing.rev_parse(worktree, "HEAD")
        land_head = record.get("land_head") or record.get("head_sha", "")
        # Only drop commits that are already landed (or already contained in the target).
        if head != land_head and not landing.is_ancestor(worktree, head, target):
            return
        if head != target:
            ok, err = landing.reset_worktree(worktree, target)
            if not ok:
                yield StreamDelta(reasoning=f"\n⚠ Could not refresh {turn.branch}: {err}\n")
                return
            yield StreamDelta(
                reasoning=f"\n↻ {turn.branch} refreshed to {label} ({target[:7]}) after landing\n"
            )
        turn.fork_sha = target
        self.sessions.update(turn.session_id, fork_sha=target)

    def _requeue_committed(self, turn: _ChatTurn) -> Iterator[StreamDelta]:
        """Queue a reviewed commit an earlier turn made but never handed to the lander."""
        mode = self._land_mode()
        if mode == "off":
            return
        record = self.sessions.get(turn.session_id)
        head = record.get("head_sha", "")
        if (
            record.get("last_land_status") != "committed"
            or record.get("land_intent") not in {"auto", "branch"}
            or not head
            or landing.rev_parse(turn.worktree_path, "HEAD") != head
        ):
            return
        queue_dir = self.cfg.land_queue_dir
        if landing.request_path(queue_dir, turn.slug).is_file() or landing.result_path(queue_dir, turn.slug).is_file():
            return
        title = landing.run_git(turn.worktree_path, "log", "-1", "--format=%s", head).stdout.strip()
        request = landing.build_land_request(
            slug=turn.slug,
            worktree=turn.worktree_path,
            branch=turn.branch,
            base=turn.base_branch,
            fork_sha=record.get("fork_sha", "") or turn.fork_sha,
            head_sha=head,
            verdict=record.get("verdict", ""),
            mode=mode,
            title=title or _commit_subject(""),
        )
        try:
            landing.write_json_atomic(landing.request_path(queue_dir, turn.slug), request)
        except OSError as exc:
            yield StreamDelta(reasoning=f"\n⚠ Could not re-queue landing of {head[:7]}: {exc}\n")
            return
        self.sessions.update(turn.session_id, last_land_status="queued", land_intent="")
        yield StreamDelta(
            reasoning=(
                f"\n⎇ Re-queued landing of {head[:7]} on {turn.branch} "
                "(an earlier turn committed it but never queued it)\n"
            )
        )

    def _adoptable_worktree(self, turn: _ChatTurn) -> bool:
        """True if ``<worktree_root>/<slug>`` already is this repo's worktree on ``hermes/<slug>``."""
        path = turn.worktree_path
        if not path.is_dir() or not (path / ".git").exists():
            return False
        if landing.current_branch(path) != turn.branch:
            return False
        return landing.git_common_dir(path) == landing.git_common_dir(turn.main_dir)

    def _ensure_turn_worktree(
        self, turn: _ChatTurn, cancel_event: threading.Event | None = None
    ) -> Generator[StreamDelta, None, bool]:
        """Move the turn into the chat's own worktree, creating it on first write."""
        if turn.in_worktree:
            return True
        if not (yield from self._acquire_writer(turn, cancel_event)):
            return False
        if not turn.bookkept:
            yield from self._attach_worktree(turn)
            if turn.in_worktree:
                return True
        if turn.refork_stuck:
            yield StreamDelta(
                is_error=True,
                error_text=f"Worktree isolation: {turn.branch} was left mid-rebuild; nothing runs in it until it is fixed.",
            )
            return False
        with self._keyed_lock(self._prep_locks, turn.session_id):
            record = self.sessions.get(turn.session_id)
            existing = self._record_worktree(record)
            if existing is not None:
                turn.branch = record.get("branch") or turn.branch
                turn.base_branch = record.get("base_branch") or landing.resolve_base_branch(
                    turn.main_dir, self.cfg.base_branch
                )
                turn.fork_sha = record.get("fork_sha", "")
                yield from self._reattach(turn, existing, "an earlier turn")
                self._enter_worktree(turn, existing)
                yield from self._undo_interrupted_stage(turn)
                return True
            removed = self._cleanup_stale_worktrees(skip_session=turn.session_id)
            if removed:
                yield StreamDelta(
                    reasoning="\n🧹 Removed landed chat worktrees idle >14 days: "
                    + ", ".join(removed)
                    + "\n"
                )
            base = landing.resolve_base_branch(turn.main_dir, self.cfg.base_branch)
            label, start_sha = landing.base_start_point(turn.main_dir, base)
            if not start_sha:
                yield StreamDelta(
                    is_error=True,
                    error_text=(
                        f"Worktree isolation: base branch {base!r} not found in "
                        f"{turn.main_dir} (neither origin/{base} nor {base})."
                    ),
                )
                return False
            if not landing.valid_branch_name(turn.main_dir, turn.branch):
                yield StreamDelta(
                    is_error=True,
                    error_text=f"Worktree isolation: invalid branch name {turn.branch!r}.",
                )
                return False
            _ensure_git_exclude(turn.main_dir, ".harness_tree/")
            # A worktree left by a restart or a lost sessions.json is re-adopted, never recreated.
            adopted = self._adoptable_worktree(turn)
            branch_existed = adopted or bool(landing.rev_parse(turn.main_dir, f"refs/heads/{turn.branch}"))
            if not adopted:
                with self._git_admin_lock:
                    ok, err = landing.create_worktree(
                        turn.main_dir, turn.worktree_path, turn.branch, start_sha
                    )
                if not ok:
                    # Never fall back to the shared main checkout for writes.
                    yield StreamDelta(
                        is_error=True,
                        error_text=(
                            f"Worktree isolation: could not create {turn.worktree_path} "
                            f"on {turn.branch}: {err}"
                        ),
                    )
                    return False
            fork_sha = start_sha
            if branch_existed:
                kept = record.get("fork_sha", "")
                if kept and landing.is_ancestor(turn.worktree_path, kept, "HEAD"):
                    fork_sha = kept
                else:
                    merge_base = landing.run_git(turn.worktree_path, "merge-base", "HEAD", start_sha)
                    fork_sha = merge_base.stdout.strip() if merge_base.returncode == 0 else start_sha
            turn.base_branch = base
            turn.fork_sha = fork_sha
            lost = str(record.get("refork_backup_sha") or "") if record.get("refork_state") else ""
            if lost:
                yield StreamDelta(
                    content=(
                        f"\n\n⚠ The chat's worktree was set up again, so its unfinished rebuild is dropped; "
                        f"the chat's earlier work is commit {lost}.\n"
                    )
                )
            self.sessions.update(
                turn.session_id,
                worktree=str(turn.worktree_path),
                branch=turn.branch,
                base_branch=base,
                fork_sha=fork_sha,
                head_sha="",
                last_land_status="",
                land_intent="",
                **_refork_cleared(),
                **{name: "" for name in _LAND_CONFLICT_FIELDS},
            )
            if adopted:
                verb = "Adopted existing worktree"
            else:
                verb = "Reusing branch" if branch_existed else f"New branch from {label}"
            yield StreamDelta(
                reasoning=(
                    f"\n⎇ Chat worktree {turn.worktree_path} on {turn.branch} "
                    f"({verb}, {start_sha[:7]})\n"
                )
            )
            self._enter_worktree(turn, turn.worktree_path)
        return True

    def _cleanup_stale_worktrees(self, skip_session: str) -> list[str]:
        """Remove landed, clean chat worktrees idle for more than 14 days. Never touches dirty or unlanded work."""
        removed: list[str] = []
        now = time.time()
        for sid, record in self.sessions.snapshot().items():
            if sid == skip_session or record.get("last_land_status") != "landed":
                continue
            if not str(record.get("worktree", "")).strip():
                continue
            try:
                updated = float(record.get("updated_at") or 0)
            except ValueError:
                continue
            if updated <= 0 or now - updated < _WORKTREE_RETENTION_S:
                continue
            # Hold that chat's prep lock so a turn resuming it right now waits for us.
            prep_lock = self._keyed_lock(self._prep_locks, sid)
            if not prep_lock.acquire(blocking=False):
                continue
            try:
                if not self._session_active(sid) and self._remove_if_landed_and_clean(sid, now):
                    removed.append(Path(record.get("worktree", "")).name)
            finally:
                prep_lock.release()
        return removed

    def _remove_if_landed_and_clean(self, sid: str, now: float) -> bool:
        record = self.sessions.get(sid)  # re-read under the chat's prep lock
        if record.get("last_land_status") != "landed":
            return False
        try:
            if now - float(record.get("updated_at") or 0) < _WORKTREE_RETENTION_S:
                return False
        except ValueError:
            return False
        worktree = self._record_worktree(record)
        if worktree is None:
            return False
        dirty = landing.dirty_paths(worktree)
        if dirty is None or dirty:
            return False
        head = landing.rev_parse(worktree, "HEAD")
        base = record.get("base_branch") or landing.resolve_base_branch(
            self.cfg.workspace_dir, self.cfg.base_branch
        )
        _, target = landing.base_start_point(self.cfg.workspace_dir, base)
        if not head or not (
            head == record.get("head_sha", "") or landing.is_ancestor(worktree, head, target)
        ):
            return False
        branch = record.get("branch") or landing.current_branch(worktree)
        with self._git_admin_lock:
            ok, _ = landing.remove_worktree(self.cfg.workspace_dir, worktree, branch)
        if ok:
            self.sessions.update(sid, worktree="", branch="", fork_sha="", head_sha="")
        return ok

    def _wait_for_land_result(
        self,
        res_path: Path,
        head_sha: str,
        deadline: float,
        cancel_event: threading.Event | None,
        box: dict[str, Any],
        *,
        turn: _ChatTurn | None = None,
        prev_verdict: str = "",
    ) -> Iterator[StreamDelta]:
        """Poll for ``<slug>.result.json`` answering ``head_sha``; result goes into ``box``.

        An answer for one of this chat's earlier heads is applied (never just dropped).
        """
        started = time.monotonic()
        next_keepalive = started + _LAND_KEEPALIVE_S
        while True:
            if res_path.is_file():
                result = landing.read_json(res_path)
                if result is not None:
                    if str(result.get("head_sha") or "") == head_sha:
                        landing.unlink_quiet(res_path)
                        box["result"] = result
                        return
                    if turn is not None:
                        text = self._absorb_land_result(turn, result, prev_verdict)
                        if text:
                            yield StreamDelta(reasoning=f"\n⎇ Previous turn: {text}\n")
                    landing.unlink_quiet(res_path)
            now = time.monotonic()
            if now >= deadline or (cancel_event is not None and cancel_event.is_set()):
                return
            if now >= next_keepalive:
                next_keepalive = now + _LAND_KEEPALIVE_S
                yield StreamDelta(reasoning=f"\n… waiting for lander ({int(now - started)} s)\n")
            time.sleep(min(_LAND_POLL_INTERVAL_S, max(0.0, deadline - now)))

    def _commit_and_land(
        self,
        turn: _ChatTurn,
        model: str,
        messages: list[dict[str, Any]],
        cancel_event: threading.Event | None,
    ) -> Iterator[StreamDelta]:
        land_lock = self._keyed_lock(self._land_locks, turn.session_id)
        while not land_lock.acquire(timeout=0.25):
            if cancel_event is not None and cancel_event.is_set():
                return  # commit_done stays False: the turn stays `reviewed`, `continue` commits it
        try:
            yield from self._commit_and_land_locked(turn, model, messages, cancel_event)
        finally:
            land_lock.release()

    def _squash_base(self, turn: _ChatTurn, head_now: str, record: dict[str, str]) -> str:
        """Commit the agent's own commits are folded onto ("" when HEAD did not move)."""
        if not head_now or not turn.turn_start_sha or head_now == turn.turn_start_sha:
            return ""
        base = turn.turn_start_sha
        rec_head = record.get("head_sha", "")
        worktree = turn.worktree_path
        if (
            rec_head
            and rec_head != base
            and landing.is_ancestor(worktree, base, rec_head)
            and landing.is_ancestor(worktree, rec_head, head_now)
        ):
            base = rec_head  # never fold a harness commit of another turn into this one
        return base

    def _landing_blockers(self, turn: _ChatTurn, unmerged: list[str], fork_sha: str) -> list[str]:
        """Mechanical reasons the staged turn commit must not auto-land (verdict forced to FAIL)."""
        worktree = turn.worktree_path
        problems = list(turn.land_blockers)
        # A conflict the parallel merge-back left is unresolved while nobody changed the file
        # since (binary conflicts have no markers); other unmerged entries always count.
        unresolved = sorted(
            {path for path in unmerged if path not in turn.merge_conflicts}
            | {
                path
                for path, digest in turn.merge_conflicts.items()
                if landing.file_digest(worktree / path) == digest
            }
        )
        if unresolved:
            problems.append("unresolved merge conflicts in " + ", ".join(unresolved[:8]))
        markers = set(landing.conflict_marker_paths(worktree))
        if fork_sha:
            # A forced-FAIL commit of an earlier turn may hold markers: they must not land
            # with this one.
            markers.update(landing.conflict_marker_paths(worktree, since=fork_sha))
        if markers:
            problems.append("conflict markers left in " + ", ".join(sorted(markers)[:8]))
        record = self.sessions.get(turn.session_id)
        if record.get("refork_tip"):
            # Files the rebuild after a land conflict marked stay blockers until each changed
            # since the rebuild and has no conflict marker line of any kind or length left
            # beyond what its own versions hold (`_refork_open_conflicts`): unlike the staged
            # scan above, one kind alone counts (a half-resolved conflict, a `|||||||` section).
            still_open = self._refork_open_conflicts(turn, record)
            if still_open:
                problems.append(
                    f"conflicts from the rebuild on {turn.base_branch or 'base'} not resolved in "
                    + ", ".join(f"{path} ({why})" for path, why in still_open[:8])
                )
        if self.cfg.forbidden_prefixes and fork_sha:
            touched = [
                path
                for path in landing.staged_paths_since(worktree, fork_sha)
                if _matches_forbidden_prefix(path, self.cfg.forbidden_prefixes)
            ]
            if touched:
                problems.append(
                    f"changes since {fork_sha[:7]} touch forbidden path(s): " + ", ".join(touched[:8])
                )
        if self._stash_watch.changed(turn.stash_token):
            problems.append(
                "git stash was used in this repository during the turn (refs/stash is shared by "
                "every chat worktree, so stashed edits can move between chats)"
            )
        return problems

    def _commit_and_land_locked(
        self,
        turn: _ChatTurn,
        model: str,
        messages: list[dict[str, Any]],
        cancel_event: threading.Event | None,
    ) -> Iterator[StreamDelta]:
        worktree = turn.worktree_path
        turn.land_status = ""
        # An agent that switched branch would otherwise leave this chat uncommittable forever.
        yield from self._heal_branch(turn, worktree, "an agent")
        on_branch = landing.current_branch(worktree)
        if on_branch != turn.branch:
            turn.commit_done = True
            yield StreamDelta(
                content=(
                    f"\n\n⚠ Worktree {worktree} is on {on_branch or 'a detached HEAD'}, "
                    f"not {turn.branch}; left uncommitted\n"
                )
            )
            return

        # Answers for this chat's earlier heads that arrived while this turn ran.
        yield from self._reconcile_land_result(turn)
        record = self.sessions.get(turn.session_id)
        prev_verdict = record.get("verdict", "")

        # Rebuilt files the base's ignore rules hide must be committed too (`git add -A` skips
        # them); only what the last Reviewer saw of them goes in without forcing FAIL.
        yield from self._refork_restage_reviewed(turn)
        dirty = landing.dirty_paths(worktree)
        head_now = landing.rev_parse(worktree, "HEAD")
        if not dirty and head_now == turn.turn_start_sha:
            turn.commit_done = True
            yield from self._refork_empty(turn)
            return  # nothing changed this turn

        unmerged = landing.unmerged_paths(worktree)  # before `git add -A` marks them resolved
        err = landing.stage_changes(worktree, self._squash_base(turn, head_now, record))
        if err:
            yield StreamDelta(content=f"\n\n⚠ Could not commit on {turn.branch}: {err}\n")
            return
        # HEAD is the turn's start now and everything (agent commits included) is staged, so
        # forbidden paths an agent committed itself are visible and reverted here too.
        reverted = enforce_forbidden_paths(worktree, self.cfg.forbidden_prefixes)
        if reverted:
            notice = "🛡 Reverted forbidden path(s) before committing: " + ", ".join(reverted)
            yield StreamDelta(reasoning=f"\n{notice}\n", content=f"\n\n{notice}\n")

        fork_sha = record.get("fork_sha", "") or turn.fork_sha
        blockers = self._landing_blockers(turn, unmerged, fork_sha)
        # Problems an earlier commit of this chat was blocked by stay in force until a full
        # Executor → Reviewer pass ran again and the Reviewer, told about them, passed it.
        # A FAIL verdict resolves nothing: they stay for the next turn.
        full_pass = turn.exec_ran and turn.review_line == f"{landing.REVIEW_MARKER} PASS"
        carried = [] if full_pass else [
            b for b in _load_blockers(record.get("land_blockers")) if b not in turn.land_blockers
        ]
        blockers.extend(f"earlier turn: {b}" if not b.startswith("earlier turn: ") else b for b in carried)
        pending_blockers = list(turn.land_blockers) + carried

        if turn.review_line:
            reviewer_line = turn.review_line
        elif turn.review_line is None:
            reviewer_line = f"{landing.REVIEW_MARKER} FAIL — no Reviewer stage ran this turn"
        else:
            reviewer_line = f"{landing.REVIEW_MARKER} FAIL — files changed after the last Reviewer stage"
        verdict_line = reviewer_line
        if blockers:
            verdict_line = f"{landing.REVIEW_MARKER} FAIL — " + "; ".join(blockers)
            verdict_line = verdict_line[:300]
            yield StreamDelta(content="\n\n⚠ Verdict forced to FAIL: " + "; ".join(blockers) + "\n")
        verdict = "PASS" if verdict_line.strip() == f"{landing.REVIEW_MARKER} PASS" else "FAIL"

        user_request = _extract_user_prompt(messages, include_context=False)
        subject = _commit_subject(user_request)
        body_lines = [
            f"Chat: {turn.slug}",
            f"Pipeline: {model}",
            f"Review: {verdict_line}",
        ]
        if verdict_line != reviewer_line:
            body_lines.append(f"Reviewer: {reviewer_line}")
        head_sha, err = landing.commit_staged(
            worktree,
            subject,
            "\n".join(body_lines),
            author_name=self.cfg.git_author_name,
            author_email=self.cfg.git_author_email,
        )
        if err:
            yield StreamDelta(content=f"\n\n⚠ Could not commit on {turn.branch}: {err}\n")
            return
        if not head_sha:
            turn.commit_done = True
            yield from self._refork_empty(turn)
            return  # changes cancelled out

        mode = self._land_mode()
        self.sessions.update(
            turn.session_id,
            head_sha=head_sha,
            verdict=verdict,
            last_land_status="committed",
            land_intent=mode if mode != "off" else "",
            land_blockers=json.dumps(pending_blockers) if pending_blockers else "",
        )
        turn.turn_start_sha = head_sha
        turn.commit_done = True
        self._note_land_progress(turn, land_head=head_sha)
        if mode == "off":
            yield StreamDelta(
                content=f"\n\n⎇ Committed on {turn.branch} as {head_sha[:7]} (landing off)\n"
            )
            return

        queue_dir = self.cfg.land_queue_dir
        req_path = landing.request_path(queue_dir, turn.slug)
        res_path = landing.result_path(queue_dir, turn.slug)
        deadline = time.monotonic() + max(0.0, float(self.cfg.land_wait_s))

        # An earlier request may still be with the lander (that turn stopped waiting).
        # Let it finish first: if it lands, this request must fork from its head.
        pending = landing.read_json(req_path) if req_path.is_file() else None
        pending_head = str((pending or {}).get("head_sha") or "")
        if pending_head and pending_head != head_sha:
            yield StreamDelta(reasoning="\n⏳ Lander still busy with this chat's previous request...\n")
            box: dict[str, Any] = {}
            yield from self._wait_for_land_result(
                res_path, pending_head, deadline, cancel_event, box, turn=turn, prev_verdict=prev_verdict
            )
            if "result" in box:
                text = self._absorb_land_result(turn, box["result"], prev_verdict)
                if text:
                    yield StreamDelta(reasoning=f"\n⎇ Previous turn: {text}\n")
            if cancel_event is not None and cancel_event.is_set():
                return

        if res_path.is_file():
            # Usually an answer for the previous head that arrived after this turn began:
            # apply it (it moves fork_sha) instead of dropping it.
            earlier = landing.read_json(res_path)
            if earlier is not None:
                text = self._absorb_land_result(turn, earlier, prev_verdict)
                if text:
                    yield StreamDelta(reasoning=f"\n⎇ Previous turn: {text}\n")
            landing.unlink_quiet(res_path)
        record = self.sessions.get(turn.session_id)
        fork_sha = record.get("fork_sha", "") or turn.fork_sha
        request = landing.build_land_request(
            slug=turn.slug,
            worktree=worktree,
            branch=turn.branch,
            base=turn.base_branch,
            fork_sha=fork_sha,
            head_sha=head_sha,
            verdict=verdict,
            mode=mode,
            title=subject,
        )
        try:
            landing.write_json_atomic(req_path, request)
        except OSError as exc:
            yield StreamDelta(
                content=f"\n\n⚠ Committed {head_sha[:7]} on {turn.branch} but could not queue landing: {exc}\n"
            )
            return
        self.sessions.update(turn.session_id, last_land_status="queued", land_intent="")
        # Handed to the lander: the turn is done (a stop or hard kill during the wait below
        # changes nothing; a retry says where the work went instead of running anything again).
        self._note_land_progress(turn, land_queued=True)
        self._mark_landed_turn(turn.session_id, turn)
        yield StreamDelta(
            reasoning=(
                f"\n⎇ Committed {head_sha[:7]} on {turn.branch} ({verdict}); "
                f"land request queued ({mode} → {turn.base_branch})\n"
            )
        )

        box = {}
        yield from self._wait_for_land_result(
            res_path, head_sha, deadline, cancel_event, box, turn=turn, prev_verdict=prev_verdict
        )
        result = box.get("result")
        if result is None:
            if cancel_event is not None and cancel_event.is_set():
                return
            wait_s = int(round(float(self.cfg.land_wait_s)))
            yield StreamDelta(content=f"\n\n… Landing queued (lander did not answer in {wait_s} s)\n")
            return
        self._apply_land_result(turn.session_id, result)
        turn.land_status = str(result.get("status") or "")
        text = landing.land_outcome_text(
            result,
            base=turn.base_branch,
            branch=turn.branch,
            verdict=verdict,
        )
        yield StreamDelta(content=f"\n\n{text}\n")

    def _stage_candidates(self, stage: StageConfig) -> list[StageConfig]:
        candidates = [_no_ai_credits(stage)]
        for fb in stage.fallback_providers:
            fb_provider = str(fb.get("provider", "")).strip()
            fb_model = str(fb.get("model", "")).strip()
            if not fb_provider or not fb_model:
                continue
            if isinstance(fb.get("extra_settings"), dict):
                extra = dict(fb["extra_settings"])
            elif fb_provider == stage.provider:
                extra = dict(stage.extra_settings)
            else:
                extra = {}
            candidates.append(
                _no_ai_credits(
                    StageConfig(
                        name=str(fb.get("name") or stage.name),
                        provider=fb_provider,
                        model=fb_model,
                        effort=str(fb.get("effort") or stage.effort),
                        mode=str(fb.get("mode") or stage.mode),
                        sandbox=str(fb.get("sandbox") or stage.sandbox),
                        extra_settings=extra,
                        fallback_providers=[],
                    )
                )
            )
        return candidates

    def _candidate_attempts(self, candidates: list[StageConfig]) -> list[tuple[StageConfig, int]]:
        """Each candidate once plus ``stage_retries`` more tries, before the next fallback."""
        retries = max(0, int(self.cfg.stage_retries or 0))
        return [(cand, attempt) for cand in candidates for attempt in range(1 + retries)]

    def _stage_cfg(self, mode: str) -> HarnessConfig:
        """The config a CLI run of this stage mode sees (its own wall-clock limit)."""
        timeout = self.cfg.stage_timeout_for(mode)
        if timeout == self.cfg.turn_timeout_s:
            return self.cfg
        return replace(self.cfg, turn_timeout_s=timeout)

    def _stream_stage(
        self,
        cand: StageConfig,
        prompt: str,
        cwd: Path,
        *,
        resume_id: str,
        cancel_event: threading.Event | None,
        meta: dict[str, Any],
        preferred_slot_id: str = "",
        fresh_prompt: str | None = None,
        exclude_slot_ids: tuple[str, ...] = (),
        rollback_on_retry: bool = False,
        patch_dir: Path | None = None,
    ) -> Iterator[StreamDelta]:
        """``runner.stream_stage`` with this stage mode's wall-clock limit.

        The runner retries other accounts itself (yielding ``restart`` deltas), undoes edits a
        read-only gate/plan stage made (auto guard), and with ``rollback_on_retry`` resets a
        writing stage to its start state before each of its own retries.
        """
        return stream_stage(
            self._stage_cfg(cand.mode),
            self.pool,
            cand,
            prompt,
            cwd,
            resume_id=resume_id,
            cancel_event=cancel_event,
            preferred_slot_id=preferred_slot_id,
            fresh_prompt=fresh_prompt,
            meta=meta,
            exclude_slot_ids=tuple(exclude_slot_ids),
            rollback_on_retry=rollback_on_retry,
            patch_dir=patch_dir,
        )

    def _log_attempt(
        self,
        stage: StageConfig,
        cand: StageConfig,
        meta: dict[str, Any],
        started: float,
        outcome: str,
        *,
        branch: str = "",
    ) -> None:
        slot = str(meta.get("slot_id") or "-")
        label = f"{stage.name}/{branch}" if branch else stage.name
        self._log(
            f"stage={label!r} provider={cand.provider} model={cand.model} slot={slot} "
            f"secs={time.monotonic() - started:.1f} outcome={_short(outcome, 300)}"
        )

    def _cli_available(self, provider: str) -> bool:
        cli_bin = self.cfg.cli_command_for(provider)
        return shutil.which(cli_bin) is not None or Path(cli_bin).is_file()

    def _run_single_model(
        self,
        stage: StageConfig,
        messages: list[dict[str, Any]],
        session_id: str,
        cwd: Path,
        cancel_event: threading.Event | None,
        *,
        rollback_on_retry: bool = False,
        note: str = "",
    ) -> Iterator[StreamDelta]:
        """``note``: harness text appended to the prompt (a pending rebuild, see ``_refork_note``)."""
        session_key = _provider_session_key(stage.provider, stage.mode)
        resume_id = self.sessions.get_provider_session(session_id, session_key)
        pinned_slot = self.sessions.get_provider_session(session_id, session_key + "@slot")
        prompt = _extract_user_prompt(messages, include_context=not bool(resume_id))
        fresh_prompt = _extract_user_prompt(messages, include_context=True) if resume_id else None
        if not prompt:
            yield StreamDelta(is_error=True, error_text="Empty prompt in request messages.")
            return
        if note:
            prompt += note
            fresh_prompt = fresh_prompt + note if fresh_prompt else fresh_prompt

        captured_session_id = ""
        run_meta: dict[str, Any] = {}
        emitted_content = False
        try:
            for delta in self._stream_stage(
                stage,
                prompt,
                cwd,
                resume_id=resume_id,
                cancel_event=cancel_event,
                preferred_slot_id=pinned_slot,
                fresh_prompt=fresh_prompt,
                meta=run_meta,
                rollback_on_retry=rollback_on_retry,
            ):
                if delta.restart:
                    captured_session_id = ""
                    if emitted_content:
                        emitted_content = False
                        yield StreamDelta(content=_mid_answer_note(stage.name, stage.provider, delta.reasoning))
                if delta.session_id:
                    captured_session_id = delta.session_id
                if delta.content:
                    emitted_content = True
                yield delta
        except Exception as exc:  # noqa: BLE001 - one clear line, whatever went wrong
            if _stopping(cancel_event, run_meta):
                return
            if not isinstance(exc, (StageFailure, FileNotFoundError, ValueError)):
                self._log(f"single model {stage.name} harness error: {type(exc).__name__}: {exc}")
            text = F.describe_failure(exc, stage.name) if isinstance(exc, StageFailure) else _attempt_reason(exc)
            yield StreamDelta(is_error=True, error_text=text)
            return
        if _stopping(cancel_event, run_meta):
            return
        captured_session_id = str(run_meta.get("session_id") or captured_session_id)

        if captured_session_id:
            self.sessions.set_provider_session(session_id, session_key, captured_session_id)
            if run_meta.get("slot_id"):
                self.sessions.set_provider_session(session_id, session_key + "@slot", run_meta["slot_id"])

        if stage.mode not in {"plan", "gate"} and self.cfg.forbidden_prefixes:
            reverted = enforce_forbidden_paths(cwd, self.cfg.forbidden_prefixes)
            if reverted:
                yield StreamDelta(
                    reasoning=f"\n🛡 Reverted forbidden path(s): {', '.join(reverted)}\n"
                )

    def _build_stage_prompt(
        self,
        cand: StageConfig,
        user_prompt: str,
        *,
        plan_path: Path | None,
        plan_text: str,
        exec_summary: str,
        cwd: Path,
        last_reverted_paths: list[str],
        force_qa: bool = False,
        review_base: str = "",
        image_root: Path | None = None,
        refork_notes: dict[str, str] | None = None,
    ) -> str:
        """A parallel branch's prompt. ``refork_notes`` (mode -> text, see ``_refork_note``)
        tells plan, exec and review branches about a rebuild of the chat's branch, as the
        single-branch stage prompts are told."""
        shown_root = image_root or cwd
        if cand.mode == "gate":
            return _build_gate_prompt(user_prompt, force_qa=force_qa, image_root=shown_root)
        if cand.mode == "plan":
            prompt = _build_planner_prompt(
                user_prompt,
                self.cfg.forbidden_prefixes,
            )
        elif cand.mode == "review":
            git_snapshot = _git_change_snapshot(cwd, since=review_base)
            prompt = _build_reviewer_prompt(
                user_prompt,
                plan_path,
                plan_text,
                exec_summary,
                git_snapshot,
                self.cfg.test_commands,
                self.cfg.forbidden_prefixes,
                last_reverted_paths,
                harness_commits=self._isolation_active(),
                image_root=shown_root,
            )
        else:
            prompt = _build_executor_prompt(
                user_prompt,
                plan_path,
                plan_text,
                self.cfg.forbidden_prefixes,
                harness_commits=self._isolation_active(),
            )
        if refork_notes and cand.mode in ("plan", "exec", "review"):
            prompt += refork_notes.get(cand.mode, "")
        return prompt

    def _branch_worktree_root(self) -> Path:
        """Where temporary parallel-branch worktrees go: ``<worktree_root>/.branches``.

        Always next to the chat worktrees (same path on the host and in the container), never
        under the auth/state mount.
        """
        return self.cfg.resolved_worktree_root / ".branches"

    def _sweep_stale_branch_worktrees(self, wt_root: Path, repo: Path) -> None:
        """Remove temporary branch worktrees no running branch of this process owns.

        Only this harness process creates them, and every live one is registered in
        ``_active_branch_wts`` until its branch finished; anything else is a leftover of a crash
        or restart. (Never judged by mtime: a long silent branch would look stale.)
        """
        if not wt_root.is_dir():
            return
        try:
            entries = list(wt_root.iterdir())
        except OSError:
            return
        with self._turns_lock:
            active = {str(path) for path in self._active_branch_wts}
        for entry in entries:
            if str(entry) in active:
                continue
            try:
                if not entry.is_dir():
                    continue
            except OSError:
                continue
            landing.run_git(repo, "worktree", "remove", "--force", str(entry))
            if entry.exists():
                shutil.rmtree(entry, ignore_errors=True)

    def _fanout_stage(self, stage: StageConfig, packages: list[fanout.WorkPackage]) -> StageConfig:
        """The exec stage turned into one parallel branch per work package (same CLI and fallbacks)."""
        return replace(
            stage,
            branches=[
                replace(
                    stage,
                    name=pkg.name,
                    branches=[],
                    extra_settings=dict(stage.extra_settings),
                    fallback_providers=[dict(fb) for fb in stage.fallback_providers],
                )
                for pkg in packages
            ],
        )

    def _fanout_offered(self, stages: list[StageConfig], idx: int) -> bool:
        """True when the Planner at ``idx`` may split work for the single Executor right after it."""
        if str(self.cfg.exec_fanout or "off").strip().lower() != "auto":
            return False
        stage = stages[idx]
        if stage.mode != "plan" or len(stage.branches) > 1 or idx + 1 >= len(stages):
            return False
        nxt = stages[idx + 1]
        return nxt.mode == "exec" and len(nxt.branches) <= 1 and _stage_writes(nxt)

    def _run_parallel_branches(
        self,
        stage: StageConfig,
        stage_num: int,
        total_stages: int,
        is_final_stage: bool,
        user_prompt: str,
        session_id: str,
        cwd: Path,
        plan_path: Path | None,
        plan_text: str,
        exec_summary: str,
        last_reverted_paths: list[str],
        cancel_event: threading.Event | None,
        result_box: dict[str, Any],
        branch_preambles: list[str] | None = None,
        review_base: str = "",
        turn: _ChatTurn | None = None,
    ) -> Iterator[StreamDelta]:
        """Run a stage's branches concurrently and stream tagged live deltas.

        Writing branches in a git repo each get a temporary detached worktree that starts
        from the current state of ``cwd`` (uncommitted and untracked changes included);
        their patches are merged back into ``cwd`` with ``git apply --3way`` as they finish
        (file by file when the whole patch cannot be applied). A file that conflicts with
        another branch's edits is left as it was (no conflict markers) and reported; the
        branch's full patch is saved under ``.harness_tree/fanout/``. A cancelled branch's
        edits are never merged. ``branch_preambles`` replaces the default per-branch scope
        line (used by fan-out). With ``turn``, each branch is told about a rebuild of the chat's
        branch (``_refork_note``), worked out once before the branches start.
        """
        branches = stage.branches
        refork_notes = (
            {mode: self._refork_note(turn, mode) for mode in ("plan", "exec", "review")}
            if turn is not None
            else {}
        )
        yield StreamDelta(
            reasoning=(
                f"\n━━ Stage {stage_num}/{total_stages}: {stage.name} "
                f"({len(branches)} parallel branches) ━━\n"
            )
        )

        event_q: queue.Queue[tuple[Any, ...]] = queue.Queue()
        write_lock = threading.Lock()
        is_git_repo = (cwd / ".git").exists()
        safe_slug = _safe_session_slug(session_id)
        wt_root = self._branch_worktree_root()
        # Under isolation the chat worktree's index is the harness's own: staging it before each
        # merge keeps `git apply --3way` from refusing files with uncommitted edits.
        stage_before_merge = self._isolation_active() and cwd != self.cfg.workspace_dir
        base_ref = "HEAD"
        if is_git_repo and any(_stage_writes(branch) for branch in branches):
            # Patches the runner saves between retries (.harness_tree/failed/) must never be
            # merged back as branch work.
            _ensure_git_exclude(cwd, ".harness_tree/")
            snap_sha, snap_err = landing.snapshot_worktree(
                cwd,
                author_name=self.cfg.git_author_name,
                author_email=self.cfg.git_author_email,
            )
            if snap_sha:
                base_ref = snap_sha
            else:
                yield StreamDelta(
                    reasoning=(
                        f"\n⚠ Could not snapshot uncommitted changes in {cwd} ({snap_err}); "
                        "parallel branches start from HEAD\n"
                    )
                )
            self._sweep_stale_branch_worktrees(wt_root, cwd)

        def _cancelled() -> bool:
            return _stopping(cancel_event)

        def _say(branch_idx: int, name: str, text: str) -> None:
            event_q.put(("delta", branch_idx, name, StreamDelta(reasoning=text)))

        def _worker(branch_idx: int, branch_stage: StageConfig) -> None:
            branch_cwd = cwd
            temp_wt: Path | None = None
            needs_write = branch_stage.mode not in {"plan", "gate"} and branch_stage.sandbox != "read-only"
            locked_non_git = False
            changed_files: list[str] = []
            apply_error = ""
            merge_info: dict[str, Any] = {}
            temp_start = ""
            branch_succeeded = False
            branch_cancelled = False
            branch_content_chunks: list[str] = []
            branch_usage: dict[str, Any] | None = None
            last_err = ""

            try:
                if needs_write and is_git_repo:
                    wt_dir = wt_root / f"{safe_slug}_{stage_num}_{branch_idx}_{uuid.uuid4().hex[:6]}"
                    with self._turns_lock:
                        self._active_branch_wts.add(wt_dir)
                    try:
                        wt_root.mkdir(parents=True, exist_ok=True)
                        wt_proc = landing.run_git(cwd, "worktree", "add", "--detach", str(wt_dir), base_ref)
                    except OSError as exc:
                        wt_proc = subprocess.CompletedProcess(["git"], 1, "", str(exc))
                    if wt_proc.returncode == 0 and wt_dir.is_dir():
                        temp_wt = wt_dir
                        branch_cwd = wt_dir
                        temp_start = landing.rev_parse(wt_dir, "HEAD")
                    else:
                        with self._turns_lock:
                            self._active_branch_wts.discard(wt_dir)
                        _say(
                            branch_idx,
                            branch_stage.name,
                            f"\n⚠ [{branch_stage.name}] No temporary worktree "
                            f"({landing.git_error(wt_proc)}); running in place, "
                            "one writing branch at a time\n",
                        )
                        write_lock.acquire()
                        locked_non_git = True
                elif needs_write:
                    write_lock.acquire()
                    locked_non_git = True

                candidates = self._stage_candidates(branch_stage)
                attempts = self._candidate_attempts(candidates)
                dead_providers: set[str] = set()
                exhausted: set[int] = set()
                failed_slots: dict[str, list[str]] = {}

                def _next_after(pos: int) -> tuple[StageConfig, int] | None:
                    for later in attempts[pos + 1 :]:
                        if later[0].provider not in dead_providers and id(later[0]) not in exhausted:
                            return later
                    return None

                tried = False
                for att_idx, (cand, attempt_no) in enumerate(attempts):
                    if _cancelled():
                        branch_cancelled = True
                        break
                    if cand.provider in dead_providers or id(cand) in exhausted:
                        continue

                    if not self._cli_available(cand.provider):
                        last_err = (
                            f"CLI binary '{self.cfg.cli_command_for(cand.provider)}' "
                            f"for provider '{cand.provider}' not found in PATH."
                        )
                        dead_providers.add(cand.provider)
                        next_att = _next_after(att_idx)
                        if next_att is not None:
                            _say(
                                branch_idx,
                                branch_stage.name,
                                f"\n⚠ [{cand.provider}] CLI not found → "
                                f"falling back to {next_att[0].provider}/{next_att[0].model}...\n",
                            )
                            continue
                        break

                    stage_prompt = self._build_stage_prompt(
                        cand,
                        user_prompt,
                        plan_path=plan_path,
                        plan_text=plan_text,
                        exec_summary=exec_summary,
                        cwd=branch_cwd,
                        last_reverted_paths=last_reverted_paths,
                        review_base=review_base,
                        image_root=cwd,
                        refork_notes=refork_notes,
                    )
                    if branch_preambles and branch_idx < len(branch_preambles):
                        preamble = branch_preambles[branch_idx]
                    else:
                        preamble = (
                            f"You are parallel branch '{branch_stage.name}' in stage '{stage.name}'. "
                            "Focus strictly on this branch's scope."
                        )
                    branch_prompt = preamble + "\n\n" + stage_prompt

                    _say(
                        branch_idx,
                        branch_stage.name,
                        f"\n▸ [{branch_stage.name}] {cand.provider} / {cand.model} ({cand.effort})"
                        + (f" · attempt {attempt_no + 1}" if attempt_no else "")
                        + "\n",
                    )
                    if temp_wt is not None and temp_start and tried:
                        # A failed attempt's partial edits never leak into the retry.
                        landing.run_git(temp_wt, "reset", "--hard", "-q", temp_start)
                        landing.run_git(temp_wt, "clean", "-fdq")
                    tried = True

                    branch_content_chunks = []
                    branch_usage = None
                    started = time.monotonic()
                    run_meta: dict[str, Any] = {}
                    try:
                        for delta in self._stream_stage(
                            cand,
                            branch_prompt,
                            branch_cwd,
                            resume_id="",
                            cancel_event=cancel_event,
                            meta=run_meta,
                            exclude_slot_ids=tuple(failed_slots.get(cand.provider, [])),
                            # The branch's temporary worktree is its own: reset it between the
                            # runner's retries (another account after a crash or a limit).
                            rollback_on_retry=temp_wt is not None,
                            # ...and the failed attempt's patch is kept in the chat worktree,
                            # since the temporary one is deleted when the branch ends.
                            patch_dir=(cwd / ".harness_tree" / "failed") if temp_wt is not None else None,
                        ):
                            if delta.restart:
                                branch_content_chunks = []
                                branch_usage = None
                            if delta.usage:
                                branch_usage = delta.usage
                            if delta.reasoning:
                                event_q.put(("delta", branch_idx, branch_stage.name, StreamDelta(reasoning=delta.reasoning)))
                            if delta.content:
                                branch_content_chunks.append(delta.content)
                                event_q.put(("delta", branch_idx, branch_stage.name, StreamDelta(reasoning=delta.content)))
                            if delta.is_error:
                                event_q.put(("delta", branch_idx, branch_stage.name, delta))
                        if _cancelled() or _stopping(None, run_meta):
                            last_err = "cancelled"
                            branch_cancelled = True
                            break
                        if not "".join(branch_content_chunks).strip() and branch_stage.mode != "exec":
                            raise _HarnessProblem(f"[{cand.provider}] returned no output")
                        self._log_attempt(stage, cand, run_meta, started, "ok", branch=branch_stage.name)
                        branch_succeeded = True
                        break
                    except Exception as exc:  # noqa: BLE001 - one branch's failure never stops the others
                        if _cancelled() or _stopping(None, run_meta):
                            last_err = "cancelled"
                            branch_cancelled = True
                            break
                        reason = _attempt_reason(exc)
                        kind, retry_same, provider_dead, fallback_ok = _attempt_policy(exc)
                        last_err = reason
                        self._log_attempt(stage, cand, run_meta, started, f"failed({kind}): {reason}", branch=branch_stage.name)
                        if isinstance(exc, AccountStateError) or not fallback_ok:
                            break
                        if provider_dead:
                            dead_providers.add(cand.provider)
                        if not retry_same:
                            exhausted.add(id(cand))
                        if run_meta.get("slot_id"):
                            failed_slots.setdefault(cand.provider, []).append(str(run_meta["slot_id"]))
                        next_att = _next_after(att_idx)
                        if next_att is not None:
                            _say(
                                branch_idx,
                                branch_stage.name,
                                f"\n⚠ [{branch_stage.name}] {cand.provider} failed ({_short(reason)}) "
                                f"→ {'retrying' if next_att[0] is cand else 'falling back to ' + next_att[0].provider + '/' + next_att[0].model}...\n",
                            )
                            continue
                        break

                if (branch_succeeded or branch_cancelled) and temp_wt is not None:
                    landing.run_git(temp_wt, "add", "-A")
                    # Diff against the branch's start commit, so commits an agent made in
                    # its temporary worktree are part of the patch too. No rename detection:
                    # every file is its own add/delete/modify, so files can be applied one by one.
                    since = [temp_start] if temp_start else []
                    names_proc = landing.run_git(
                        temp_wt, "diff", "--cached", "--name-only", "-z", "--no-renames", *since
                    )
                    changed_files = [name for name in names_proc.stdout.split("\0") if name]
                    diff_proc = subprocess.run(
                        landing.git_cmd("diff", "--cached", "--binary", "--no-renames", *since),
                        cwd=str(temp_wt),
                        capture_output=True,
                        check=False,
                        env=landing.git_env(),
                    )
                    patch_bytes = diff_proc.stdout or b""
                    if branch_cancelled or _cancelled():
                        branch_succeeded = False
                        last_err = "cancelled"
                    if patch_bytes.strip() and (branch_cancelled or _cancelled()):
                        # A killed Executor's half-done edits are never merged; keep them on disk.
                        saved = _save_branch_patch(cwd, safe_slug, stage_num, branch_stage.name, patch_bytes)
                        _say(
                            branch_idx,
                            branch_stage.name,
                            f"\n⚠ [{branch_stage.name}] cancelled: partial edits not merged"
                            + (f" (patch saved at {saved})" if saved else "")
                            + "\n",
                        )
                        branch_succeeded = False
                        last_err = "cancelled"
                    elif patch_bytes.strip():
                        with write_lock:
                            if _cancelled():
                                merge_info = {"failed": list(changed_files), "conflicted": [], "error": "cancelled"}
                            else:
                                merge_info = _merge_branch_patch(
                                    cwd,
                                    temp_wt,
                                    since,
                                    patch_bytes,
                                    changed_files,
                                    stage_first=stage_before_merge,
                                )
                        if merge_info.get("failed"):
                            saved = _save_branch_patch(cwd, safe_slug, stage_num, branch_stage.name, patch_bytes)
                            merge_info["saved"] = str(saved or "")
                            notes: list[str] = []
                            conflicted = set(merge_info.get("conflicted") or [])
                            if conflicted:
                                notes.append(
                                    "NOT applied (conflict with another branch's edits; left as before, "
                                    "no conflict markers): " + ", ".join(sorted(conflicted))
                                )
                            others = [path for path in merge_info["failed"] if path not in conflicted]
                            if others:
                                notes.append("NOT applied: " + ", ".join(others))
                            notes.append("that work is missing from the worktree; this turn will not auto-land")
                            if saved:
                                notes.append(f"full patch saved at {saved}")
                            if merge_info.get("error"):
                                notes.append(f"git: {merge_info['error']}")
                            apply_error = "; ".join(notes)
                            _say(
                                branch_idx,
                                branch_stage.name,
                                f"\n⚠ [{branch_stage.name}] Parallel worktree patch did not merge "
                                f"cleanly: {apply_error}\n",
                            )
            except Exception as exc:  # never let one branch's harness error hang or kill the stage
                branch_succeeded = False
                last_err = f"harness error in branch: {type(exc).__name__}: {exc}"
            finally:
                if locked_non_git:
                    write_lock.release()
                if temp_wt is not None:
                    landing.run_git(cwd, "worktree", "remove", "--force", str(temp_wt))
                    if temp_wt.exists():
                        shutil.rmtree(temp_wt, ignore_errors=True)
                    with self._turns_lock:
                        self._active_branch_wts.discard(temp_wt)
                event_q.put((
                    "done",
                    branch_idx,
                    branch_stage.name,
                    branch_succeeded,
                    "".join(branch_content_chunks).strip(),
                    branch_usage,
                    last_err,
                    changed_files,
                    apply_error,
                    merge_info,
                ))

        threads: list[threading.Thread] = []
        for b_idx, b_stage in enumerate(branches):
            t = threading.Thread(target=_worker, args=(b_idx, b_stage), daemon=True, name=f"harness-branch-{b_idx}")
            t.start()
            threads.append(t)

        progress = {"remaining": len(branches), "speaker": ""}
        reported: set[int] = set()
        branch_outputs: dict[int, tuple[str, str]] = {}
        branch_errors: list[str] = []
        branch_changed: dict[int, tuple[str, list[str]]] = {}
        apply_errors: list[str] = []
        merge_failed: list[str] = []
        merged_usage: dict[str, int] = {}
        last_keepalive = time.monotonic()

        def _consume(item: tuple[Any, ...]) -> Iterator[StreamDelta]:
            kind = item[0]
            if kind == "delta":
                _, _, b_name, delta = item
                if delta.reasoning:
                    prefix = ""
                    if progress["speaker"] != b_name:
                        progress["speaker"] = b_name
                        prefix = f"\n[{b_name}] "
                    yield StreamDelta(reasoning=f"{prefix}{delta.reasoning}")
                if delta.is_error:
                    yield delta
            elif kind == "done":
                _, b_idx, b_name, ok, text, usage, err_msg, changed, apply_err, merge_info = item
                progress["remaining"] -= 1
                reported.add(b_idx)
                _add_usage(merged_usage, usage)
                if ok:
                    branch_outputs[b_idx] = (b_name, text)
                    branch_changed[b_idx] = (b_name, list(changed or []))
                    if apply_err:
                        apply_errors.append(f"{b_name}: {apply_err}")
                    if (merge_info or {}).get("failed"):
                        saved = merge_info.get("saved") or ""
                        merge_failed.append(
                            f"{b_name}: " + ", ".join(merge_info["failed"])
                            + (f", patch at {saved}" if saved else "")
                        )
                else:
                    branch_errors.append(f"{b_name}: {err_msg or 'failed'}")

        while progress["remaining"] > 0:
            try:
                item = event_q.get(timeout=0.25)
            except queue.Empty:
                if not any(t.is_alive() for t in threads):
                    break
                if _cancelled() and time.monotonic() - last_keepalive >= _LAND_KEEPALIVE_S:
                    last_keepalive = time.monotonic()
                    yield StreamDelta(reasoning="\n… stopping parallel branches\n")
                continue
            yield from _consume(item)

        # Every worker must be done before anyone touches the worktree again (no merge may
        # race a later restore); killed CLIs exit within seconds.
        for t in threads:
            t.join(timeout=60.0)
        # A worker that finished between the last empty poll and the liveness check above left
        # its "done" (its patch already merged) in the queue: never drop it.
        while True:
            try:
                item = event_q.get_nowait()
            except queue.Empty:
                break
            yield from _consume(item)
        for b_idx, b_stage in enumerate(branches):
            if b_idx not in reported:
                branch_errors.append(f"{b_stage.name}: did not finish (its worker never reported back)")

        if _cancelled():
            result_box["succeeded"] = False
            result_box["cancelled"] = True
            result_box["error"] = f"Stage '{stage.name}' was cancelled"
            return

        ordered_parts: list[str] = []
        for b_idx in sorted(branch_outputs.keys()):
            b_name, text = branch_outputs[b_idx]
            if text:
                ordered_parts.append(f"### Branch: {b_name}\n{text}")
        combined_text = "\n\n".join(ordered_parts).strip()

        if not branch_outputs:
            result_box["succeeded"] = False
            result_box["error"] = (
                f"All parallel branches in stage '{stage.name}' failed: "
                + "; ".join(_short(err, 300) for err in branch_errors)
            )
            return

        if is_final_stage and combined_text:
            yield StreamDelta(content=combined_text)

        result_box["succeeded"] = True
        result_box["output"] = combined_text
        result_box["branch_texts"] = [branch_outputs[b_idx][1] for b_idx in sorted(branch_outputs)]
        result_box["branch_errors"] = list(branch_errors)
        result_box["branch_changed_files"] = {
            branch_changed[b_idx][0]: branch_changed[b_idx][1] for b_idx in sorted(branch_changed)
        }
        result_box["apply_errors"] = list(apply_errors)
        result_box["merge_failed"] = list(merge_failed)
        result_box["merge_conflicts"] = {}
        result_box["usage"] = merged_usage or None
        problems = [f"branch {err}" for err in branch_errors] + [
            f"branch {failure} not applied" for failure in merge_failed
        ]
        if problems:
            notice = f"⚠ {stage.name}: " + "; ".join(_short(p, 400) for p in problems)
            yield StreamDelta(reasoning=f"\n{notice}\n", content=f"\n\n{notice}\n")

    def _fanout_exec_summary(
        self,
        packages: list[fanout.WorkPackage],
        branch_result: dict[str, Any],
        stage_output: str,
    ) -> Generator[StreamDelta, None, str]:
        """Executor summary for the Reviewer after a fan-out, flagging missing or stray work."""
        by_name = {pkg.name: pkg for pkg in packages}
        stray: dict[str, list[str]] = {}
        for name, changed in (branch_result.get("branch_changed_files") or {}).items():
            pkg = by_name.get(name)
            if pkg is None:
                continue
            outside = fanout.out_of_scope(pkg, list(changed))
            if outside:
                stray[name] = outside
        if stray:
            yield StreamDelta(
                reasoning=(
                    "\n⚠ Fan-out edits outside their package: "
                    + "; ".join(f"{name} → {', '.join(paths)}" for name, paths in stray.items())
                    + "\n"
                )
            )
        header = fanout.reviewer_summary_header(
            packages,
            failed=list(branch_result.get("branch_errors") or []),
            apply_errors=list(branch_result.get("apply_errors") or []),
            stray=stray,
        )
        return header + ("\n\n" + stage_output if stage_output else "")

    def _review_base(self, turn: _ChatTurn | None) -> str:
        """Fork point of the chat's unlanded work: the Reviewer's verdict must cover all of it."""
        if turn is None or not turn.in_worktree:
            return ""
        return self.sessions.get(turn.session_id).get("fork_sha", "") or turn.fork_sha

    def _note_stage_for_landing(
        self,
        turn: _ChatTurn,
        stage: StageConfig,
        *,
        branch_texts: list[str],
        branch_errors: list[str] | None = None,
    ) -> None:
        """Track whether this turn wrote files and the latest Reviewer verdict line."""
        if stage.mode == "review":
            turn.wrote = turn.wrote or _stage_writes(stage)
            if branch_errors:
                turn.review_line = (
                    f"{landing.REVIEW_MARKER} FAIL — review branch failed: {branch_errors[0]}"
                )[:300]
                return
            fail_line = ""
            for text in branch_texts or [""]:
                verdict, line = landing.parse_review_verdict(text)
                if verdict != "PASS" and not fail_line:
                    fail_line = line
            turn.review_line = fail_line or f"{landing.REVIEW_MARKER} PASS"
            return
        if _stage_writes(stage):
            turn.wrote = True
            if stage.mode == "exec":
                turn.exec_ran = True
            if turn.review_line is not None:
                turn.review_line = ""

    # ------------------------------------------------------------ stage attempts and guards

    def _own_worktree(self, turn: _ChatTurn | None, cwd: Path) -> bool:
        """True when ``cwd`` is this chat's own worktree and this turn holds its writer lock."""
        return turn is not None and turn.in_worktree and turn.holds_writer and cwd == turn.worktree_path

    def _other_chats_running(self, session_id: str) -> bool:
        with self._turns_lock:
            return any(key != session_id and count > 0 for key, count in self._running_chats.items())

    def _snapshot(self, cwd: Path) -> str:
        if not (cwd / ".git").exists():
            return ""
        sha, _err = landing.snapshot_worktree(
            cwd,
            author_name=self.cfg.git_author_name,
            author_email=self.cfg.git_author_email,
        )
        return sha

    def _restore_partial(
        self, cwd: Path, snap: str, label: str, slug: str, turn: _ChatTurn | None = None
    ) -> Generator[StreamDelta, None, bool]:
        """Put the chat worktree back to ``snap``; edits made since are saved as a patch first.

        A branch switch the stopped agent left behind is undone first, so the restore never
        moves another branch's ref and the chat's next commit is not refused. Returns True
        when the files are back to ``snap`` (or already were).
        """
        if not snap:
            return False
        # The files go back to the snapshot right after, so a foreign checkout blocks nothing.
        yield from self._heal_branch(turn, cwd, label, block=False)
        now = self._snapshot(cwd)
        if not now:
            return False
        if now == snap:
            return True
        now_tree = landing.snapshot_tree(cwd, now)
        if now_tree == landing.snapshot_tree(cwd, snap):
            return bool(now_tree)
        patch = landing.snapshot_diff(cwd, snap, now)
        saved = landing.save_harness_patch(cwd, "failed", f"{slug}-{label}", patch)
        if turn is not None:
            turn.refork_seen = {}  # what a Reviewer saw is gone with the undo (the index is reset)
        ok, err = landing.restore_worktree_state(cwd, snap)
        if ok:
            yield StreamDelta(
                reasoning=(
                    f"\n↩ Undid the unfinished edits of {label}"
                    + (f" (saved as {saved})" if saved else "")
                    + "\n"
                )
            )
        else:
            yield StreamDelta(reasoning=f"\n⚠ Could not undo the unfinished edits of {label}: {err}\n")
        return ok

    def _forget_undone_stage(
        self, turn: _ChatTurn | None, mark: int, undone: bool, cwd: Path, start_head: str
    ) -> None:
        """Drop the landing blockers a stage's write guard added (past ``mark``) once that
        stage's edits were undone: what they warn about (another branch's files, commits the
        agent made) is gone with them. They stay when the undo failed or the branch itself
        no longer points where the stage started (history the agent rewrote is not undone)."""
        if turn is None or not undone or len(turn.land_blockers) <= mark:
            return
        if start_head and landing.rev_parse(cwd, "HEAD") != start_head:
            return
        dropped = turn.land_blockers[mark:]
        del turn.land_blockers[mark:]
        self._log(f"chat={turn.slug} dropped {len(dropped)} landing problem(s) of an undone stage: {_short('; '.join(dropped), 300)}")

    def _note_test_waivers(self, turn: _ChatTurn | None, waived: list[dict[str, Any]]) -> None:
        """Keep the test failures the gate just waived on the chat's record, so every later
        Reviewer of the chat is told about them (a gate run without waivers clears them)."""
        if turn is None or not turn.in_worktree:
            return
        notes = [
            f"`{item['cmd']}` fails on the base {str(item.get('base_sha') or '')[:7]} with exit code "
            f"{item.get('rc')}, and this chat's change failed it the same way (not counted). Failure lines: "
            + " | ".join(str(line) for line in item.get("lines") or [])
            for item in waived
        ]
        stored = json.dumps(notes) if notes else ""
        if self.sessions.get(turn.session_id).get("test_waivers", "") != stored:
            self.sessions.update(turn.session_id, test_waivers=stored)

    def _test_waiver_notes(self, turn: _ChatTurn | None) -> list[str]:
        if turn is None or not turn.in_worktree:
            return []
        return _load_blockers(self.sessions.get(turn.session_id).get("test_waivers"))

    def _known_problems(self, turn: _ChatTurn | None) -> list[str]:
        """Landing blockers of this turn and of the chat's earlier, still unlanded commits."""
        if turn is None:
            return []
        out = list(turn.land_blockers)
        for blocker in _load_blockers(self.sessions.get(turn.session_id).get("land_blockers")):
            if blocker not in out:
                out.append(blocker)
        return out

    def _adopt_unfinished_turn(self, turn: _ChatTurn | None, prev: dict[str, Any]) -> None:
        """A new task starts while the chat's last tree turn is unfinished (failed, stopped,
        interrupted, or reviewed but never committed): its edits are still in the worktree and
        are committed with this turn, so its landing problems must outlive its record.

        Its blockers join the chat's pending ones, exactly as if it had been committed: the
        Reviewer is told about them and only a full Executor → Reviewer pass that the Reviewer
        passes clears them. Its parallel merge conflicts are checked again at this turn's commit.
        """
        if turn is None or not prev or str(prev.get("status") or "") not in _RESUMABLE:
            return
        blockers = _load_blockers(prev.get("land_blockers"))
        if blockers:
            pending = _load_blockers(self.sessions.get(turn.session_id).get("land_blockers"))
            merged = pending + [b for b in blockers if b not in pending]
            if len(merged) != len(pending):
                self.sessions.update(turn.session_id, land_blockers=json.dumps(merged))
                self._log(f"chat={turn.slug} kept {len(merged) - len(pending)} landing problem(s) of its unfinished turn")
        conflicts = prev.get("merge_conflicts")
        if isinstance(conflicts, dict):
            for path, digest in conflicts.items():
                turn.merge_conflicts.setdefault(str(path), str(digest))

    @staticmethod
    def _restore_turn_state(turn: _ChatTurn, record: dict[str, Any]) -> None:
        """Load what an earlier run of this turn recorded about landing into the resumed turn."""
        for blocker in record.get("land_blockers") or []:
            text = str(blocker)
            if text and text not in turn.land_blockers:
                turn.land_blockers.append(text)
        conflicts = record.get("merge_conflicts")
        if isinstance(conflicts, dict):
            turn.merge_conflicts.update({str(k): str(v) for k, v in conflicts.items()})
        if record.get("turn_wrote") or record.get("wrote"):
            turn.wrote = True
        if record.get("exec_ran"):
            turn.exec_ran = True
        review_line = record.get("review_line")
        if isinstance(review_line, str):
            turn.review_line = review_line
        seen = record.get("refork_seen")
        if record.get("status") == TURN_REVIEWED and isinstance(seen, dict):
            # Only a reviewed turn goes straight to its commit; any other resumed run reaches a
            # Reviewer again, which records what it is shown.
            turn.refork_seen = {str(k): str(v) for k, v in seen.items()}

    def _resume_reviewed(
        self,
        resume: dict[str, Any],
        session_id: str,
        turn: _ChatTurn | None,
        opts: _RunOptions,
        cancel_event: threading.Event | None,
    ) -> Iterator[StreamDelta]:
        """A turn whose stages all finished but whose commit/land step never ran (stop, restart
        or hard kill right after the Reviewer): set the turn up so only that step runs now."""
        record = dict(resume)
        record.update(run_id=opts.run_id, pid=os.getpid(), error="")
        head = str(record.get("land_head") or "")
        if head:
            # Committed before the stop; only the hand-off to the lander was cut.
            record.update(status=TURN_DONE)
            self.turn_states.save(session_id, record)
            yield StreamDelta(
                content=(
                    f"All stages of the last task finished and its work was committed as {head[:7]} "
                    "on this chat's branch; it is handed to the lander with this chat's next change."
                )
            )
            return
        if turn is None:
            record.update(status=TURN_DONE)
            self.turn_states.save(session_id, record)
            yield StreamDelta(content="Nothing is left to do for the last task: all of its stages finished.")
            return
        self.turn_states.save(session_id, record)
        if not (yield from self._ensure_turn_worktree(turn, cancel_event)):
            if not _stopping(cancel_event):
                yield StreamDelta(content="✗ Could not open the chat's worktree to commit the reviewed work.")
            return
        self._restore_turn_state(turn, record)
        turn.completed = True
        if not turn.wrote:
            self.turn_states.update(session_id, status=TURN_DONE)
            yield StreamDelta(content="Nothing is left to do for the last task: it changed no files.")
            return
        yield StreamDelta(
            reasoning="\n↻ All stages of the last task had finished; committing and landing its reviewed work\n"
        )

    def _undo_interrupted_stage(self, turn: _ChatTurn) -> Iterator[StreamDelta]:
        """A hard kill (OOM, SIGKILL, host crash) cut the chat's last turn mid-stage: drop that
        stage's half-written files (kept as a patch) before anything else runs in the worktree,
        whatever the next message is. The caller holds the chat's writer lock."""
        record = self.turn_states.load(turn.session_id)
        if record.get("status") != TURN_INTERRUPTED or record.get("interrupt_undone"):
            return
        snap = str(record.get("snapshot") or "")
        cwd = turn.worktree_path
        if snap and landing.rev_parse(cwd, "HEAD") in {landing.rev_parse(cwd, f"{snap}^") or "-", snap}:
            stage = str(record.get("stage_name") or "stage")
            yield from self._restore_partial(cwd, snap, f"interrupted {stage}", turn.slug, turn)
        self.turn_states.update(turn.session_id, interrupt_undone=True)

    def _heal_branch(
        self, turn: _ChatTurn | None, cwd: Path, who: str, *, block: bool = True
    ) -> Iterator[StreamDelta]:
        """Put the chat's worktree back on ``hermes/<chat>`` if an agent switched branch.

        Without this every later commit of the chat is refused ("left uncommitted") forever.
        The agent's files are kept as uncommitted changes; a switch to unrelated history also
        blocks auto-landing, since those files may undo the chat's own work.
        """
        if turn is None or not turn.in_worktree or cwd != turn.worktree_path:
            return
        yield from self._reattach(turn, cwd, who, block=block)

    def _reattach(self, turn: _ChatTurn, cwd: Path, who: str, *, block: bool = True) -> Iterator[StreamDelta]:
        if not (cwd / ".git").exists():
            return
        left, foreign, problem = landing.reattach_branch(cwd, turn.branch)
        if problem:
            self._log(f"chat={turn.slug} {who}: {problem}")
            yield StreamDelta(reasoning=f"\n⚠ {who} left the worktree off {turn.branch}: {problem}\n")
            return
        if not left:
            return
        self._log(f"chat={turn.slug} {who} switched the worktree to {left}; moved back to {turn.branch}")
        if foreign and block:
            blocker = (
                f"{who} switched the chat worktree to {left} (unrelated history); moved back to "
                f"{turn.branch} with its files kept, check them before landing"
            )
            if blocker not in turn.land_blockers:
                turn.land_blockers.append(blocker)
            yield StreamDelta(reasoning=f"\n⚠ {blocker}\n")
        else:
            yield StreamDelta(
                reasoning=(
                    f"\n⎌ {who} switched the worktree to {left}; moved back to {turn.branch} "
                    "(its changes are kept for review and commit)\n"
                )
            )

    def _guard_stage_writes(
        self,
        stage: StageConfig,
        cwd: Path,
        pre_head: str,
        own: bool,
        turn: _ChatTurn | None,
    ) -> Generator[StreamDelta, None, list[str]]:
        """After a writing stage: deal with branch switches and agent commits, then revert forbidden paths."""
        prefixes = list(self.cfg.forbidden_prefixes or [])
        if own:
            yield from self._heal_branch(turn, cwd, stage.name)
        if pre_head and (cwd / ".git").exists():
            if own:
                folded, problem = landing.fold_agent_commits(cwd, pre_head)
                if folded:
                    yield StreamDelta(
                        reasoning=(
                            f"\n⎌ {stage.name} made {len(folded)} commit(s) itself; undone (changes kept, "
                            "the harness reviews and commits them)\n"
                        )
                    )
                if problem:
                    if turn is not None:
                        turn.land_blockers.append(problem)
                    yield StreamDelta(reasoning=f"\n⚠ {stage.name}: {problem}\n")
            else:
                head = landing.rev_parse(cwd, "HEAD")
                if head and head != pre_head and prefixes:
                    commits = landing.local_commits(cwd, pre_head, head) if landing.is_ancestor(cwd, pre_head, head) else []
                    touched = [
                        path for path in landing.paths_changed_in(cwd, commits)
                        if _matches_forbidden_prefix(path, prefixes)
                    ]
                    if touched:
                        notice = (
                            f"🛡 Commit(s) made during {stage.name} touch forbidden path(s): "
                            + ", ".join(touched[:8])
                            + " (shared checkout: not undone automatically; check before pushing)"
                        )
                        yield StreamDelta(reasoning=f"\n{notice}\n", content=f"\n\n{notice}\n")
        reverted = enforce_forbidden_paths(cwd, prefixes) if prefixes else []
        if reverted:
            label = "Executor" if stage.mode == "exec" else ("Reviewer" if stage.mode == "review" else stage.name)
            parallel = "parallel " if len(stage.branches) > 1 else ""
            notice = f"🛡 Reverted forbidden path(s) after {parallel}{label}: " + ", ".join(reverted)
            if stage.mode == "review":
                yield StreamDelta(reasoning=f"\n{notice}\n", content=f"\n{notice}\n")
            else:
                yield StreamDelta(reasoning=f"\n{notice}\n")
        return reverted

    def _run_stage_attempts(
        self,
        stage: StageConfig,
        *,
        stage_num: int,
        total_stages: int,
        session_id: str,
        cwd: Path,
        cancel_event: threading.Event | None,
        build_prompt: Any,
        show_content: bool,
        own_worktree: bool,
        pre_snap: str,
        turn: _ChatTurn | None = None,
    ) -> Generator[StreamDelta, None, dict[str, Any]]:
        """Run one (non-parallel) stage: every account/candidate in turn until one succeeds.

        The runner handles the provider's accounts: quota/auth/rate limits roll over to the
        next account, a missing resume session restarts fresh, and one crash/stall/empty
        answer is retried (another account when there is one); each of those yields a
        ``restart`` delta, which drops the text collected so far. What reaches this loop is a
        typed failure (``failures.StageFailure``): the next fallback provider runs then. Only a
        read-only stage that edited files, or a problem the harness found itself (no usable
        output, a harness error), is retried on the same candidate (``stage_retries``).
        Every retry starts from the stage's start state when the chat owns its worktree.
        """
        attempts = self._candidate_attempts(self._stage_candidates(stage))
        read_only = stage.mode in {"gate", "plan"}
        writes = _stage_writes(stage)
        errors: list[str] = []
        dead_providers: set[str] = set()
        exhausted: set[int] = set()  # id() of candidates whose same-candidate retries are pointless
        failed_slots: dict[str, list[str]] = {}

        def _remaining(after: int) -> list[tuple[StageConfig, int]]:
            return [
                a for a in attempts[after + 1 :]
                if a[0].provider not in dead_providers and id(a[0]) not in exhausted
            ]

        for att_idx, (cand, attempt_no) in enumerate(attempts):
            if _stopping(cancel_event):
                return {"cancelled": True}
            if cand.provider in dead_providers or id(cand) in exhausted:
                continue

            if not self._cli_available(cand.provider):
                errors.append(
                    f"CLI binary '{self.cfg.cli_command_for(cand.provider)}' for provider "
                    f"'{cand.provider}' not found in PATH"
                )
                dead_providers.add(cand.provider)
                remaining = _remaining(att_idx)
                if remaining:
                    yield StreamDelta(
                        reasoning=(
                            f"\n⚠ [{cand.provider}] CLI binary '{self.cfg.cli_command_for(cand.provider)}' not found "
                            f"→ falling back to {remaining[0][0].provider} / {remaining[0][0].model}...\n"
                        )
                    )
                continue

            if errors and own_worktree and pre_snap and writes:
                yield from self._heal_branch(turn, cwd, f"failed {stage.name} attempt", block=False)
                if turn is not None:
                    turn.refork_seen = {}  # the retry's Reviewer prompt records it again
                ok, err = landing.restore_worktree_state(cwd, pre_snap)
                if not ok:
                    yield StreamDelta(reasoning=f"\n⚠ Could not reset the worktree before retrying: {err}\n")

            session_key = _provider_session_key(cand.provider, cand.mode)
            resume_id = self.sessions.get_provider_session(session_id, session_key) if attempt_no == 0 else ""
            pinned = self.sessions.get_provider_session(session_id, session_key + "@slot") if attempt_no == 0 else ""
            stage_prompt, fresh_prompt = build_prompt(cand, bool(resume_id), bool(errors) and not own_worktree)
            if fresh_prompt is None and writes and not own_worktree:
                # The runner's own retries (crash, other account) cannot reset a shared checkout:
                # tell a restarted agent that a stopped attempt may have left edits behind.
                fresh_prompt = build_prompt(cand, False, True)[0]

            header = _format_stage_header(stage_num, total_stages, cand)
            if attempt_no:
                header = header.rstrip("\n") + f" · retry {attempt_no}\n"
            yield StreamDelta(reasoning=header)

            pre_fp = landing.state_fingerprint(cwd) if (cwd / ".git").exists() else None
            chunks: list[str] = []
            stage_usage: dict[str, Any] | None = None
            captured = ""
            meta: dict[str, Any] = {}
            started = time.monotonic()
            emitted_content = False
            problem = ""  # a failure the harness found after the CLI itself succeeded
            changed: list[str] = []
            output = ""
            try:
                for delta in self._stream_stage(
                    cand,
                    stage_prompt,
                    cwd,
                    resume_id=resume_id,
                    cancel_event=cancel_event,
                    meta=meta,
                    preferred_slot_id=pinned,
                    fresh_prompt=fresh_prompt if fresh_prompt is not None else stage_prompt,
                    exclude_slot_ids=tuple(failed_slots.get(cand.provider, [])),
                    rollback_on_retry=own_worktree and writes,
                ):
                    if delta.restart:
                        # The runner starts this stage over (another account / fresh session):
                        # what it said so far is void.
                        chunks = []
                        stage_usage = None
                        captured = ""
                        if show_content and emitted_content:
                            emitted_content = False
                            yield StreamDelta(content=_mid_answer_note(stage.name, cand.provider, delta.reasoning))
                    if delta.session_id:
                        captured = delta.session_id
                    if delta.usage:
                        stage_usage = delta.usage
                    if delta.reasoning:
                        yield StreamDelta(reasoning=delta.reasoning)
                    if delta.content:
                        chunks.append(delta.content)
                        if show_content:
                            emitted_content = True
                            yield StreamDelta(content=delta.content)
                        else:
                            yield StreamDelta(reasoning=delta.content)
                    if delta.is_error:
                        yield StreamDelta(reasoning=f"\n⚠ {delta.error_text or 'CLI error'}\n")
                if _stopping(cancel_event, meta):
                    self._log_attempt(stage, cand, meta, started, "cancelled")
                    return {"cancelled": True}
                output = "".join(chunks).strip()
                post_fp = landing.state_fingerprint(cwd) if pre_fp is not None else None
                changed = landing.fingerprint_changes(pre_fp, post_fp)
                if not own_worktree:
                    # A shared checkout's HEAD moves when landed work is fast-forwarded into it.
                    changed = [path for path in changed if path != "HEAD"]
                if read_only and changed:
                    # The runner's read-only guard undoes edits in a chat worktree; this catches
                    # whatever is left (guard off in a legacy shared checkout).
                    shown = ", ".join(changed[:6])
                    if own_worktree and pre_snap:
                        if turn is not None:
                            turn.refork_seen = {}
                        landing.restore_worktree_state(cwd, pre_snap)
                        problem = f"[{cand.provider}] read-only stage changed files ({shown}); undone"
                    elif not self._other_chats_running(session_id):
                        problem = f"[{cand.provider}] read-only stage changed files ({shown}); check them"
                    else:
                        yield StreamDelta(
                            reasoning=f"\n⚠ Files changed while the read-only {stage.name} ran (maybe another chat): {shown}\n"
                        )
                if not problem and not output and (cand.mode != "exec" or not changed):
                    problem = f"[{cand.provider}] returned no output"
            except Exception as exc:  # noqa: BLE001 - any failure of one attempt moves on to the next
                if _stopping(cancel_event, meta):
                    self._log_attempt(stage, cand, meta, started, "cancelled")
                    return {"cancelled": True}
                reason = _attempt_reason(exc)
                kind, retry_same, provider_dead, fallback_ok = _attempt_policy(exc)
                errors.append(reason)
                self._log_attempt(stage, cand, meta, started, f"failed({kind}): {reason}")
                if isinstance(exc, AccountStateError):
                    # accounts.json is unusable: every provider would fail the same way.
                    break
                if not fallback_ok:
                    return {"cancelled": True}
                if provider_dead:
                    dead_providers.add(cand.provider)
                if not retry_same:
                    exhausted.add(id(cand))
                if meta.get("slot_id"):
                    failed_slots.setdefault(cand.provider, []).append(str(meta["slot_id"]))
                yield from self._announce_next(stage, cand, reason, _remaining(att_idx), emitted_content)
                continue

            if problem:
                errors.append(problem)
                self._log_attempt(stage, cand, meta, started, f"failed(harness): {problem}")
                if meta.get("slot_id"):
                    failed_slots.setdefault(cand.provider, []).append(str(meta["slot_id"]))
                yield from self._announce_next(stage, cand, problem, _remaining(att_idx), emitted_content)
                continue

            self._log_attempt(stage, cand, meta, started, "ok")
            captured = str(meta.get("session_id") or captured)
            if captured:
                self.sessions.set_provider_session(session_id, session_key, captured)
                if meta.get("slot_id"):
                    self.sessions.set_provider_session(session_id, session_key + "@slot", str(meta["slot_id"]))
            return {
                "succeeded": True,
                "output": output,
                "usage": stage_usage,
                "provider": cand.provider,
                "model": cand.model,
                "changed": changed,
            }
        if not errors:
            error = "no candidate could run"
        elif len(errors) == 1 or errors[-1] == errors[0]:
            error = errors[0].rstrip(". ")
        else:
            error = f"{errors[0].rstrip('. ')}; {len(errors) - 1} more attempt(s) failed, last: {errors[-1].rstrip('. ')}"
        return {"succeeded": False, "error": error}

    def _announce_next(
        self,
        stage: StageConfig,
        cand: StageConfig,
        reason: str,
        remaining: list[tuple[StageConfig, int]],
        emitted_content: bool,
    ) -> Iterator[StreamDelta]:
        """Say what runs next after a failed attempt (nothing when the stage is out of options)."""
        if not remaining:
            return
        nxt = remaining[0][0]
        target = f"retrying {cand.provider}" if nxt is cand else f"falling back to {nxt.provider} / {nxt.model}"
        if emitted_content:
            yield StreamDelta(
                content=f"\n\n⚠ {stage.name} ({cand.provider}) stopped mid-answer: {reason}. {target}…\n\n"
            )
        yield StreamDelta(reasoning=f"\n⚠ [{cand.provider}] Stage '{cand.name}' failed ({reason}) → {target}...\n")

    def _run_test_commands(
        self,
        cwd: Path,
        cancel_event: threading.Event | None,
        baseline_sha: str = "",
        waived: list[dict[str, Any]] | None = None,
    ) -> Generator[StreamDelta, None, list[dict[str, Any]]]:
        """Run every configured test command in ``cwd``; returns the failures (empty = all passed).

        With ``baseline_sha`` (the commit the chat forked from), a command that fails is run
        once more on a clean checkout of that commit. Its failure is waived only when this
        change cannot have added to it (a broken base, or a tool the box cannot run, such as
        a test that needs a missing package): the base fails with the same exit code, and
        every failure line of the change's output is in the base's output too, once paths,
        times and other run-to-run noise are masked. A waived failure is reported, added to
        ``waived`` and not counted, so a broken base does not block every turn's landing or
        trigger a pointless fix round. Anything else counts: a failure that prints nothing to
        compare, a new line, a summary whose counts differ from the base's. Such a failure
        carries the base's result as context for the fix round.

        Limits. A command that stops at its first failure (``pytest -x``, ``a && b``) shows
        nothing past the base's own failure, so a failure this change adds behind it cannot be
        seen and the identical output is waived; a command that crashes the same way on both
        sides (a missing package) is waived the same way while the base is broken. The gate
        runs after the Reviewer's PASS, so the Reviewer of the turn that first waives a failure
        has already answered: the waiver is shown in the answer, listed in the feedback of a
        fix round (when another failure causes one) and kept on the chat's record for its next
        Reviewer.
        """
        failures: list[dict[str, Any]] = []
        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in (self.cfg.test_env or {}).items()})
        timeout = max(1.0, float(self.cfg.test_timeout_s))
        base_names: frozenset[str] | None = None  # names in the base's tree, listed when first needed
        for cmd in self.cfg.test_commands:
            yield StreamDelta(reasoning=f"\n▶ Harness test: {cmd}\n")
            item = yield from self._run_one_test(cmd, cwd, env, timeout, cancel_event)
            if item is None:
                continue
            if item.get("cancelled"):
                failures.append(item)
                return failures
            if baseline_sha and item.get("rc") is not None:
                base = yield from self._baseline_test(cmd, cwd, baseline_sha, env, timeout, cancel_event)
                if _stopping(cancel_event):
                    failures.append({"cmd": cmd, "rc": None, "tail": "cancelled", "cancelled": True})
                    return failures
                if base is not None and base.get("rc"):  # the base fails too (0 = passed there)
                    roots = [str(cwd), str(base.get("root") or "")]
                    if base_names is None:
                        base_names = _tree_names(cwd, baseline_sha)
                    lines = _test_failure_lines(str(item.get("output") or ""), roots, base_names)
                    new_lines = _lines_not_in(
                        lines, _test_failure_lines(str(base.get("output") or ""), roots, base_names)
                    )
                    comparable = not item.get("clipped") and not base.get("clipped")
                    if base.get("rc") == item.get("rc") and comparable and lines and not new_lines:
                        note = (
                            f"⚠ Harness test `{cmd}` fails on the base {baseline_sha[:7]} too, with the same "
                            f"failure output (rc={item['rc']}): pre-existing, not counted against this change "
                            "(the chat's next Reviewer is told)"
                        )
                        self._log(f"{note}: {_short(str(base.get('tail') or ''), 300)}")
                        yield StreamDelta(reasoning=f"\n{note}\n", content=f"\n\n{note}\n")
                        if waived is not None:
                            waived.append({
                                "cmd": cmd,
                                "rc": item.get("rc"),
                                "base_sha": baseline_sha,
                                "lines": lines[:20],
                            })
                        continue
                    item.update(
                        base_sha=baseline_sha,
                        base_rc=base.get("rc"),
                        new_lines=new_lines if comparable else [],
                    )
                    if base.get("rc") != item.get("rc"):
                        why = f"with another exit code (rc={base.get('rc')})"
                    elif not comparable:
                        why = "but the output is too long to compare"
                    elif not new_lines:
                        why = "but it prints no failure lines to compare"
                    else:
                        why = f"but this change adds {len(new_lines)} failure line(s) to it"
                    yield StreamDelta(
                        reasoning=f"\n✗ `{cmd}` also fails on the base {baseline_sha[:7]}, {why}: counted\n"
                    )
            failures.append(item)
        return failures

    def _run_one_test(
        self,
        cmd: str,
        cwd: Path,
        env: dict[str, str],
        timeout: float,
        cancel_event: threading.Event | None,
        *,
        quiet: bool = False,
    ) -> Generator[StreamDelta, None, dict[str, Any] | None]:
        """Run one test command; ``None`` when it passed, else its failure record."""
        started = time.monotonic()
        marker = procs.new_run_marker()
        try:
            proc = subprocess.Popen(
                cmd,
                shell=True,
                cwd=str(cwd),
                env={**env, procs.RUN_MARKER_ENV: marker},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            if not quiet:
                yield StreamDelta(reasoning=f"\n✗ {cmd}: could not start ({exc})\n")
            return {"cmd": cmd, "rc": None, "tail": str(exc)}
        buf = bytearray()
        clipped: list[bool] = []

        def _reader(stream: Any = proc.stdout, out: bytearray = buf) -> None:
            try:
                for chunk in iter(lambda: stream.read(4096), b""):
                    out.extend(chunk)
                    if len(out) > _TEST_OUTPUT_KEEP:
                        del out[: len(out) - _TEST_OUTPUT_KEEP // 2]
                        clipped.append(True)
            except (OSError, ValueError):
                pass

        reader = threading.Thread(target=_reader, daemon=True, name="harness-test-output")
        reader.start()
        timed_out = False
        cancelled = False
        next_note = started + _LAND_KEEPALIVE_S
        while proc.poll() is None:
            now = time.monotonic()
            if _stopping(cancel_event):
                cancelled = True
            elif now - started > timeout:
                timed_out = True
            if cancelled or timed_out:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (OSError, ProcessLookupError):
                    proc.kill()
                proc.wait(timeout=10)
                break
            if now >= next_note:
                next_note = now + _LAND_KEEPALIVE_S
                yield StreamDelta(reasoning=f"\n… {cmd} still running ({int(now - started)} s)\n")
            time.sleep(0.25)
        # Whatever the test started in the background (servers, watchers, `cmd &`) ends with
        # it, pass or fail: its process group, and anything that left the group.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
        procs.kill_marked(marker, grace_s=0.5)
        reader.join(timeout=5)
        secs = time.monotonic() - started
        output = bytes(buf).decode("utf-8", errors="replace")
        tail = output[-_TEST_OUTPUT_TAIL:]
        if cancelled:
            return {"cmd": cmd, "rc": None, "tail": "cancelled", "cancelled": True}
        if timed_out:
            if not quiet:
                yield StreamDelta(reasoning=f"\n✗ {cmd}: timed out after {int(timeout)} s\n")
            return {"cmd": cmd, "rc": None, "tail": f"timed out after {int(timeout)} s\n{tail}"}
        rc = proc.returncode
        if not quiet:
            yield StreamDelta(reasoning=f"\n{'✓' if rc == 0 else '✗'} {cmd} (rc={rc}, {secs:.0f} s)\n")
        if rc == 0:
            return None
        # The whole output (unless it was too long to keep) is compared with the base's.
        return {"cmd": cmd, "rc": rc, "tail": tail, "output": output, "clipped": bool(clipped)}

    def _baseline_test(
        self,
        cmd: str,
        cwd: Path,
        base_sha: str,
        env: dict[str, str],
        timeout: float,
        cancel_event: threading.Event | None,
    ) -> Generator[StreamDelta, None, dict[str, Any] | None]:
        """``cmd`` on a clean temporary checkout of ``base_sha``: its result (``{"rc": 0}`` when it
        passed there, else its failure record with ``root``, the checkout's path), or ``None``
        when the base could not be checked out.

        Only a pass is cached per commit. A failure is never reused: a one-off failure there
        (a flaky run, a full disk, a missing tool) must not excuse later failures of the chat.
        """
        key = (base_sha, cmd)
        cached = self._baseline_results.get(key)
        if cached is not None:
            return cached
        yield StreamDelta(reasoning=f"\n▶ Checking `{cmd}` on the base {base_sha[:7]} (did it fail before this change?)\n")
        root = self.cfg.resolved_worktree_root / ".baselines"
        try:
            root.mkdir(parents=True, exist_ok=True)
            for old in root.iterdir():  # left behind by a hard kill
                try:
                    if time.time() - old.stat().st_mtime > 6 * 3600:
                        shutil.rmtree(old, ignore_errors=True)
                except OSError:
                    pass
            tmp = _same_length_dir(root, cwd)
        except OSError:
            return None
        try:
            add = subprocess.run(
                landing.git_cmd("worktree", "add", "-q", "--detach", str(tmp), base_sha),
                cwd=str(cwd), capture_output=True, text=True, timeout=120, env=landing.git_env(),
            )
            if add.returncode != 0:
                self._log(f"baseline checkout of {base_sha[:7]} failed: {_short(add.stderr, 200)}")
                return None
            item = yield from self._run_one_test(cmd, tmp, env, timeout, cancel_event, quiet=True)
            if item is None:
                result: dict[str, Any] = {"cmd": cmd, "rc": 0, "tail": ""}
                self._baseline_results[key] = result
                return result
            return {**item, "root": str(tmp)}
        except (OSError, subprocess.SubprocessError) as exc:
            self._log(f"baseline check of `{cmd}` failed: {exc}")
            return None
        finally:
            subprocess.run(landing.git_cmd("worktree", "remove", "--force", str(tmp)), cwd=str(cwd),
                           capture_output=True, timeout=60, env=landing.git_env())
            shutil.rmtree(tmp, ignore_errors=True)
            subprocess.run(landing.git_cmd("worktree", "prune"), cwd=str(cwd), capture_output=True, timeout=60,
                           env=landing.git_env())

    def _test_baseline(self, turn: _ChatTurn | None, cwd: Path) -> str:
        """The commit this chat's work started from (where a failing test is re-checked)."""
        if turn is None or not turn.in_worktree:
            return ""
        fork = self.sessions.get(turn.session_id).get("fork_sha", "") or turn.fork_sha
        if not fork:
            return ""
        return landing.rev_parse(cwd, f"{fork}^{{commit}}") or ""

    @staticmethod
    def _test_failure_summary(failures: list[dict[str, Any]]) -> str:
        return "; ".join(
            f"`{item['cmd']}` "
            + (f"rc={item['rc']}" if item.get("rc") is not None else "did not finish")
            + (f", not the failure the base {str(item['base_sha'])[:7]} has" if item.get("base_rc") else "")
            for item in failures
        )

    @staticmethod
    def _test_feedback(failures: list[dict[str, Any]], waived: list[dict[str, Any]] | None = None) -> str:
        lines = [
            "HARNESS TEST GATE FAILED. The harness ran the configured test commands after your review and "
            "these failed. Fix the cause (or, if a failure is unrelated to this change and was already "
            "failing before, say so explicitly), then end with your verdict line again:",
        ]
        for item in failures:
            rc = item.get("rc")
            lines.append(f"- `{item['cmd']}` → " + (f"exit code {rc}" if rc is not None else "did not finish"))
            tail = str(item.get("tail") or "").strip()
            if tail:
                lines.append("```\n" + tail[-1500:] + "\n```")
            if item.get("base_rc"):
                base = str(item.get("base_sha") or "")[:7]
                new_lines = [str(line) for line in item.get("new_lines") or []]
                if new_lines:
                    lines.append(
                        f"  It fails on the base {base} too (exit code {item['base_rc']}), but these failure "
                        "lines are new in this change's output (paths, times and ids masked); they are what counts:"
                    )
                    lines.append("```\n" + "\n".join(new_lines[:40])[:1500] + "\n```")
                else:
                    lines.append(
                        f"  It fails on the base {base} too (exit code {item['base_rc']}), but the two runs "
                        "could not be shown to fail the same way, so it counts."
                    )
        for item in waived or []:
            lines.append(
                f"- Not counted: `{item['cmd']}` (exit code {item.get('rc')}) fails exactly the same way on the "
                f"base {str(item.get('base_sha') or '')[:7]}; it was already failing before this change."
            )
        return "\n".join(lines)

    # ------------------------------------------------------------ turn records

    def _refork_pending_line(self, session: dict[str, Any] | None) -> str:
        """One sentence about a chat's rebuilt, not yet committed work ("" = none pending)."""
        tip = self._refork_pending(session or {})
        if not tip:
            return ""
        base = (session or {}).get("base_branch") or "the base branch"
        old = str((session or {}).get("refork_head") or "")
        return (
            f"This chat's work{' (commit ' + old[:7] + ')' if old else ''} could not land as it was, so its branch "
            f"was rebuilt on the newest {base} ({tip[:7]}); the rebuilt work is not committed yet. "
            "Reply `continue` to finish it."
        )

    def _gate_note(self, record: dict[str, Any], session: dict[str, Any] | None = None) -> str:
        """What the gate should know about this chat's last tree turn (and a pending rebuild)."""
        pending = self._refork_pending_line(session)
        if not record:
            if not pending:
                return ""
            return (
                "Harness note (from the harness, not the user): " + pending
                + " If the user wants it finished, tell them to reply `continue` (answer, do not forward)."
            )
        status = str(record.get("status") or "")
        stage = ""
        if record.get("stage_name"):
            stage = (
                f" at Stage {int(record.get('stage_idx', 0)) + 1}/{record.get('total_stages', '?')}"
                f" · {record['stage_name']}"
            )
        words = {
            TURN_DONE: "finished",
            TURN_FAILED: "failed" + stage,
            TURN_CANCELLED: "was stopped" + stage,
            TURN_INTERRUPTED: "was interrupted by a harness restart" + stage,
            TURN_QUESTION: "stopped with a question from the Planner",
            TURN_RUNNING: "is still running" + stage,
            TURN_REVIEWED: "finished every stage, but its reviewed work was not committed or landed yet",
        }
        lines = [
            "Harness note (from the harness, not the user): the last coding-tree turn in this chat "
            + words.get(status, status or "ended")
            + (f": {record.get('error')}" if record.get("error") and status != TURN_DONE else "")
            + "."
        ]
        if status in _RESUMABLE:
            lines.append(
                "If the user wants that work finished, it resumes from the last finished stage when they reply "
                "`continue` (answer by telling them that, do not forward)."
            )
        elif pending:
            lines.append(
                pending + " If the user wants it finished, tell them to reply `continue` (answer, do not forward)."
            )
        final = str(record.get("final_text") or "").strip()
        if final:
            lines.append("Its final report to the user:\n" + final[-_FINAL_REPORT_NOTE_CHARS:])
        return "\n".join(lines)

    def resolve_chat_role(self, chat_key: str, chat_role: str) -> str:
        """Remember each chat's role; a request without one gets the role the chat had before."""
        if not chat_key or chat_key.startswith("anon-"):
            return chat_role
        try:
            remembered = str(self.sessions.get(chat_key).get("chat_role") or "")
            if chat_role:
                if chat_role != remembered:
                    self.sessions.update(chat_key, chat_role=chat_role)
                return chat_role
        except Exception as exc:  # noqa: BLE001 - never fail a request over this
            self._log(f"chat={chat_key} chat role memory unavailable: {exc}")
            return chat_role
        if remembered in ("main", "task"):
            self._log(f"chat={chat_key} request without a chat role: using the remembered role {remembered!r}")
            return remembered
        return chat_role

    def _work_note(self, record: dict[str, Any], session: dict[str, Any] | None = None) -> str:
        """Where the work of a turn record went (commit / lander / rebuild), as one sentence.

        A rebuild pending on the chat's session wins over what the record says: after it the
        record's commit is no longer what lands (a crash may have kept the record from saying so).
        """
        pending = self._refork_pending_line(session)
        if pending:
            return pending
        already = str(record.get("landed_already") or "")
        if already:
            return f"Everything it changed was already on the base ({already[:7]}): nothing was left to land."
        empty = str(record.get("rebuilt_empty") or "")
        if empty:
            return (
                "After a land conflict the resolution kept the base's version everywhere, so nothing was left "
                f"to land; its earlier work is commit {empty}."
            )
        head = str(record.get("land_head") or "")
        if head and record.get("land_queued"):
            return f"Its work was committed as {head[:7]} and handed to the lander; it may still land."
        if head:
            return f"Its work was committed as {head[:7]} on the chat's branch."
        rebuilt = str(record.get("rebuilt") or "")
        if rebuilt:
            old = str(record.get("rebuilt_head") or "")
            return (
                f"Its work{' (commit ' + old[:7] + ')' if old else ''} was rebuilt on the newest base "
                f"({rebuilt[:7]}) after a land conflict."
            )
        return "Nothing was committed by it."

    def turn_end_note(self, chat_key: str, run_id: str = "", *, restarting: bool = False) -> str:
        """What a stopped, cut or crashed run left behind, for the line that ends its answer.

        Says honestly whether work was committed or handed to the lander (a stop during the
        lander wait does not undo that) and only offers `continue` when it can resume something.
        """
        record = self.turn_states.load(chat_key)
        if not record or (run_id and record.get("run_id") != run_id):
            return "Nothing was landed."
        status = str(record.get("status") or "")
        head = str(record.get("land_head") or "")
        later = " once it is back" if restarting else ""
        session = self.sessions.get(chat_key)
        if status == TURN_DONE and self._refork_pending(session):
            # The turn itself finished (its rebuild round stopped or was deferred): the
            # rebuilt work still waits in the worktree.
            return self._refork_pending_line(session).replace("Reply `continue`", f"Reply `continue`{later}")
        if record.get("landed_already") or record.get("rebuilt_empty"):
            return self._work_note(record)
        if head and record.get("land_queued"):
            return f"Work was committed as {head[:7]} and handed to the lander; it may still land."
        if head:
            return f"Work was committed as {head[:7]} on the chat's branch (not handed to the lander yet)."
        rebuilt = str(record.get("rebuilt") or "")
        if rebuilt:
            return (
                f"The chat's branch was rebuilt on the newest base ({rebuilt[:7]}) after a land conflict, "
                f"but not committed again yet: reply `continue`{later} to finish it."
            )
        if status == TURN_REVIEWED:
            return (
                "All stages had finished, but nothing was committed or landed yet. "
                f"Reply `continue`{later} to commit and land the reviewed work."
            )
        if status == TURN_DONE:
            return "The turn had already finished."
        if status in _RESUMABLE or status == TURN_RUNNING:
            return f"Nothing was landed. Reply `continue`{later} to resume from the last finished stage."
        return "Nothing was landed."

    def _status_reply(self, chat_key: str) -> str:
        record = self.turn_states.load(chat_key)
        if not record:
            return "Nothing is running in this chat."
        status = str(record.get("status") or "")
        where = self.turn_status_line(chat_key)
        if status == TURN_RUNNING:
            return f"⏳ Working: {where}."
        text = f"Nothing is running. Last tree turn: {status}" + (f" ({where})" if where and status != TURN_DONE else "")
        if record.get("error") and status != TURN_DONE:
            text += f": {record['error']}"
        if status in _RESUMABLE:
            text += "\nReply `continue` to resume it from the last finished stage."
        else:
            pending = self._refork_pending_line(self.sessions.get(chat_key))
            if pending:
                text += "\n" + pending
        return text

    def _resume_stage_index(self, record: dict[str, Any], stages: list[StageConfig]) -> int:
        first_non_gate = next((i for i, s in enumerate(stages) if s.mode != "gate"), 0)
        try:
            idx = int(record.get("next_idx", first_non_gate))
        except (TypeError, ValueError):
            idx = first_non_gate
        return min(max(idx, first_non_gate), len(stages) - 1) if stages else 0

    def _route(
        self,
        model: str,
        messages: list[dict[str, Any]],
        session_id: str,
        opts: _RunOptions,
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Decide how a pipeline request runs. Returns ``(direct_reply, messages)``."""
        stages = self.cfg.pipelines.get(model) or []
        text = last_user_text(messages)
        norm = _normalize_answer(text)
        record = self.turn_states.load(session_id)
        session = self.sessions.get(session_id)
        status = str(record.get("status") or "")
        same_model = bool(record) and record.get("model") == model and bool(record.get("total_stages"))
        if same_model and int(record.get("total_stages") or 0) != len(stages):
            same_model = False  # the pipeline changed since; its stage numbers mean something else

        if same_model and record.get("fingerprint") == opts.fingerprint:
            # The very same turn again (a client retry after a restart, or a regenerate):
            # never run a finished tree twice; resume an unfinished one.
            if status in (TURN_DONE, TURN_QUESTION) and record.get("final_text"):
                return "↺ Already answered (this message ran before):\n\n" + str(record["final_text"]), messages
            if status == TURN_DONE:
                # Finished, but its answer was never saved (a hard kill during the lander wait):
                # never run the whole tree a second time.
                return "↺ This message already ran to the end. " + self._work_note(record, session), messages
            if status in _RESUMABLE:
                opts.resume = record
                return None, messages
        if same_model and status in _RESUMABLE:
            if norm in CONTINUE_ANSWERS:
                opts.resume = record
                return None, messages
            if norm in RESTART_ANSWERS:
                opts.resume = record
                opts.restart = True
                return None, messages
        if norm in CONTINUE_ANSWERS and self._refork_pending(session):
            # Nothing to resume, but the chat's rebuilt work waits uncommitted in its worktree
            # (a rebuild round was stopped or deferred): `continue` runs the tree on it, it is
            # never just answered by the gate.
            opts.force_tree = True
            opts.gate_note = self._gate_note(record, session)
            return None, messages
        if norm in STATUS_ANSWERS:
            return self._status_reply(session_id), messages
        if norm in STOP_ANSWERS:
            return "Nothing is running in this chat.", messages

        if opts.chat_role == "main":
            action, cut, task = parse_main_route(messages)
            if action == "new":
                return new_chat_fallback(task), messages
            if action == "nothing_pending":
                return "Nothing pending; send `!new <task>`.", messages
            if action == "here":
                opts.force_tree = True
                messages = cut
            else:
                stripped, override = _parse_routing_override(messages)
                if override == "force_tree":
                    # `!code X` / `!tree X` is a dev task too: the main chat asks here/new first,
                    # whatever the prefix says (only an explicit `here` runs the tree here).
                    return route_question(last_user_text(stripped)), messages
                opts.gate_only = True
                opts.route_task = text
        elif opts.chat_role == "task" and _is_first_user_turn(messages):
            opts.force_tree = True
        opts.gate_note = self._gate_note(record, session)
        if same_model and status in _RESUMABLE and not record.get("offered"):
            where = self.turn_status_line(session_id).split(", ")[0]
            opts.offer_line = (
                f"\n\n(The last coding task stopped{' at ' + where if where else ''}"
                + (f": {record.get('error')}" if record.get("error") else "")
                + ". Reply `continue` to resume it from there.)"
            )
        return None, messages

    def _main_stages(self, stages: list[StageConfig]) -> list[StageConfig] | None:
        """Main chat: the pipeline's own gate, or ``main_gate_model`` as a read-only gate in front."""
        if any(stage.mode == "gate" for stage in stages):
            return stages
        gate_src = self.cfg.single_models.get(self.cfg.main_gate_model or "")
        if gate_src is None:
            return None
        gate = replace(gate_src, mode="gate", sandbox="read-only", branches=[])
        return [gate, *stages]

    def _run_pipeline(
        self,
        stages: list[StageConfig],
        messages: list[dict[str, Any]],
        session_id: str,
        cwd: Path,
        cancel_event: threading.Event | None,
        *,
        turn: _ChatTurn | None = None,
        opts: _RunOptions | None = None,
    ) -> Iterator[StreamDelta]:
        opts = opts or _RunOptions()
        if not stages:
            yield StreamDelta(is_error=True, error_text="Pipeline has no configured stages.")
            return

        messages, routing_override = _parse_routing_override(messages)
        if opts.force_tree and routing_override != "force_qa":
            routing_override = "force_tree"
        first_non_gate_idx = next((i for i, s in enumerate(stages) if s.mode != "gate"), 0)
        total_stages = len(stages)
        usage_sum: dict[str, int] = {}
        usage_rows: list[dict[str, Any]] = []
        plan_path: Path | None = None
        plan_text = ""
        exec_summary = ""
        last_reverted_paths: list[str] = []
        fanout_offer = False  # the Planner just ran with the harness-packages instructions
        run_wrote = False
        start_idx = 0
        resume = opts.resume
        record: dict[str, Any] | None = None
        cur_snap = ""
        resumed_stage_note = False

        if resume and not opts.restart and str(resume.get("status")) == TURN_REVIEWED:
            # Every stage finished in an earlier run; only its commit/land step is left.
            yield from self._resume_reviewed(resume, session_id, turn, opts, cancel_event)
            return

        if resume:
            start_idx = self._resume_stage_index(resume, stages)
            if opts.restart:
                start_idx = first_non_gate_idx
            else:
                plan_text = str(resume.get("plan_text") or "")
                raw_plan_path = str(resume.get("plan_path") or "")
                plan_path = Path(raw_plan_path) if raw_plan_path else None
                exec_summary = str(resume.get("exec_summary") or "")
                last_reverted_paths = [str(p) for p in resume.get("last_reverted") or []]
                fanout_offer = bool(resume.get("fanout_offer"))
                run_wrote = bool(resume.get("wrote"))
            task_ctx = str(resume.get("prompt_ctx") or "")
            task_plain = str(resume.get("prompt_plain") or task_ctx)
            resumed_stage_note = str(resume.get("status")) == TURN_INTERRUPTED and not opts.restart
            if opts.restart:
                yield StreamDelta(reasoning=f"\n↻ Starting the last task over from Stage {start_idx + 1}/{total_stages}\n")
            else:
                yield StreamDelta(
                    reasoning=(
                        f"\n↻ Resuming the last task from Stage {start_idx + 1}/{total_stages} · "
                        f"{stages[start_idx].name} (finished stages are not re-run)\n"
                    )
                )
        else:
            task_ctx = _extract_user_prompt(messages, include_context=True)
            task_plain = _extract_user_prompt(messages, include_context=False)
        if not task_ctx.strip():
            yield StreamDelta(is_error=True, error_text="Empty prompt in request messages.")
            return

        def _save(**fields: Any) -> None:
            if record is None:
                return
            if turn is not None:
                # Landing problems found so far live in the record too: a `continue` after a
                # later stage failed must still force FAIL (they are not only in memory).
                record.update(
                    land_blockers=list(turn.land_blockers),
                    merge_conflicts=dict(turn.merge_conflicts),
                    review_line=turn.review_line,
                    turn_wrote=bool(turn.wrote),
                    exec_ran=bool(turn.exec_ran),
                    refork_seen=dict(turn.refork_seen),
                )
            record.update(fields)
            self.turn_states.save(session_id, record)

        def _final_usage() -> dict[str, Any] | None:
            if not usage_sum and not usage_rows:
                return None
            return {**usage_sum, "stages": list(usage_rows)}

        def _note_usage(stage_name: str, provider: str, usage: dict[str, Any] | None) -> None:
            norm = _normalize_usage(usage)
            if not norm:
                return
            _add_usage(usage_sum, usage)
            usage_rows.append({"stage": stage_name, "provider": provider, **norm})

        idx = start_idx
        exc_mark: int | None = None
        exc_head = ""
        try:
            for idx in range(start_idx, total_stages):
                stage = stages[idx]
                if _stopping(cancel_event):
                    return

                stage_num = idx + 1
                is_final_stage = idx == total_stages - 1
                fanout_check = fanout_offer and stage.mode == "exec"
                fanout_offer = False

                # ---------------------------------------------------------- front-door gate
                if stage.mode == "gate":
                    if routing_override == "force_tree" and not is_final_stage and not opts.gate_only:
                        yield StreamDelta(
                            reasoning="\n⚡ Prefix bypass → skipping Front-Door Q&A straight to Planner...\n"
                        )
                        continue
                    force_qa = routing_override == "force_qa"
                    gate_cwd = cwd

                    def _gate_prompt(cand: StageConfig, resumed: bool, _retry: bool) -> tuple[str, str | None]:
                        shown = _extract_user_prompt(messages, include_context=not resumed)
                        prompt = _build_gate_prompt(
                            shown, force_qa=force_qa, image_root=gate_cwd, context_note=opts.gate_note
                        )
                        fresh = None
                        if resumed:
                            fresh = _build_gate_prompt(
                                task_ctx, force_qa=force_qa, image_root=gate_cwd, context_note=opts.gate_note
                            )
                        return prompt, fresh

                    gate_res = yield from self._run_stage_attempts(
                        stage,
                        stage_num=stage_num,
                        total_stages=total_stages,
                        session_id=session_id,
                        cwd=cwd,
                        cancel_event=cancel_event,
                        build_prompt=_gate_prompt,
                        show_content=False,
                        own_worktree=False,
                        pre_snap="",
                    )
                    if gate_res.get("cancelled"):
                        return
                    if not gate_res.get("succeeded"):
                        yield StreamDelta(
                            content=(
                                f"✗ Stage {stage_num}/{total_stages} · {stage.name} failed: "
                                f"{str(gate_res.get('error') or 'failed').rstrip('. ')}. "
                                "Nothing ran. Send the message again to retry."
                            )
                        )
                        return
                    _note_usage(stage.name, str(gate_res.get("provider")), gate_res.get("usage"))
                    gate_output = str(gate_res.get("output") or "")
                    wants_tree = gate_wants_tree(gate_output) and not force_qa and not is_final_stage
                    self._log(
                        f"gate chat={_chat_slug(session_id)} role={opts.chat_role or '-'} "
                        f"decision={'forward' if wants_tree else 'answer'}"
                    )
                    if wants_tree and opts.gate_only:
                        yield StreamDelta(content=route_question(opts.route_task or task_plain), usage=_final_usage())
                        return
                    if wants_tree:
                        yield StreamDelta(reasoning="\n↳ Dev task → forwarding verbatim to Planner...\n")
                        continue
                    answer = strip_forward_marker(gate_output)
                    if opts.offer_line and "`continue`" not in answer:
                        answer += opts.offer_line
                        self.turn_states.update(session_id, offered=True)
                    yield StreamDelta(content=answer, usage=_final_usage())
                    return

                # ---------------------------------------------------------- tree stages
                if record is None:
                    if not resume:
                        # This run's record replaces the chat's last one: an unfinished turn's
                        # landing problems move to the chat's record first.
                        self._adopt_unfinished_turn(turn, self.turn_states.load(session_id))
                    record = dict(resume) if resume else {}
                    record.update(
                        run_id=opts.run_id,
                        model=opts.model,
                        fingerprint=opts.fingerprint or record.get("fingerprint", ""),
                        status=TURN_RUNNING,
                        started=time.time(),
                        total_stages=total_stages,
                        role=opts.chat_role,
                        prompt_ctx=task_ctx,
                        prompt_plain=task_plain,
                        error="",
                        final_text="",
                        offered=False,
                        pid=os.getpid(),
                    )
                    # Per-run bookkeeping never carries over from the record being resumed.
                    record.update(land_head="", land_queued=False, interrupt_undone=False, rebuilt="")
                    if not resume:
                        record.update(
                            next_idx=idx, plan_text="", plan_path="", exec_summary="", wrote=False,
                            snapshot="", start_snapshot="", land_blockers=[], merge_conflicts={},
                            review_line=None, turn_wrote=False, exec_ran=False,
                        )
                    if opts.restart:
                        record.update(
                            next_idx=idx, plan_text="", plan_path="", exec_summary="", last_reverted=[],
                            wrote=False, snapshot="", land_blockers=[], merge_conflicts={},
                            review_line=None, turn_wrote=False, exec_ran=False,
                        )
                    if turn is not None and resume and not opts.restart:
                        # What the earlier run of this turn found out (a failed parallel branch, a
                        # patch that did not apply, a failed test gate...) still forces FAIL.
                        self._restore_turn_state(turn, resume)
                    _save()
                    if turn is not None and run_wrote:
                        # Resuming after the Executor finished in an earlier turn: its edits are
                        # in the worktree and this turn must commit them once reviewed.
                        turn.wrote = True
                _save(stage_idx=idx, stage_name=stage.name)

                if turn is not None:
                    # Read-only gates may run in the shared checkout; everything past the
                    # gate (plan files, edits, reviews) runs in the chat's own worktree.
                    if not (yield from self._ensure_turn_worktree(turn, cancel_event)):
                        if not _stopping(cancel_event):
                            _save(status=TURN_FAILED, error="could not set up the chat's worktree")
                        return
                    cwd = turn.cwd
                    if any(_stage_writes(st) for st in stages[idx:]):
                        # This run goes on to writing stages: a conflict an earlier turn left is
                        # rebuilt now, before this stage, so every stage works on the rebuilt
                        # branch (and the snapshot below is taken after it).
                        yield from self._refork_before_write(turn)
                        if turn.refork_stuck:
                            _save(status=TURN_FAILED, error="the chat's branch was left mid-rebuild")
                            return
                own = self._own_worktree(turn, cwd)
                # (A stage a restart or hard kill cut short was already undone when the turn
                # entered the worktree: `_undo_interrupted_stage`.)
                if own and not cur_snap:
                    if opts.restart and resume:
                        # `start over`: back to where the abandoned attempt began (its edits are
                        # kept as a patch), so the new Planner and Executor start clean.
                        start_snap = str(resume.get("start_snapshot") or "")
                        if start_snap and landing.rev_parse(cwd, "HEAD") in {
                            landing.rev_parse(cwd, f"{start_snap}^") or "-",
                            start_snap,
                        }:
                            yield from self._restore_partial(
                                cwd, start_snap, "the abandoned attempt", turn.slug if turn else "chat", turn
                            )
                    cur_snap = self._snapshot(cwd)
                    if not record.get("start_snapshot"):
                        _save(start_snapshot=cur_snap)
                    _save(snapshot=cur_snap)
                if own and stage.mode == "review" and self._refork_review_view(turn, cwd):
                    # Rebuilt files the base ignores that an undo or retry dropped from the
                    # index are staged again, so the Reviewer (parallel branches too) sees them,
                    # and the snapshot an undo of this stage goes back to holds them.
                    cur_snap = self._snapshot(cwd)
                    _save(snapshot=cur_snap)
                review_base = self._review_base(turn)
                writes = _stage_writes(stage)
                is_git = (cwd / ".git").exists()
                pre_head = landing.rev_parse(cwd, "HEAD") if writes and is_git else ""
                # What a harness error mid-stage undoes: this stage's edits and its landing problems.
                exc_mark = len(turn.land_blockers) if turn is not None else 0
                exc_head = pre_head

                fanout_pkgs: list[fanout.WorkPackage] = []
                branch_preambles: list[str] | None = None
                # While a rebuild of the chat's branch has not landed, its conflicts are resolved
                # in the worktree as one change: one Executor, never parallel branches or fan-out
                # (colliding edits of the conflicted files would be left as they were). Decided
                # here, after any attach-time rebuild for this stage ran.
                refork_open = stage.mode == "exec" and bool(self._refork_note(turn, "exec"))
                if refork_open and len(stage.branches) > 1:
                    single = stage.branches[0]
                    yield StreamDelta(
                        reasoning=(
                            f"\n↻ {stage.name}: one Executor ({single.name}) instead of {len(stage.branches)} "
                            "parallel branches while the rebuilt branch has not landed\n"
                        )
                    )
                    stage = single
                    writes = _stage_writes(stage)
                    pre_head = landing.rev_parse(cwd, "HEAD") if writes and is_git else ""
                    exc_head = pre_head
                if fanout_check and not refork_open:
                    fanout_pkgs, fanout_err = fanout.plan_packages(plan_text, cwd, self.cfg.exec_fanout_max)
                    if fanout_pkgs:
                        branch_preambles = [
                            fanout.branch_preamble(pkg, pkg_idx, fanout_pkgs, stage.name)
                            for pkg_idx, pkg in enumerate(fanout_pkgs)
                        ]
                        stage = self._fanout_stage(stage, fanout_pkgs)
                        yield StreamDelta(
                            reasoning=(
                                f"\n⇉ Fan-out: {len(fanout_pkgs)} parallel executors: "
                                + ", ".join(pkg.name for pkg in fanout_pkgs)
                                + "\n"
                            )
                        )
                    elif fanout_err:
                        yield StreamDelta(reasoning=f"\n⇉ Fan-out rejected: {fanout_err} → single Executor\n")

                stage_prompt_text = task_ctx if idx == first_non_gate_idx else task_plain
                retry_note = resumed_stage_note and idx == start_idx and not own

                def _tree_prompt(
                    cand: StageConfig,
                    _resumed: bool,
                    retry: bool,
                    *,
                    feedback: str = "",
                    _idx: int = idx,
                    _review_base: str = review_base,
                    _cwd: Path = cwd,
                    _note: bool = retry_note,
                    _up: str = stage_prompt_text,
                ) -> tuple[str, str | None]:
                    if cand.mode == "plan":
                        prompt = _build_planner_prompt(
                            _up,
                            self.cfg.forbidden_prefixes,
                            fanout_max=(self.cfg.exec_fanout_max if self._fanout_offered(stages, _idx) else 0),
                        )
                    elif cand.mode == "review":
                        # (each attempt: a retry's restore drops staged ignored rebuilt files)
                        self._refork_review_view(turn, _cwd)
                        prompt = _build_reviewer_prompt(
                            _up,
                            plan_path,
                            plan_text,
                            exec_summary,
                            _git_change_snapshot(_cwd, since=_review_base),
                            self.cfg.test_commands,
                            self.cfg.forbidden_prefixes,
                            last_reverted_paths,
                            harness_commits=turn is not None,
                            image_root=_cwd,
                            test_feedback=feedback,
                            known_problems=self._known_problems(turn),
                            test_notes=self._test_waiver_notes(turn),
                        )
                    elif cand.mode == "gate":
                        prompt = _build_gate_prompt(_up, image_root=_cwd)
                    else:
                        prompt = _build_executor_prompt(
                            _up,
                            plan_path,
                            plan_text,
                            self.cfg.forbidden_prefixes,
                            harness_commits=turn is not None,
                        )
                    if turn is not None and cand.mode in ("plan", "exec", "review"):
                        prompt += self._refork_note(turn, cand.mode)
                    if (retry or _note) and _stage_writes(cand):
                        prompt += (
                            "\n\nNote from the harness: an earlier attempt at this stage stopped midway, so some "
                            "of its edits may already be in the files. Check `git status` / `git diff` first, "
                            "then finish the job."
                        )
                    return prompt, None

                if len(stage.branches) > 1:
                    branch_result: dict[str, Any] = {}
                    yield from self._run_parallel_branches(
                        stage,
                        stage_num,
                        total_stages,
                        is_final_stage,
                        stage_prompt_text,
                        session_id,
                        cwd,
                        plan_path,
                        plan_text,
                        exec_summary,
                        last_reverted_paths,
                        cancel_event,
                        branch_result,
                        branch_preambles=branch_preambles,
                        review_base=review_base,
                        turn=turn,
                    )
                    result = {
                        "succeeded": bool(branch_result.get("succeeded")),
                        "cancelled": bool(branch_result.get("cancelled")),
                        "error": str(branch_result.get("error") or f"Parallel stage '{stage.name}' failed"),
                        "output": str(branch_result.get("output") or "").strip(),
                        "usage": branch_result.get("usage"),
                        "provider": "parallel",
                    }
                else:
                    branch_result = {}
                    result = yield from self._run_stage_attempts(
                        stage,
                        stage_num=stage_num,
                        total_stages=total_stages,
                        session_id=session_id,
                        cwd=cwd,
                        cancel_event=cancel_event,
                        build_prompt=_tree_prompt,
                        show_content=is_final_stage,
                        own_worktree=own,
                        pre_snap=cur_snap,
                        turn=turn,
                    )

                reverted_now: list[str] = []
                # Blockers the write guard adds past this point belong to this stage: an undo of
                # the stage's edits takes them back (`_forget_undone_stage`).
                guard_mark = len(turn.land_blockers) if turn is not None else 0
                if writes:
                    reverted_now = yield from self._guard_stage_writes(stage, cwd, pre_head, own, turn)

                if result.get("cancelled") or _stopping(cancel_event):
                    if own and cur_snap:
                        undone = yield from self._restore_partial(cwd, cur_snap, f"stopped {stage.name}", turn.slug if turn else "chat", turn)
                        self._forget_undone_stage(turn, guard_mark, undone, cwd, pre_head)
                    return
                if not result.get("succeeded"):
                    if own and cur_snap:
                        undone = yield from self._restore_partial(cwd, cur_snap, f"failed {stage.name}", turn.slug if turn else "chat", turn)
                        self._forget_undone_stage(turn, guard_mark, undone, cwd, pre_head)
                    error = _short(str(result.get("error") or "failed"), 400).rstrip(". ")
                    _save(status=TURN_FAILED, error=error, next_idx=idx, stage_idx=idx, stage_name=stage.name)
                    where = f"Stage {stage_num}/{total_stages} · {stage.name}"
                    tail = " The chat's worktree is back to where the last finished stage left it." if own else ""
                    yield StreamDelta(
                        content=(
                            f"\n\n✗ Stopped at {where}: {error}. Nothing was landed.{tail} "
                            f"Reply `continue` to retry from the {stage.name}"
                            + (" (the plan is kept)" if plan_text and stage.mode != "plan" else "")
                            + ", or `start over`."
                        ),
                        usage=_final_usage(),
                    )
                    return

                _note_usage(stage.name, str(result.get("provider")), result.get("usage"))
                if turn is not None and stage.mode == "review":
                    self._refork_seen_refresh(turn)  # the Reviewer's own edits count as seen
                stage_output = str(result.get("output") or "").strip()
                branch_texts = list(branch_result.get("branch_texts") or [stage_output])
                branch_errors = list(branch_result.get("branch_errors") or [])
                if turn is not None and branch_result:
                    turn.merge_conflicts.update(branch_result.get("merge_conflicts") or {})
                    for failure in branch_result.get("merge_failed") or []:
                        turn.land_blockers.append(f"a parallel branch's patch was not fully applied ({failure})")
                    if writes and stage.mode == "exec":
                        for failure in branch_errors:
                            turn.land_blockers.append(f"parallel branch failed, its work is missing ({_short(failure, 160)})")

                if stage.mode == "plan":
                    plan_text = stage_output
                    plans_dir = cwd / ".harness_tree" / "plans"
                    plan_path = plans_dir / f"{_safe_session_slug(session_id)}.md"
                    try:
                        plans_dir.mkdir(parents=True, exist_ok=True)
                        _ensure_git_exclude(cwd, ".harness_tree/")
                        plan_path.write_text(plan_text + "\n", encoding="utf-8")
                    except OSError as exc:
                        yield StreamDelta(reasoning=f"\n⚠ Could not write plan file {plan_path}: {exc}\n")
                    if QUESTION_MARKER in plan_text:
                        question_text = _extract_user_question(plan_text)
                        _save(status=TURN_QUESTION, next_idx=idx + 1, plan_text=plan_text, plan_path=str(plan_path))
                        yield StreamDelta(content=question_text, usage=_final_usage())
                        return
                    fanout_offer = len(stage.branches) <= 1 and self._fanout_offered(stages, idx)

                elif stage.mode == "exec":
                    run_wrote = run_wrote or writes
                    exec_summary = stage_output
                    if fanout_pkgs:
                        exec_summary = yield from self._fanout_exec_summary(fanout_pkgs, branch_result, stage_output)
                    elif branch_result:
                        notes: list[str] = []
                        if branch_errors:
                            notes.append(
                                "⚠ Parallel branches that FAILED (their work is missing): " + "; ".join(branch_errors)
                            )
                        if branch_result.get("apply_errors"):
                            notes.append(
                                "⚠ Patches that did NOT merge cleanly (those files were left as they were): "
                                + "; ".join(branch_result["apply_errors"])
                            )
                        if notes:
                            exec_summary = "\n".join(notes) + ("\n\n" + stage_output if stage_output else "")
                    last_reverted_paths = reverted_now

                elif stage.mode == "review":
                    review_texts = branch_texts
                    if self.cfg.test_commands and (run_wrote or (turn is not None and turn.wrote)) and not branch_result:
                        verdict, _line = landing.parse_review_verdict(stage_output)
                        rounds_left = max(0, int(self.cfg.test_fix_rounds or 0))
                        while verdict == "PASS":
                            if own and turn is not None:
                                # Rebuilt files the base ignores, unstaged by a stage retry's
                                # restore: into the snapshot, so the restore undoes test writes there.
                                self._refork_restage(turn)
                            test_snap = self._snapshot(cwd) if own else ""
                            waived: list[dict[str, Any]] = []
                            failures = yield from self._run_test_commands(
                                cwd, cancel_event, baseline_sha=self._test_baseline(turn, cwd), waived=waived
                            )
                            if own and test_snap:
                                landing.restore_worktree_state(cwd, test_snap)  # drop files the tests wrote
                            if _stopping(cancel_event):
                                if own and cur_snap:
                                    undone = yield from self._restore_partial(cwd, cur_snap, f"stopped {stage.name}", turn.slug if turn else "chat", turn)
                                    self._forget_undone_stage(turn, guard_mark, undone, cwd, pre_head)
                                return
                            self._note_test_waivers(turn, waived)
                            if not failures:
                                if waived:
                                    yield StreamDelta(
                                        content=(
                                            "\n\n✓ Harness test gate: no new failures ("
                                            + ", ".join(f"`{w['cmd']}`" for w in waived)
                                            + " fails exactly as on the base, not counted)\n"
                                        )
                                    )
                                else:
                                    yield StreamDelta(content="\n\n✓ Harness test gate passed: " + ", ".join(f"`{c}`" for c in self.cfg.test_commands) + "\n")
                                break
                            summary = self._test_failure_summary(failures)
                            if rounds_left <= 0:
                                if turn is not None:
                                    turn.land_blockers.append(f"harness test gate failed: {_short(summary, 200)}")
                                yield StreamDelta(content=f"\n\n✗ Harness test gate failed: {summary}\n")
                                break
                            rounds_left -= 1
                            yield StreamDelta(
                                content=f"\n\n⚠ Harness test gate failed ({summary}) → sending the failures back to the Reviewer...\n\n"
                            )
                            feedback = self._test_feedback(failures, waived)
                            pre_fix_head = landing.rev_parse(cwd, "HEAD") if is_git else ""
                            if own:
                                # The gate's restore unstaged ignored rebuilt files: staged again
                                # before the snapshot, so undoing the fix round keeps them.
                                self._refork_restage(turn)
                            # The Reviewer-approved state: a fix round that does not finish is
                            # undone back to it (kept as a patch), never committed half-done.
                            fix_snap = self._snapshot(cwd) if own else ""

                            def _fix_prompt(cand: StageConfig, resumed: bool, retry: bool, _fb: str = feedback) -> tuple[str, str | None]:
                                return _tree_prompt(cand, resumed, retry, feedback=_fb)

                            fix = yield from self._run_stage_attempts(
                                stage,
                                stage_num=stage_num,
                                total_stages=total_stages,
                                session_id=session_id,
                                cwd=cwd,
                                cancel_event=cancel_event,
                                build_prompt=_fix_prompt,
                                show_content=is_final_stage,
                                own_worktree=own,
                                pre_snap=fix_snap,
                                turn=turn,
                            )
                            fix_mark = len(turn.land_blockers) if turn is not None else 0
                            yield from self._guard_stage_writes(stage, cwd, pre_fix_head, own, turn)
                            if fix.get("cancelled") or _stopping(cancel_event):
                                if own and cur_snap:
                                    undone = yield from self._restore_partial(cwd, cur_snap, f"stopped {stage.name}", turn.slug if turn else "chat", turn)
                                    self._forget_undone_stage(turn, guard_mark, undone, cwd, pre_head)
                                return
                            if not fix.get("succeeded"):
                                if own and fix_snap:
                                    undone = yield from self._restore_partial(
                                        cwd, fix_snap, f"failed {stage.name} test-fix round", turn.slug if turn else "chat", turn
                                    )
                                    self._forget_undone_stage(turn, fix_mark, undone, cwd, pre_fix_head)
                                if turn is not None:
                                    turn.land_blockers.append(f"harness test gate failed: {_short(summary, 200)}")
                                yield StreamDelta(
                                    content=f"\n\n✗ Harness test gate failed ({summary}) and the fix round did not finish: {fix.get('error')}\n"
                                )
                                break
                            _note_usage(stage.name + " (test fix)", str(fix.get("provider")), fix.get("usage"))
                            if turn is not None:
                                self._refork_seen_refresh(turn)
                            stage_output = str(fix.get("output") or "").strip()
                            review_texts = [stage_output]
                            verdict, _line = landing.parse_review_verdict(stage_output)
                    if turn is not None:
                        self._note_stage_for_landing(turn, stage, branch_texts=review_texts, branch_errors=branch_errors)

                if turn is not None and stage.mode != "review":
                    self._note_stage_for_landing(turn, stage, branch_texts=branch_texts, branch_errors=branch_errors)

                cur_snap = self._snapshot(cwd) if own else ""
                _save(
                    next_idx=idx + 1,
                    plan_text=plan_text,
                    plan_path=str(plan_path or ""),
                    exec_summary=exec_summary,
                    last_reverted=list(last_reverted_paths),
                    fanout_offer=fanout_offer,
                    wrote=run_wrote,
                    snapshot=cur_snap,
                )

            if turn is not None:
                turn.completed = True
            # With work to commit, the turn is only done once the commit/land step ran
            # (`_run_isolated_turn` marks it); until then `continue` can still do that step.
            commit_pending = turn is not None and turn.wrote and turn.in_worktree
            _save(status=TURN_REVIEWED if commit_pending else TURN_DONE, next_idx=total_stages, error="")
            final_usage = _final_usage()
            if final_usage:
                yield StreamDelta(usage=final_usage)
        except Exception as exc:  # noqa: BLE001 - a harness bug must still end the turn cleanly
            import traceback

            self._log("pipeline error:\n" + traceback.format_exc())
            stage_name = stages[idx].name if 0 <= idx < total_stages else "?"
            error = f"harness error {type(exc).__name__}: {_short(str(exc), 300)}"
            if self._own_worktree(turn, cwd) and cur_snap:
                try:
                    undone = yield from self._restore_partial(cwd, cur_snap, f"failed {stage_name}", turn.slug if turn else "chat", turn)
                    if exc_mark is not None:
                        self._forget_undone_stage(turn, exc_mark, undone, cwd, exc_head)
                except Exception:  # noqa: BLE001
                    pass
            if record is not None:
                _save(status=TURN_FAILED, error=error, next_idx=max(int(record.get("next_idx", idx) or 0), 0))
            yield StreamDelta(
                content=(
                    f"\n\n✗ Stopped at Stage {idx + 1}/{total_stages} · {stage_name}: {error}. Nothing was landed. "
                    f"Reply `continue` to retry from there."
                )
            )
        finally:
            if record is not None and record.get("status") == TURN_RUNNING:
                if self._shutting_down:
                    _save(status=TURN_INTERRUPTED, error="the harness was stopped while this turn was running")
                elif cancel_event is not None and cancel_event.is_set():
                    _save(status=TURN_CANCELLED, error="stopped (Stop pressed or the connection closed)")
                else:
                    _save(status=TURN_CANCELLED, error="the turn ended early")

    def _run_isolated_turn(
        self,
        model: str,
        messages: list[dict[str, Any]],
        session_id: str,
        cancel_event: threading.Event | None,
        opts: _RunOptions | None = None,
    ) -> Iterator[StreamDelta]:
        opts = opts or _RunOptions(model=model)
        turn = self._open_turn(session_id)
        turn.run_id = opts.run_id
        try:
            yield from self._prepare_turn(turn)

            if model in self.cfg.single_models:
                stage = self._single_stage(model, opts)
                writes = _stage_writes(stage)
                if writes and not (yield from self._ensure_turn_worktree(turn, cancel_event)):
                    return
                if writes:
                    # Whatever an unfinished tree turn left in the worktree is committed with this
                    # turn's edits: its landing problems must not be lost.
                    self._adopt_unfinished_turn(turn, self.turn_states.load(session_id))
                    yield from self._refork_before_write(turn)
                    if turn.refork_stuck:
                        return
                own = writes and self._own_worktree(turn, turn.cwd)
                start_snap = self._snapshot(turn.cwd) if own else ""
                pre_head = landing.rev_parse(turn.cwd, "HEAD") if writes and (turn.cwd / ".git").exists() else ""
                guard_mark = len(turn.land_blockers)
                had_error = False
                # A writing model on a rebuilt branch is told about the rebuild like an Executor.
                note = self._refork_note(turn, "exec") if writes else ""
                for delta in self._run_single_model(
                    stage, messages, session_id, turn.cwd, cancel_event, rollback_on_retry=own, note=note
                ):
                    had_error = had_error or delta.is_error
                    yield delta
                if writes:
                    yield from self._guard_stage_writes(stage, turn.cwd, pre_head, own, turn)
                if had_error or _stopping(cancel_event):
                    if own and start_snap:
                        # Nothing half-done stays in the chat's worktree (saved as a patch).
                        undone = yield from self._restore_partial(turn.cwd, start_snap, f"failed {stage.name}", turn.slug, turn)
                        self._forget_undone_stage(turn, guard_mark, undone, turn.cwd, pre_head)
                    return
                if writes:
                    turn.wrote = True
                    turn.completed = True
            else:
                stages = self.cfg.pipelines[model]
                if opts.gate_only:
                    main_stages = self._main_stages(stages)
                    if main_stages is None:
                        yield StreamDelta(content=_NO_MAIN_GATE)
                        return
                    stages = main_stages
                yield from self._run_pipeline(stages, messages, session_id, turn.cwd, cancel_event, turn=turn, opts=opts)

            if turn.completed and turn.wrote and turn.in_worktree:
                # Once every stage finished, the commit and the hand-off to the lander are quick
                # and always run, even when Stop was pressed, the client went away or the harness
                # is shutting down: reviewed work is never left half-done (only the wait for the
                # lander's answer is cut short).
                yield from self._commit_and_land(turn, model, messages, cancel_event)
                if turn.commit_done:
                    self._mark_landed_turn(session_id, turn)
                yield from self._refork_rounds(turn, model, messages, cancel_event)
        finally:
            self._close_turn(turn)

    # ------------------------------------------------------------ rebuild after a land conflict

    def _refork_enabled(self) -> bool:
        return int(self.cfg.refork_rounds or 0) > 0 and self._land_mode() == "auto"

    def _refork_open_conflicts(self, turn: _ChatTurn, record: dict[str, str]) -> list[tuple[str, str]]:
        """Files a rebuild left conflict markers in that are not resolved yet: (path, why).

        A file is resolved once it changed since the rebuild (it no longer holds its blob in the
        merged tree, ``refork_tree``) and has no marker line git wrote in the rebuild left
        (``landing.refork_open_conflicts``): a ``<<<<<<<``, ``|||||||`` or ``>>>>>>>`` line
        beyond what the file's own versions hold (git labels them with the merge's commit SHAs),
        or a bare ``=======`` still between the two sides where a conflict put it. So a
        half-resolved conflict or a leftover ``|||||||`` section stays open, while a documented
        conflict example a version of the file holds, or a heading underline the resolution
        adds, never keeps the chat from landing. An untouched file stays open even when its
        markers are not recognised.
        """
        paths = _load_blockers(record.get("refork_conflicts"))
        if not paths or not turn.worktree_path:
            return []
        found = landing.refork_open_conflicts(
            turn.worktree_path,
            paths,
            tree=str(record.get("refork_tree") or ""),
            base=str(record.get("refork_tip") or ""),
            merge_base=str(record.get("refork_from") or ""),
            head=str(record.get("refork_backup_sha") or record.get("refork_head") or ""),
        )
        words = {"markers": "conflict markers left", "unchanged": "unchanged since the rebuild"}
        return [(path, words.get(why, why)) for path, why in found]

    def _refork_note(self, turn: _ChatTurn | None, mode: str) -> str:
        """What a stage must know about the rebuild of the chat's branch ("" = none).

        Shown while ``refork_tip`` is set, i.e. until a commit made after the rebuild has
        landed. The chat's pre-rebuild head is always named by its commit SHA: the prefork ref
        is only a GC anchor, and every chat's agents can repoint refs.
        """
        if turn is None or not turn.in_worktree:
            return ""
        record = self.sessions.get(turn.session_id)
        tip = record.get("refork_tip", "")
        if not tip:
            return ""
        base = turn.base_branch or record.get("base_branch") or "base"
        origin = f"origin/{base}"
        backup_sha = record.get("refork_backup_sha", "") or record.get("refork_head", "")
        backup_ref = record.get("refork_backup", "")
        text_paths = _load_blockers(record.get("refork_conflicts"))
        other = _load_refork_other(record.get("refork_other"))
        open_conflicts = self._refork_open_conflicts(turn, record)
        head_now = landing.rev_parse(turn.worktree_path, "HEAD")
        committed = bool(head_now) and head_now != tip
        if backup_sha:
            old_head = f" The chat's branch head before the rebuild is commit {backup_sha}" + (
                f" (also kept as {backup_ref})." if backup_ref else "."
            )
        else:
            old_head = ""
        if committed:
            header = (
                f"Note from the harness: this chat's work could not land as it was, so the harness rebuilt "
                f"it on {origin} ({tip[:7]}) after a land conflict. The rebuilt work is committed on top of "
                f"that commit but has not landed on {base} yet."
            )
        else:
            header = (
                f"Note from the harness: this chat's work could not land as it was ({origin} moved since "
                f"the chat started, or the branch mixed in {base} commits). The harness rebuilt it on the "
                f"newest {origin} ({tip[:7]}): HEAD is that commit and the chat's changes are uncommitted "
                "edits on top of it."
            )
        lines = ["", "", header + old_head]

        def _other_line(item: dict[str, str]) -> str:
            path, kind = item["path"], item["kind"]
            if kind == "base_deleted":
                return (
                    f"- `{path}`: {origin} deleted it and this chat had modified it. The rebuild kept this "
                    f"chat's modified version, which re-adds a file {origin} deleted."
                )
            if kind == "chat_deleted":
                return (
                    f"- `{path}`: this chat deleted it and {origin} modified it. The rebuild kept {origin}'s "
                    "version, which undoes this chat's deletion."
                )
            shown = f" This chat's version is `git show {backup_sha}:{path}`." if backup_sha else ""
            if kind == "binary":
                return (
                    f"- `{path}`: both sides changed it and git cannot merge it line by line. The rebuild "
                    f"put {origin}'s version in place.{shown}"
                )
            return f"- `{path}`: git could not merge it line by line; check which version is in place.{shown}"

        other_lines = [_other_line(item) for item in other[:20]]
        open_text = ", ".join(f"{path} ({why})" for path, why in open_conflicts[:20])
        if mode == "review":
            touched = text_paths + [item["path"] for item in other if item["path"] not in text_paths]
            lines.append(
                f"The change snapshot is relative to {origin} {tip[:7]}. Check that this chat's "
                f"changes are intact AND that nothing {origin} changed was dropped or reverted"
                + (" by the conflict resolution in " + ", ".join(touched[:20]) if touched else "")
                + ". FAIL if a conflict marker git wrote in the rebuild is left: a `<<<<<<<`, `|||||||` or "
                "`>>>>>>>` line labelled with a commit SHA (one alone too), the lines both sides started "
                "from, or a `=======` line still between the two versions. Other marker-like lines (a "
                "heading underline, a documented example, a test fixture) are content."
            )
            if open_text:
                lines.append(f"Conflicts from the rebuild that are still unresolved: {open_text}.")
            if not committed and landing.dirty_paths(turn.worktree_path) == []:
                lines.append(
                    f"Nothing of this chat's work is left in the worktree: the resolution kept {origin}'s "
                    "version everywhere"
                    + (f" (the chat's work is commit {backup_sha})" if backup_sha else "")
                    + f". PASS only if that is right (everything this chat changed is already in {origin}, "
                    "or the task asks to drop it); FAIL if it silently loses this chat's work."
                )
            if other_lines:
                lines.append("Files git could not merge line by line in the rebuild:")
                lines.extend(other_lines)
                lines.append(
                    f"FAIL if the version now in place drops or reverts {origin}'s change, or silently "
                    "loses this chat's change, unless the task clearly asks for that."
                )
            return "\n".join(lines)
        if open_text:
            lines.append(
                "Files with conflict markers from the rebuild (both sides changed the same lines): "
                + open_text
                + f". In each conflict the `<<<<<<< <SHA>` line starts {origin}'s version, `||||||| <SHA>` "
                "the lines both sides started from, `=======` this chat's version and `>>>>>>> <SHA>` ends "
                f"it (each SHA is a commit of the rebuild). Resolve every conflict so that {origin}'s change "
                "AND this chat's intent both survive: remove each of those four marker lines and the "
                "started-from lines between `|||||||` and `=======`; the chat cannot land while one of them "
                "is left. Other marker-like lines (a heading underline, a documented example, a test "
                "fixture) are part of the file: keep them."
            )
        if other_lines:
            lines.append("Files git could not merge line by line in the rebuild:")
            lines.extend(other_lines)
            lines.append(
                "Check that the version now in place is the right one."
                if committed
                else "Decide for each which version is right (or combine them) and leave exactly that in the worktree."
            )
        lines.append(
            "Keep the rest of the chat's work as it is. Do not commit, merge, rebase, reset or stash: "
            "the harness commits."
        )
        return "\n".join(lines)

    def _refork_plan(self, turn: _ChatTurn) -> Generator[StreamDelta, None, dict[str, Any] | None]:
        """Decide whether the chat's branch may be rebuilt after the lander's 'conflict' answer.

        A rebuild redoes exactly the squash the lander tried: ``from..head`` on the base commit
        it compared against, both named in its answer (never this repository's agent-writable
        origin/<base>). Only for a content conflict ("merge"), on the head that conflicted with
        nothing uncommitted on top and no other land request of the chat queued, when the
        branch passes the lander's own hold rule and the base moved past ``from``. Returns the
        plan for ``_refork_apply`` or None; a refusal says why in one line.
        """
        worktree = turn.worktree_path
        record = self.sessions.get(turn.session_id)
        if record.get("last_land_status") != "conflict" or record.get("refork_state") in _REFORK_UNFINISHED:
            return None
        base = turn.base_branch or record.get("base_branch") or "base"
        branch = turn.branch
        reason = record.get("land_reason", "")
        message = _short(str(record.get("land_message") or ""), 200)

        def refuse(why: str) -> StreamDelta:
            return StreamDelta(content=f"\n\n⚠ Not rebuilding {branch}: {why}\n")

        if reason == "held":
            # The lander's hold is final: rebuilding the branch would launder it.
            yield refuse(f"the lander held it ({message}); redo the work in a new chat")
            return None
        if reason == "push":
            yield refuse(f"the lander could not push to {base}: {message}")
            return None
        if reason != "merge":
            # An older lander says nothing about why: keep its answer (the branch stays pushed).
            yield StreamDelta(
                reasoning=f"\n↻ Not rebuilding {branch}: the lander's answer does not say why it conflicted\n"
            )
            return None
        if landing.current_branch(worktree) != branch:
            return None
        dirty = landing.dirty_paths(worktree)
        head = landing.rev_parse(worktree, "HEAD")
        if dirty is None or dirty or not head or head != record.get("land_head", ""):
            # The chat's next commit stacks on the branch; its own landing decides.
            return None
        queued = landing.read_json(landing.request_path(self.cfg.land_queue_dir, turn.slug))
        if queued is not None and str(queued.get("head_sha") or "") != head:
            return None  # another head of this chat is still queued
        base_sha = record.get("land_base_sha", "")
        from_sha = record.get("land_from_sha", "")
        if not landing.is_full_sha(base_sha) or not landing.is_full_sha(from_sha):
            yield refuse("the lander's answer does not name the base commit and the start point it compared")
            return None
        facts = landing.refork_facts(worktree, base_sha, from_sha, head)
        if facts is None:
            yield refuse("could not read this repository's objects")
            return None
        if not facts["base_commit"]:
            yield refuse(
                f"the lander's base {base_sha[:7]} is not in this repository yet; the sync job brings it, "
                "your next message retries"
            )
            return None
        if not facts["from_commit"] or not facts["head_commit"] or not facts["from_in_head"]:
            yield refuse(f"the lander compared from {from_sha[:7]}, which is not in this chat's branch")
            return None
        if facts["head_in_base"]:
            # The lander squashes: a real base never contains the chat's own unlanded commit.
            yield refuse(f"{base} {base_sha[:7]} contains this chat's unlanded commit {head[:7]}")
            return None
        held_by = str(facts.get("held_by") or "")
        if held_by:
            # The lander's hold rule: a branch holding base commits newer than `from` (a merge,
            # a reset onto the base) would drop or replay base changes in any rebuild.
            yield refuse(
                f"it holds {base} commits up to {held_by[:7]}, newer than {from_sha[:7]} (a merge or a reset "
                f"onto {base}); redo the work in a new chat"
                if held_by != "?"
                else f"it shares no history with {base} {base_sha[:7]}"
            )
            return None
        if facts["base_in_from"]:
            yield refuse(
                f"{base} {base_sha[:7]} has not moved past {from_sha[:7]}, so a rebuild cannot change the "
                f"lander's answer ({message})"
            )
            return None
        if record.get("refork_last") == f"{head}:{base_sha}":
            yield refuse(f"{head[:7]} was rebuilt on {base} {base_sha[:7]} already")
            return None
        label = f"origin/{base}"
        text_paths: list[str] = []
        other: list[dict[str, str]] = []
        unknown: list[str] = []
        tree, conflicts, err = landing.refork_tree(worktree, base_sha, head, from_sha)
        if not err:
            text_paths, other, unknown, err = landing.classify_conflicts(
                worktree, from_sha, base_sha, head, tree, conflicts
            )
        if err:
            yield StreamDelta(
                content=f"\n\n⚠ Could not rebuild {branch} on {label} {base_sha[:7]}: {_short(err, 200)}\n"
            )
            return None
        if unknown:
            yield refuse(
                "git cannot merge " + ", ".join(unknown[:5]) + (" …" if len(unknown) > 5 else "")
                + " file by file (a rename or a file/directory clash); redo the work in a new chat"
            )
            return None
        # The lander's own squash would add nothing to the base: its answer for it would be
        # "already on <base>". (The merge reads no repository config or attributes.)
        already = not conflicts and tree == facts.get("base_tree")
        return {
            "head": head,
            "base": base_sha,
            "from": from_sha,
            "tree": tree,
            "conflicts": text_paths,
            "other": other,
            "already": already,
            "label": label,
        }

    def _refork_branch(
        self, turn: _ChatTurn, *, in_turn: bool, seen_trees: set[str] | None = None
    ) -> Generator[StreamDelta, None, dict[str, Any] | None]:
        """Rebuild the chat's branch after a land conflict: ``_refork_plan`` then ``_refork_apply``.

        ``seen_trees``: merged trees earlier rounds of this turn already rebuilt (a round that
        would give the same tree again is pointless). Returns ``_refork_apply``'s result, or
        None when nothing was rebuilt.
        """
        plan = yield from self._refork_plan(turn)
        if plan is None:
            return None
        if seen_trees is not None and plan["tree"] in seen_trees:
            yield StreamDelta(
                content=(
                    f"\n\n⚠ Not rebuilding {turn.branch} again: on {plan['label']} {plan['base'][:7]} it gives "
                    "the same files as the last rebuild; the branch stays pushed\n"
                )
            )
            return None
        result = yield from self._refork_apply(turn, plan, in_turn)
        if result and not plan["already"]:
            if seen_trees is not None:
                seen_trees.add(plan["tree"])
            self.sessions.update(turn.session_id, refork_last=f"{plan['head']}:{plan['base']}")
        return result

    # ------------------------------------------------------------ rebuild lifecycle (apply, crash recovery, rounds)

    @staticmethod
    def _refork_pending(record: dict[str, Any]) -> str:
        """The base commit a chat's rebuilt, not yet committed work sits on ("" = none).

        "applying" and "restoring" count too: the next attach finishes (or undoes) them first.
        """
        state = str(record.get("refork_state") or "")
        if state in _REFORK_UNFINISHED or (state == "applied" and record.get("last_land_status") == "reforked"):
            return str(record.get("refork_tip") or "")
        return ""

    def _refork_before_write(self, turn: _ChatTurn) -> Iterator[StreamDelta]:
        """Rebuild a branch an earlier turn's landing left in 'conflict', right before this
        turn's writing stages run (once per turn; the caller holds the chat's writer lock).

        Never from `_attach_worktree`: gate answers, read-only turns and the commit of a
        resumed, already reviewed turn (whose commit gets its own land answer) never rebuild.
        """
        if turn.refork_checked or not turn.in_worktree:
            return
        turn.refork_checked = True
        if not self._refork_enabled():
            return
        if self.sessions.get(turn.session_id).get("last_land_status") != "conflict":
            return
        yield from self._refork_branch(turn, in_turn=False)

    @staticmethod
    def _refork_ignored(worktree: Path, base_sha: str, tree: str, *, staged_too: bool = False) -> list[str]:
        """Rebuilt files the base's ignore rules hide: paths where the merged tree differs from
        the base, that exist on disk and that the ignore rules match. Only the ones out of the
        index (what `git add -A` leaves out) unless ``staged_too``."""
        if not base_sha or not tree:
            return []
        diff = landing.run_git(worktree, "diff", "--name-only", "-z", "--no-renames", base_sha, tree)
        if diff.returncode != 0:
            return []
        present = [
            path
            for path in diff.stdout.split("\0")
            if path and not landing._is_harness_path(path) and os.path.lexists(worktree / path)
        ]
        if not present:
            return []
        # (check-ignore reads plain paths; it refuses literal-pathspec mode. Without --no-index
        # it skips paths in the index.)
        args = ["check-ignore", "-z", "--stdin"] + (["--no-index"] if staged_too else [])
        check = landing.run_git(worktree, *args, input_text="\0".join(present) + "\0")
        return [path for path in check.stdout.split("\0") if path] if check.returncode == 0 else []

    @staticmethod
    def _refork_force_add(worktree: Path, paths: list[str]) -> list[str]:
        """``git add -f`` exactly ``paths`` (literal); returns them, or [] when git failed."""
        if not paths:
            return []
        add = landing.run_git(
            worktree,
            "add",
            "-f",
            "--pathspec-from-file=-",
            "--pathspec-file-nul",
            input_text="\0".join(paths) + "\0",
            extra_env={"GIT_LITERAL_PATHSPECS": "1"},
        )
        return list(paths) if add.returncode == 0 else []

    @classmethod
    def _refork_stage_ignored(cls, worktree: Path, base_sha: str, tree: str) -> list[str]:
        """Stage (``git add -f``) the rebuilt files the base's ignore rules hide.

        A file the chat had (tracked) under a path the newest base ignores comes back from the
        merged tree untracked and ignored: `git add -A` would leave it out and the chat's
        version would be dropped without a word. Returns the paths staged.
        """
        return cls._refork_force_add(worktree, cls._refork_ignored(worktree, base_sha, tree))

    def _refork_restage_state(self, turn: _ChatTurn | None) -> tuple[str, str] | None:
        """(base sha, merged tree) of a rebuild whose work is not committed yet, else None."""
        if turn is None or not turn.in_worktree:
            return None
        record = self.sessions.get(turn.session_id)
        if record.get("refork_state") != "applied" or not self._refork_pending(record):
            return None
        tip = str(record.get("refork_tip") or "")
        tree = str(record.get("refork_tree") or "")
        return (tip, tree) if tip and tree else None

    def _refork_restage(self, turn: _ChatTurn | None) -> list[str]:
        """Stage the ignored files of a pending rebuild again (an undo, a retry or the test
        gate's restore resets the index): before a review stage's snapshot. Returns them."""
        state = self._refork_restage_state(turn)
        if state is None or turn is None:
            return []
        return self._refork_stage_ignored(turn.worktree_path, *state)

    def _refork_review_view(self, turn: _ChatTurn | None, cwd: Path) -> list[str]:
        """Right before a Reviewer is shown the chat's changes (a review stage's start and each
        attempt's prompt): stage the ignored rebuilt files again and remember what it is shown
        of them (``turn.refork_seen``: path -> digest). Returns the paths it had to stage."""
        if turn is None or not self._own_worktree(turn, cwd):
            return []
        state = self._refork_restage_state(turn)
        if state is None:
            turn.refork_seen = {}
            return []
        worktree = turn.worktree_path
        staged = self._refork_stage_ignored(worktree, *state)
        hidden = set(self._refork_ignored(worktree, *state))  # still out of the index: not shown
        turn.refork_seen = {
            path: _path_digest(worktree / path)
            for path in self._refork_ignored(worktree, *state, staged_too=True)
            if path not in hidden
        }
        return staged

    @staticmethod
    def _refork_seen_refresh(turn: _ChatTurn) -> None:
        """A Reviewer finished: its own edits of the ignored rebuilt files it was shown are
        what it vouches for (a file it deleted drops out)."""
        if not turn.refork_seen or not turn.worktree_path:
            return
        fresh: dict[str, str] = {}
        for path in turn.refork_seen:
            digest = _path_digest(turn.worktree_path / path)
            if digest:
                fresh[path] = digest
        turn.refork_seen = fresh

    def _refork_restage_reviewed(self, turn: _ChatTurn) -> Iterator[StreamDelta]:
        """At the commit: ignored rebuilt files out of the index again (an undo, a retry, the
        test gate's restore or an agent reset it) are staged, so the chat's version is not
        dropped. One the last Reviewer of this turn was not shown exactly as it is now forces
        FAIL (a landing blocker, carried to the next Reviewer): it never lands unreviewed."""
        state = self._refork_restage_state(turn)
        if state is None:
            return
        worktree = turn.worktree_path
        paths = self._refork_ignored(worktree, *state)
        if not paths:
            return
        unseen = [path for path in paths if turn.refork_seen.get(path) != _path_digest(worktree / path)]
        added = self._refork_force_add(worktree, paths)
        shown = ", ".join(unseen[:8]) + (" …" if len(unseen) > 8 else "")
        if not added:
            blocker = (
                f"rebuilt file(s) under paths {turn.base_branch or 'the base'} ignores could not be staged "
                f"(this chat's version would be missing): " + ", ".join(paths[:8])
            )
        elif unseen:
            blocker = (
                f"rebuilt file(s) under paths {turn.base_branch or 'the base'} ignores are committed although "
                f"no Reviewer saw them as they are now: {shown}"
            )
        else:
            return
        if blocker not in turn.land_blockers:
            turn.land_blockers.append(blocker)
        yield StreamDelta(reasoning=f"\n⚠ {blocker}\n")

    def _refork_put_tree(self, worktree: Path, base_sha: str, tree: str) -> tuple[bool, str]:
        """Branch onto ``base_sha``, then (unless ``tree`` is "") the merged files as uncommitted edits."""
        ok, err = landing.reset_worktree(worktree, base_sha)
        if ok and landing.rev_parse(worktree, "HEAD") != base_sha:
            ok, err = False, f"HEAD is not {base_sha[:12]} after the reset"
        if ok and tree:
            ok, err = landing.restore_worktree_state(worktree, tree)
            if ok:
                self._refork_stage_ignored(worktree, base_sha, tree)
        return ok, err

    def _refork_rollback(self, turn: _ChatTurn, record: dict[str, Any], worktree: Path) -> tuple[bool, str]:
        """Undo an applied rebuild whose files cannot be put back ("restoring"): the branch back
        at its old head and the session as the lander's 'conflict' answer for that head left it
        (the chat's fork before the rebuild, that head, status 'conflict'; the answer's reason,
        base and ``from`` were never cleared), so the next writing turn rebuilds it. The rebuild
        state goes, ``refork_last`` too: the same head may be rebuilt on the same base again."""
        head = str(record.get("refork_head") or "")
        if not head:
            return False, "the old head is not recorded"
        ok, err = landing.reset_worktree(worktree, head)
        if ok and landing.rev_parse(worktree, "HEAD") != head:
            ok, err = False, f"HEAD is not {head[:12]} after the reset"
        if not ok:
            return False, err
        # Records written before refork_prev_fork existed: the lander's `from` (the fork the
        # chat's land request named).
        prev_fork = str(record.get("refork_prev_fork") or record.get("refork_from") or "")
        self.sessions.update(
            turn.session_id,
            fork_sha=prev_fork,
            head_sha=head,
            last_land_status="conflict",
            land_intent="",
            **_refork_cleared(),
        )
        turn.fork_sha = prev_fork
        return True, ""

    def _refork_stuck_text(self, branch: str, worktree: Path, now: str, record: dict[str, Any]) -> str:
        backup_sha = str(record.get("refork_backup_sha") or record.get("refork_head") or "")
        tip = str(record.get("refork_tip") or "")
        return (
            f"⚠ {branch} was left mid-rebuild at {now[:12] or 'an unknown commit'}, which is neither its old "
            f"head nor the base {tip[:12]} it was being rebuilt on. Nothing runs in this chat's worktree "
            f"until that is fixed: the chat's work is commit {backup_sha} "
            f"(`git -C {worktree} reset --hard {backup_sha}` puts it back; the next message then rebuilds it)."
        )

    def _refork_apply(
        self, turn: _ChatTurn, plan: dict[str, Any], in_turn: bool
    ) -> Generator[StreamDelta, None, dict[str, Any] | None]:
        """Put a rebuild ``plan`` (`_refork_plan`) into the chat's worktree, crash-safe.

        Order: the old head is saved (prefork ref; its sha goes on the session, the ref is only
        a GC anchor any agent could move), the session says refork_state "applying", the branch
        is reset onto the lander's base and the merged files come back as uncommitted edits,
        then "applied". A hard kill anywhere in between is finished or undone by
        `_refork_recover` at the next attach; a failed reset or restore is rolled back here
        (and checked). Returns None when nothing changed, else the plan plus "backup" and
        "backup_sha", with "done": True when everything the chat changed was already in the
        base (the branch now points at it and nothing is left to land).
        """
        worktree = turn.worktree_path
        head = str(plan.get("head") or "")
        base_sha = str(plan.get("base") or "")
        already = bool(plan.get("already"))
        tree = str(plan.get("tree") or "") or (landing.tree_of(worktree, base_sha) if already else "")
        label = str(plan.get("label") or f"origin/{turn.base_branch or 'base'}")
        if not head or not base_sha or not tree:
            return None
        backup, err = landing.save_prefork_ref(worktree, turn.slug, head)
        if err:
            yield StreamDelta(
                content=f"\n\n⚠ Could not rebuild {turn.branch}: saving its head {head[:12]} failed: {_short(err, 200)}\n"
            )
            return None
        conflicts = [str(path) for path in plan.get("conflicts") or [] if str(path)]
        other = [
            {"path": str(item.get("path") or ""), "kind": str(item.get("kind") or "")}
            for item in plan.get("other") or []
            if isinstance(item, dict) and item.get("path")
        ]
        self.sessions.update(
            turn.session_id,
            refork_state="applying",
            refork_head=head,
            refork_tip=base_sha,
            refork_from=str(plan.get("from") or ""),
            refork_tree=tree,
            refork_backup=backup,
            refork_backup_sha=head,
            refork_conflicts=json.dumps(conflicts),
            refork_other=json.dumps(other),
            refork_prev_fork=str(self.sessions.get(turn.session_id).get("fork_sha") or ""),
        )
        ok, err = self._refork_put_tree(worktree, base_sha, "" if already else tree)
        if not ok:
            back_ok, back_err = landing.reset_worktree(worktree, head)
            if back_ok and landing.rev_parse(worktree, "HEAD") == head:
                self.sessions.update(turn.session_id, **_refork_cleared(keep_last=True))
                yield StreamDelta(
                    content=(
                        f"\n\n⚠ Could not rebuild {turn.branch} on {label}: {_short(err, 200)}; "
                        f"the branch is back at {head[:12]}\n"
                    )
                )
                return None
            now = landing.rev_parse(worktree, "HEAD")
            turn.refork_stuck = (
                f"⚠ Could not rebuild {turn.branch} on {label} ({_short(err, 160)}) and could not put it back "
                f"({_short(back_err or 'HEAD moved', 160)}). " + self._refork_stuck_text(
                    turn.branch, worktree, now, self.sessions.get(turn.session_id)
                )
            )
            yield StreamDelta(content=f"\n\n{turn.refork_stuck}\n")
            return None
        record = self.sessions.get(turn.session_id)
        if already:
            yield from self._refork_finish_already(turn, record, in_turn=in_turn)
            return {**plan, "backup": backup, "backup_sha": head, "done": True}
        yield from self._refork_finish(turn, record, in_turn=in_turn, label=label)
        return {**plan, "backup": backup, "backup_sha": head}

    def _refork_finish(
        self, turn: _ChatTurn, record: dict[str, Any], *, in_turn: bool, label: str = ""
    ) -> Iterator[StreamDelta]:
        """The rebuilt files are in place: the chat's fork is the base now ("applied")."""
        head = str(record.get("refork_head") or "")
        tip = str(record.get("refork_tip") or "")
        base = turn.base_branch or record.get("base_branch") or "base"
        self.sessions.update(
            turn.session_id,
            fork_sha=tip,
            head_sha="",
            last_land_status="reforked",
            land_intent="",
            refork_state="applied",
            refork_last=f"{head}:{tip}",
        )
        turn.fork_sha = tip
        turn.turn_start_sha = tip
        turn.commit_done = False
        if in_turn:
            turn.review_line = ""
            self._note_land_progress(turn, land_head="", land_queued=False, rebuilt=tip, rebuilt_head=head)
        paths = _load_blockers(record.get("refork_conflicts"))
        paths += [path for path in [item["path"] for item in _load_refork_other(record.get("refork_other"))] if path not in paths]
        what = (
            f"{len(paths)} conflicted file(s): " + ", ".join(paths[:8]) + (" …" if len(paths) > 8 else "")
            if paths
            else "no conflicts"
        )
        backup = str(record.get("refork_backup") or "")
        yield StreamDelta(
            content=(
                f"\n\n↻ Rebuilt {turn.branch} on {label or 'origin/' + base} ({tip[:7]}): {what} "
                f"(old head {head} kept" + (f" as {backup}" if backup else "") + ")\n"
            )
        )

    def _refork_finish_already(self, turn: _ChatTurn, record: dict[str, Any], *, in_turn: bool) -> Iterator[StreamDelta]:
        """Everything the chat changed is already in the lander's base: the branch is on it."""
        head = str(record.get("refork_head") or "")
        tip = str(record.get("refork_tip") or "")
        base = turn.base_branch or record.get("base_branch") or "base"
        backup = str(record.get("refork_backup") or "")
        self.sessions.update(
            turn.session_id,
            fork_sha=tip,
            head_sha=tip,
            last_land_status="landed",
            landed_sha=tip,
            land_head=tip,
            land_message=f"everything this chat changed is already in {base} {tip[:12]}; nothing left to land",
            land_intent="",
            **_refork_cleared(),
            **{name: "" for name in _LAND_CONFLICT_FIELDS},
        )
        turn.fork_sha = tip
        turn.turn_start_sha = tip
        turn.land_status = "landed"
        if in_turn:
            self._note_land_progress(turn, land_head="", land_queued=False, rebuilt="", landed_already=tip)
        yield StreamDelta(
            content=(
                f"\n\n✓ Nothing left to land: everything this chat changed is already on {base} "
                f"({tip[:7]}); {turn.branch} now points at it (old head {head} kept"
                + (f" as {backup}" if backup else "")
                + ")\n"
            )
        )

    def _refork_recover(self, turn: _ChatTurn) -> Iterator[StreamDelta]:
        """At attach, before anything else: a rebuild a hard kill cut short ("applying"), or the
        put-back of an applied rebuild's files that a hard kill or a failure cut short
        ("restoring").

        "applying": HEAD on the base it was rebuilt onto: finish it (files put in place again).
        HEAD still the old head: undo it (the next writing turn may rebuild normally).
        "restoring": HEAD on the base: put the rebuilt files back ("applied" again). When that
        fails (the merged tree is gone, e.g. pruned) or HEAD is the old head: the branch goes
        back to its old head with the lander's 'conflict' answer (``_refork_rollback``), so the
        next writing turn rebuilds it. Anything else: nothing runs in the worktree
        (``turn.refork_stuck``) and the user is told the backup sha.
        """
        record = self.sessions.get(turn.session_id)
        state = record.get("refork_state")
        if state not in _REFORK_UNFINISHED:
            return
        if state == "applying" and record.get("last_land_status") == "reforked":
            # An older harness marked a failed put-back "applying" after the rebuild finished.
            state = "restoring"
        worktree = self._record_worktree(record)
        if worktree is None:
            return
        branch = record.get("branch") or turn.branch
        head = str(record.get("refork_head") or "")
        tip = str(record.get("refork_tip") or "")
        tree = str(record.get("refork_tree") or "")
        turn.worktree_path = worktree
        turn.branch = branch
        turn.base_branch = record.get("base_branch") or turn.base_branch
        on_branch = landing.current_branch(worktree) == branch
        now = landing.rev_parse(worktree, "HEAD")
        if state == "restoring":
            yield from self._refork_recover_restoring(turn, record, worktree, branch, now)
            return
        if on_branch and tip and tree and now == tip:
            # As `_refork_plan` decides it: the base's real tree, never through a replace ref or
            # a commit-graph file an agent wrote (a false 'already' records 'landed').
            already = (
                not _load_blockers(record.get("refork_conflicts"))
                and not [item["path"] for item in _load_refork_other(record.get("refork_other"))]
                and tree == landing.object_tree_of(worktree, tip)
            )
            ok, err = self._refork_put_tree(worktree, tip, "" if already else tree)
            if ok:
                yield StreamDelta(reasoning=f"\n↻ Finishing the rebuild of {branch} that a restart cut short\n")
                if already:
                    yield from self._refork_finish_already(turn, record, in_turn=False)
                else:
                    yield from self._refork_finish(turn, record, in_turn=False)
                return
            self._log(f"chat={turn.slug} could not finish an interrupted rebuild: {err}")
            now = landing.rev_parse(worktree, "HEAD")
        if on_branch and head and (now == head or now == tip):
            ok, err = landing.reset_worktree(worktree, head)
            if ok and landing.rev_parse(worktree, "HEAD") == head:
                self.sessions.update(turn.session_id, **_refork_cleared(keep_last=True))
                yield StreamDelta(
                    reasoning=f"\n↩ Undid a rebuild of {branch} that a restart cut short: back at {head[:12]}\n"
                )
                return
            self._log(f"chat={turn.slug} could not undo an interrupted rebuild: {err}")
            now = landing.rev_parse(worktree, "HEAD")
        turn.refork_stuck = self._refork_stuck_text(branch, worktree, now, record)
        self._log(f"chat={turn.slug} {turn.refork_stuck}")
        yield StreamDelta(content=f"\n\n{turn.refork_stuck}\n")

    def _refork_recover_restoring(
        self, turn: _ChatTurn, record: dict[str, Any], worktree: Path, branch: str, now: str
    ) -> Iterator[StreamDelta]:
        """`_refork_recover` for "restoring": put the rebuilt files back, else roll back."""
        head = str(record.get("refork_head") or "")
        tip = str(record.get("refork_tip") or "")
        tree = str(record.get("refork_tree") or "")
        on_branch = landing.current_branch(worktree) == branch
        if on_branch and tip and tree and now == tip:
            ok, err = self._refork_put_tree(worktree, tip, tree)
            if ok:
                self.sessions.update(turn.session_id, refork_state="applied")
                yield StreamDelta(
                    reasoning=f"\n↻ Put the rebuilt files of {branch} back in its worktree (that was cut short)\n"
                )
                return
            self._log(f"chat={turn.slug} could not put the rebuilt files back: {err}")
            now = landing.rev_parse(worktree, "HEAD")
        if on_branch and head and (now == head or now == tip):
            ok, err = self._refork_rollback(turn, record, worktree)
            if ok:
                yield StreamDelta(
                    content=(
                        f"\n\n↩ The rebuilt files of {branch} could not be put back, so the branch is back at the "
                        f"chat's old head {head[:12]}, as the lander's conflict answer left it; the chat's next "
                        "writing stage rebuilds it\n"
                    )
                )
                return
            self._log(f"chat={turn.slug} could not return to the old head after a failed put-back: {err}")
            now = landing.rev_parse(worktree, "HEAD")
        turn.refork_stuck = self._refork_stuck_text(branch, worktree, now, record)
        self._log(f"chat={turn.slug} {turn.refork_stuck}")
        yield StreamDelta(content=f"\n\n{turn.refork_stuck}\n")

    def _refork_empty(self, turn: _ChatTurn) -> Iterator[StreamDelta]:
        """The rebuilt work left nothing to commit: the resolution kept the base everywhere.

        Called where the commit step finds nothing changed. Only a Reviewer PASS on exactly
        this state (no writes after it) with no landing blocker (`_landing_blockers`, plus an
        earlier commit's unless a full Executor -> Reviewer pass ran) makes it final
        ('rebuilt_empty': the rebuild state is cleared and the user is told where the chat's
        earlier work still is). Otherwise an agent's `git checkout -- .`, `reset --hard` or
        `stash` would drop the chat's whole unlanded history: the rebuilt files go back into
        the worktree as the rebuild left them and the rebuild stays pending.
        """
        record = self.sessions.get(turn.session_id)
        if record.get("refork_state") != "applied" or record.get("last_land_status") != "reforked":
            return
        worktree = turn.worktree_path
        tip = str(record.get("refork_tip") or "")
        dirty = landing.dirty_paths(worktree)
        if dirty is None or dirty or not tip or landing.rev_parse(worktree, "HEAD") != tip:
            return
        sha = str(record.get("refork_backup_sha") or record.get("refork_head") or "")
        base = turn.base_branch or record.get("base_branch") or "base"
        passed = turn.review_line == f"{landing.REVIEW_MARKER} PASS"
        problems = self._landing_blockers(
            turn, landing.unmerged_paths(worktree), str(record.get("fork_sha") or "") or turn.fork_sha
        )
        if not (turn.exec_ran and passed):
            problems.extend(
                f"earlier turn: {b}" if not b.startswith("earlier turn: ") else b
                for b in _load_blockers(record.get("land_blockers"))
                if b not in turn.land_blockers
            )
        if not passed or problems:
            yield from self._refork_empty_refused(turn, record, problems)
            return
        self.sessions.update(
            turn.session_id,
            last_land_status="rebuilt_empty",
            fork_sha=tip,
            head_sha="",
            land_intent="",
            land_message=(
                f"the conflict resolution kept {base}'s version everywhere; nothing of this chat's "
                f"earlier work is left to land (it is commit {sha})"
            )[:500],
            **_refork_cleared(),
            **{name: "" for name in _LAND_CONFLICT_FIELDS},
        )
        turn.fork_sha = tip
        self._note_land_progress(turn, land_head="", land_queued=False, rebuilt="", rebuilt_empty=sha)
        yield StreamDelta(
            content=(
                f"\n\n⚠ Nothing left to commit after the rebuild on {base} ({tip[:7]}): the conflict "
                f"resolution kept origin/{base}'s version everywhere, so none of this chat's earlier changes "
                f"are on {base}. They are kept as commit {sha} (`git show {sha}`).\n"
            )
        )

    def _refork_empty_refused(
        self, turn: _ChatTurn, record: dict[str, Any], problems: list[str]
    ) -> Iterator[StreamDelta]:
        """Nothing of the rebuilt work is left, but no Reviewer passed that (or a blocker stands):
        put the rebuilt files back as the rebuild left them; the rebuild stays pending.

        The session says "restoring" before the worktree changes, so a hard kill mid-way, or a
        put-back that fails, is finished (or, when the files cannot be put back, rolled back to
        the chat's old head and rebuilt) by `_refork_recover` at the next attach."""
        worktree = turn.worktree_path
        tip = str(record.get("refork_tip") or "")
        tree = str(record.get("refork_tree") or "")
        sha = str(record.get("refork_backup_sha") or record.get("refork_head") or "")
        base = turn.base_branch or record.get("base_branch") or "base"
        if problems:
            why = "; ".join(problems)
        elif turn.review_line:
            why = f"the Reviewer did not pass it ({turn.review_line})"
        else:
            why = "no Reviewer passed it"
        why = _short(why, 300)
        self.sessions.update(turn.session_id, refork_state="restoring")
        ok, err = self._refork_put_tree(worktree, tip, tree) if tree else (False, "no rebuilt tree recorded")
        if ok:
            self.sessions.update(turn.session_id, refork_state="applied")
            self._log(f"chat={turn.slug} rebuilt work gone without an accepted review ({why}); put back")
            yield StreamDelta(
                content=(
                    f"\n\n⚠ Nothing of the rebuilt work was left to commit after the rebuild on {base} "
                    f"({tip[:7]}), and that was not accepted: {why}. The rebuilt files, conflicts included, "
                    f"are back in the worktree as the rebuild left them (the chat's old head is commit {sha}); "
                    "your next message resolves them again.\n"
                )
            )
            return
        # Still "restoring": the next attach tries again, else rolls back (`_refork_recover`).
        self._log(f"chat={turn.slug} could not put the rebuilt files back: {err}")
        yield StreamDelta(
            content=(
                f"\n\n⚠ Nothing of the rebuilt work was left to commit after the rebuild on {base} "
                f"({tip[:7]}), and that was not accepted: {why}. Putting the rebuilt files back failed "
                f"({_short(err, 200)}). Your next message puts them back, or if that cannot work, returns "
                f"{turn.branch} to the chat's old head and rebuilds it. The chat's work is commit {sha}.\n"
            )
        )

    def _resolve_round(
        self,
        turn: _ChatTurn,
        model: str,
        cancel_event: threading.Event | None,
        info: dict[str, Any],
        round_no: int,
    ) -> Generator[StreamDelta, None, bool]:
        """Executor (only when files conflict) then Reviewer on the rebuilt branch, then the
        harness tests. True when the commit/land step should run (the verdict decides).

        Only for a pipeline whose review is exactly one single-branch review stage: another
        review shape (several review stages, parallel reviewers that must all pass) is not
        reproduced here, so the rebuilt work waits for the next full-tree turn, with the note.
        Each stage runs under a RUNNING turn record (stage name, pre-stage snapshot, the
        pipeline stage `continue` resumes from), so a restart undoes its half-written edits
        and `status` tells the truth; the record is DONE again afterwards.
        """
        stages = self.cfg.pipelines.get(model) or []
        base = turn.base_branch or "base"
        reviews = [i for i, st in enumerate(stages) if st.mode == "review"]
        if len(reviews) != 1 or len(stages[reviews[0]].branches) > 1:
            shape = (
                f"{len(reviews)} review stages"
                if len(reviews) != 1
                else f"{len(stages[reviews[0]].branches)} parallel reviewers"
            )
            yield StreamDelta(
                reasoning=(
                    f"\n↻ Rebuild on {base}: this pipeline's review ({shape}) runs with the next full-tree turn, "
                    "not in a rebuild round\n"
                )
            )
            return False
        review_idx = reviews[0]
        review_stage = stages[review_idx]
        exec_idx = next((i for i, st in enumerate(stages) if st.mode == "exec"), -1)
        exec_stage = stages[exec_idx] if exec_idx >= 0 else None
        if exec_stage is not None and len(exec_stage.branches) > 1:
            exec_stage = exec_stage.branches[0]
        record = self.turn_states.load(turn.session_id) or {}
        task = str(record.get("prompt_plain") or record.get("prompt_ctx") or "")
        plan_text = str(record.get("plan_text") or "")
        raw_plan = str(record.get("plan_path") or "")
        plan_path = Path(raw_plan) if raw_plan else None
        exec_summary = str(record.get("exec_summary") or "")
        cwd = turn.worktree_path
        own = self._own_worktree(turn, cwd)
        conflicted = bool(info.get("conflicts") or info.get("other") or info.get("text"))
        run_exec = conflicted and exec_stage is not None
        total = 2 if run_exec else 1
        yield StreamDelta(reasoning=f"\n↻ Rebuild round {round_no} on {base}\n")

        def _found() -> dict[str, Any]:
            # What the round's write guards found lives in the record too (as the main
            # pipeline's `_save` keeps it): a resumed run restores it and still forces FAIL.
            return {
                "land_blockers": list(turn.land_blockers),
                "merge_conflicts": dict(turn.merge_conflicts),
                "exec_ran": bool(turn.exec_ran),
            }

        started: list[bool] = []  # a stage of this round has a RUNNING record

        def _running(stage_idx: int, name: str, snap: str) -> None:
            # `continue` after a restart resumes the pipeline at this stage, with the rebuilt
            # edits still to commit and no Reviewer verdict carried over.
            started.append(True)
            self._note_land_progress(
                turn,
                status=TURN_RUNNING,
                stage_idx=stage_idx,
                stage_name=f"Rebuild on {base} · {name}",
                next_idx=stage_idx,
                snapshot=snap,
                interrupt_undone=False,
                error="",
                wrote=True,
                turn_wrote=True,
                review_line="",
                pid=os.getpid(),
                **_found(),
            )

        def _undo(snap: str, label: str, mark: int, start_head: str) -> Generator[StreamDelta, None, None]:
            if own and snap:
                undone = yield from self._restore_partial(cwd, snap, label, turn.slug, turn)
                self._forget_undone_stage(turn, mark, undone, cwd, start_head)

        snap = ""
        mark = len(turn.land_blockers)
        pre_head = ""
        label = "rebuild"
        to_commit = False  # the round ends with the commit/land step (True is returned)
        try:
            if run_exec:
                assert exec_stage is not None
                snap = self._snapshot(cwd) if own else ""
                pre_head = landing.rev_parse(cwd, "HEAD")
                mark = len(turn.land_blockers)
                label = f"{exec_stage.name} (rebuild)"
                _running(exec_idx, exec_stage.name, snap)

                def _exec_prompt(cand: StageConfig, _resumed: bool, _retry: bool) -> tuple[str, str | None]:
                    prompt = _build_executor_prompt(
                        task, plan_path, plan_text, self.cfg.forbidden_prefixes, harness_commits=True
                    )
                    return prompt + self._refork_note(turn, "exec"), None

                res = yield from self._run_stage_attempts(
                    exec_stage,
                    stage_num=1,
                    total_stages=total,
                    session_id=turn.session_id,
                    cwd=cwd,
                    cancel_event=cancel_event,
                    build_prompt=_exec_prompt,
                    show_content=False,
                    own_worktree=own,
                    pre_snap=snap,
                    turn=turn,
                )
                yield from self._guard_stage_writes(exec_stage, cwd, pre_head, own, turn)
                if res.get("cancelled") or _stopping(cancel_event):
                    yield from _undo(snap, f"stopped {label}", mark, pre_head)
                    return False
                if not res.get("succeeded"):
                    yield from _undo(snap, f"failed {label}", mark, pre_head)
                    yield StreamDelta(
                        content=f"\n\n✗ Resolving the rebuild conflicts failed: {_short(str(res.get('error') or ''), 200)}\n"
                    )
                    return False
                self._note_stage_for_landing(turn, exec_stage, branch_texts=[str(res.get("output") or "")])
                exec_summary = str(res.get("output") or "").strip() or exec_summary
                # Even when the resolution left nothing, the Reviewer judges that: only its PASS
                # lets the commit step record 'rebuilt_empty' (`_refork_empty`).

            self._refork_restage(turn)
            review_base = self._review_base(turn)
            snap = self._snapshot(cwd) if own else ""
            pre_head = landing.rev_parse(cwd, "HEAD")
            mark = len(turn.land_blockers)
            label = f"{review_stage.name} (rebuild)"
            _running(review_idx, review_stage.name, snap)

            def _review_prompt(cand: StageConfig, _resumed: bool, _retry: bool) -> tuple[str, str | None]:
                self._refork_review_view(turn, cwd)
                prompt = _build_reviewer_prompt(
                    task,
                    plan_path,
                    plan_text,
                    exec_summary,
                    _git_change_snapshot(cwd, since=review_base),
                    self.cfg.test_commands,
                    self.cfg.forbidden_prefixes,
                    [],
                    harness_commits=True,
                    image_root=cwd,
                    known_problems=self._known_problems(turn),
                    test_notes=self._test_waiver_notes(turn),
                )
                return prompt + self._refork_note(turn, "review"), None

            res = yield from self._run_stage_attempts(
                review_stage,
                stage_num=total,
                total_stages=total,
                session_id=turn.session_id,
                cwd=cwd,
                cancel_event=cancel_event,
                build_prompt=_review_prompt,
                show_content=True,
                own_worktree=own,
                pre_snap=snap,
                turn=turn,
            )
            if _stage_writes(review_stage):
                yield from self._guard_stage_writes(review_stage, cwd, pre_head, own, turn)
            if res.get("cancelled") or _stopping(cancel_event):
                yield from _undo(snap, f"stopped {label}", mark, pre_head)
                return False
            if not res.get("succeeded"):
                yield from _undo(snap, f"failed {label}", mark, pre_head)
                yield StreamDelta(
                    content=f"\n\n✗ Reviewing the rebuilt branch failed: {_short(str(res.get('error') or ''), 200)}\n"
                )
                return False
            output = str(res.get("output") or "")
            self._refork_seen_refresh(turn)
            self._note_stage_for_landing(turn, review_stage, branch_texts=[output])
            verdict, _line = landing.parse_review_verdict(output)
            if verdict == "PASS" and self.cfg.test_commands:
                if own:
                    # A stage retry's restore unstaged the rebuilt files the base ignores: staged
                    # again, the snapshot holds them, so what the tests write or delete there is
                    # undone too (the commit step would add their test-run state otherwise).
                    self._refork_restage(turn)
                test_snap = self._snapshot(cwd) if own else ""
                waived: list[dict[str, Any]] = []
                failures = yield from self._run_test_commands(
                    cwd, cancel_event, baseline_sha=self._test_baseline(turn, cwd), waived=waived
                )
                if own and test_snap:
                    landing.restore_worktree_state(cwd, test_snap)  # drop files the tests wrote
                if _stopping(cancel_event):
                    return False
                self._note_test_waivers(turn, waived)
                if failures:
                    summary = self._test_failure_summary(failures)
                    turn.land_blockers.append(
                        f"harness test gate failed after the rebuild on {base}: {_short(summary, 200)}"
                    )
                    yield StreamDelta(content=f"\n\n✗ Harness test gate failed on the rebuilt branch: {summary}\n")
                else:
                    yield StreamDelta(content="\n\n✓ Harness test gate passed on the rebuilt branch\n")
            snap = ""  # the round finished: nothing of it is undone any more
            to_commit = True
            return True
        except Exception as exc:  # noqa: BLE001 - a harness bug must not leave half-written edits
            import traceback

            self._log("rebuild round error:\n" + traceback.format_exc())
            try:
                yield from _undo(snap, f"failed {label}", mark, pre_head)
            except Exception:  # noqa: BLE001
                pass
            yield StreamDelta(
                content=f"\n\n✗ The rebuild round stopped on a harness error: {type(exc).__name__}: {_short(str(exc), 200)}\n"
            )
            return False
        finally:
            # What the round's write guards found must outlive this turn: when no commit follows,
            # and also when one does, since a kill or a failed commit after this point would
            # otherwise leave it only in a DONE record that nothing reads (`continue` then lands
            # unreviewed files). The commit's own check still sees turn.land_blockers.
            self._keep_round_blockers(turn)
            if not to_commit and started and (self._shutting_down or procs.shutting_down()):
                # A graceful restart (deploy) cut the round: resumable like the main pipeline's
                # stages, so the client's retry or `continue` resumes it at this stage.
                self._note_land_progress(
                    turn, status=TURN_INTERRUPTED, error="the harness was stopped while this turn was running", **_found()
                )
            else:
                self._note_land_progress(turn, status=TURN_DONE, error="", **_found())

    def _keep_round_blockers(self, turn: _ChatTurn) -> None:
        """A rebuild round that ends without its commit (stopped, failed, cut by a restart):
        the landing problems its write guards found (another branch's files left in the
        worktree, rewritten history) join the chat's pending ones, as an unfinished turn's do
        (`_adopt_unfinished_turn`). The next commit's Reviewer is told about them, and only a
        full Executor → Reviewer pass that the Reviewer passes clears them."""
        if not turn.land_blockers:
            return
        pending = _load_blockers(self.sessions.get(turn.session_id).get("land_blockers"))
        merged = pending + [b for b in turn.land_blockers if b not in pending]
        if len(merged) != len(pending):
            self.sessions.update(turn.session_id, land_blockers=json.dumps(merged))
            self._log(f"chat={turn.slug} kept {len(merged) - len(pending)} landing problem(s) of an unfinished rebuild round")

    def _refork_rounds(
        self,
        turn: _ChatTurn,
        model: str,
        messages: list[dict[str, Any]],
        cancel_event: threading.Event | None,
    ) -> Iterator[StreamDelta]:
        """After this turn's landing conflicted: rebuild, resolve, review and land again (bounded).

        Stops when the lander's answer is anything but a content conflict it compared on a
        newer base (``_refork_plan`` says why), when a round would rebuild the same tree as an
        earlier one, and after ``refork_rounds`` rounds.
        """
        if turn.land_status != "conflict" or not self._refork_enabled() or model not in self.cfg.pipelines:
            return
        rounds = int(self.cfg.refork_rounds or 0)
        base = turn.base_branch or "base"
        seen_trees: set[str] = set()
        for round_no in range(1, rounds + 1):
            if _stopping(cancel_event):
                return
            info = yield from self._refork_branch(turn, in_turn=True, seen_trees=seen_trees)
            if not info or info.get("done") or info.get("already"):
                return
            ok = yield from self._resolve_round(turn, model, cancel_event, info, round_no)
            if not ok:
                yield StreamDelta(
                    content="\n\n⚠ The rebuilt work stays uncommitted in this chat's worktree; your next message finishes it.\n"
                )
                return
            yield from self._commit_and_land(turn, model, messages, cancel_event)
            if turn.land_status != "conflict":
                return
        if _stopping(cancel_event):
            return
        # Out of rounds: promise another rebuild only when one would be allowed.
        plan = yield from self._refork_plan(turn)
        if plan is not None:
            yield StreamDelta(
                content=(
                    f"\n\n⚠ Still conflicting with {base} after {rounds} rebuild(s); the branch stays pushed. "
                    f"Your next message rebuilds it again on the newest {base}.\n"
                )
            )

    def _note_land_progress(self, turn: _ChatTurn, **fields: Any) -> None:
        """Record commit/land progress in the chat's turn record (only the record of this run)."""
        if not turn.run_id:
            return
        record = self.turn_states.load(turn.session_id)
        if record and record.get("run_id") == turn.run_id:
            self.turn_states.update(turn.session_id, **fields)

    def _mark_landed_turn(self, session_id: str, turn: _ChatTurn) -> None:
        record = self.turn_states.load(session_id)
        if record and record.get("run_id") == turn.run_id and record.get("status") == TURN_REVIEWED:
            self.turn_states.update(session_id, status=TURN_DONE, error="")

    def _single_stage(self, model: str, opts: _RunOptions) -> StageConfig:
        stage = self.cfg.single_models[model]
        if opts.chat_role == "main" and _stage_writes(stage):
            # The main chat never edits code, whatever model Hermes picked for it.
            return replace(stage, mode="plan", sandbox="read-only")
        return stage

    def run_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        session_id: str = "",
        cancel_event: threading.Event | None = None,
        chat_role: str = "",
        fingerprint: str = "",
        run_id: str = "",
    ) -> Iterator[StreamDelta]:
        """Run either a single native CLI model or a multi-stage pipeline and stream deltas.

        ``chat_role`` is ``"main"`` (answers only; dev tasks get the here/new question),
        ``"task"`` (first message straight to the Planner) or ``""`` (gate, then tree).
        """
        active_session_id = session_id.strip() or f"sess-{uuid.uuid4().hex[:12]}"
        role = str(chat_role or "").strip().lower()
        opts = _RunOptions(
            model=model,
            chat_role=role if role in {"main", "task"} else "",
            fingerprint=fingerprint or turn_fingerprint(model, messages),
            run_id=run_id or uuid.uuid4().hex[:16],
        )
        with self._turns_lock:
            self._running_chats[active_session_id] = self._running_chats.get(active_session_id, 0) + 1
        content_log: list[str] = []
        try:
            for delta in self._dispatch(model, messages, active_session_id, cancel_event, opts):
                if delta.content:
                    content_log.append(delta.content)
                yield delta
        finally:
            with self._turns_lock:
                count = self._running_chats.get(active_session_id, 1) - 1
                if count <= 0:
                    self._running_chats.pop(active_session_id, None)
                else:
                    self._running_chats[active_session_id] = count
            if content_log:
                record = self.turn_states.load(active_session_id)
                if record.get("run_id") == opts.run_id:
                    text = "".join(content_log).strip()
                    self.turn_states.update(active_session_id, final_text=text[-_MAX_RECORD_TEXT:])

    def _dispatch(
        self,
        model: str,
        messages: list[dict[str, Any]],
        session_id: str,
        cancel_event: threading.Event | None,
        opts: _RunOptions,
    ) -> Iterator[StreamDelta]:
        if model not in self.cfg.single_models and model not in self.cfg.pipelines:
            available = sorted(list(self.cfg.pipelines.keys()) + list(self.cfg.single_models.keys()))
            yield StreamDelta(
                is_error=True,
                error_text=f"Unknown model {model!r}. Available models: {', '.join(available)}",
            )
            return
        if model in self.cfg.pipelines:
            reply, messages = self._route(model, messages, session_id, opts)
            if reply is not None:
                yield StreamDelta(content=reply)
                return

        if self._isolation_active():
            yield from self._run_isolated_turn(model, messages, session_id, cancel_event, opts)
            return

        cwd, worktree_note = self._resolve_cwd(session_id)
        if worktree_note:
            yield StreamDelta(reasoning=worktree_note)

        if model in self.cfg.single_models:
            yield from self._run_single_model(self._single_stage(model, opts), messages, session_id, cwd, cancel_event)
            return

        stages = self.cfg.pipelines[model]
        if opts.gate_only:
            main_stages = self._main_stages(stages)
            if main_stages is None:
                yield StreamDelta(content=_NO_MAIN_GATE)
                return
            stages = main_stages
        yield from self._run_pipeline(stages, messages, session_id, cwd, cancel_event, opts=opts)
