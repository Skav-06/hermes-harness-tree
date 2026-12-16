"""NDJSON stream projectors for native CLI harnesses (Codex, Agy, Claude)."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from typing import Any

from . import failures as _failures
from .failures import StageFailure, is_auth_error, is_quota_or_rate_error, is_sandbox_error


@dataclass
class StreamDelta:
    """Normalized incremental chunk produced from a provider CLI stream.

    ``restart``: the stage is starting over on another account or a fresh session, so any
    content collected from it so far is void (callers should drop their buffered stage text).
    ``error_kind``: failure kind for ``is_error`` deltas (see ``failures.KINDS``).
    """

    reasoning: str = ""
    content: str = ""
    session_id: str = ""
    usage: dict[str, int] | None = None
    is_error: bool = False
    error_text: str = ""
    restart: bool = False
    error_kind: str = ""


class QuotaLimitError(StageFailure):
    """Raised when a provider CLI hits a quota, credit, or rate-limit boundary on every account."""

    default_kind = _failures.QUOTA


def _collapse_inline(value: str, limit: int = 160) -> str:
    """Normalize whitespace to a single line and bound length."""
    cleaned = " ".join(value.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit]


def _extract_error_text(raw: Any, fallback: str = "Unknown error") -> str:
    """Extract a readable string error message from heterogeneous CLI payloads."""
    if raw is None:
        return fallback
    if isinstance(raw, str):
        text = raw.strip()
        return text or fallback
    if isinstance(raw, dict):
        for key in ("message", "error", "detail", "reason", "status"):
            val = raw.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, dict):
                nested = _extract_error_text(val, "")
                if nested:
                    return nested
        try:
            return json.dumps(raw, ensure_ascii=False, sort_keys=True)
        except TypeError:
            return str(raw)
    if isinstance(raw, list):
        parts = [_extract_error_text(item, "") for item in raw]
        joined = "; ".join(part for part in parts if part)
        return joined or fallback
    return str(raw)


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _diff_prefix(prev: str, current: str) -> tuple[str, str]:
    """Compute the unseen suffix given a prior emitted snapshot and current snapshot."""
    if not current or current == prev:
        return "", prev
    if not prev:
        return current, current
    if current.startswith(prev):
        return current[len(prev) :], current
    if prev.startswith(current):
        return "", prev
    # Partial rewrite fallback: advance from longest shared prefix.
    prefix_len = 0
    max_len = min(len(prev), len(current))
    while prefix_len < max_len and prev[prefix_len] == current[prefix_len]:
        prefix_len += 1
    return current[prefix_len:], current


def _extract_text_blocks(item: dict[str, Any]) -> str:
    """Extract concatenated text from Codex item fields (text, summary, content)."""
    direct = item.get("text")
    if isinstance(direct, str):
        return direct

    for key in ("summary", "content"):
        seq = item.get(key)
        if isinstance(seq, str):
            return seq
        if isinstance(seq, list):
            parts: list[str] = []
            for entry in seq:
                if isinstance(entry, str):
                    parts.append(entry)
                elif isinstance(entry, dict):
                    txt = entry.get("text") or entry.get("thinking")
                    if isinstance(txt, str):
                        parts.append(txt)
            if parts:
                return "".join(parts)
    return ""


def _extract_tool_target(
    info: Any,
    primary_keys: tuple[str, ...],
    fallback_keys: tuple[str, ...] = (),
    *,
    prompt_limit: int = 80,
    max_len: int = 160,
) -> str:
    """Extract a concise human-readable target summary from a tool argument dict."""
    if isinstance(info, str):
        raw_str = info.strip()
        if not raw_str:
            return ""
        if raw_str.startswith("{"):
            try:
                parsed = json.loads(raw_str)
            except json.JSONDecodeError:
                return _collapse_inline(raw_str, max_len)
            if isinstance(parsed, dict):
                info = parsed
            else:
                return _collapse_inline(raw_str, max_len)
        else:
            return _collapse_inline(raw_str, max_len)

    if not isinstance(info, dict):
        return ""

    # Unwrap nested argument containers if top-level has none of the expected keys.
    search_dicts: list[dict[str, Any]] = [info]
    for wrapper in ("arguments", "args", "input", "params", "parameters"):
        nested = info.get(wrapper)
        if isinstance(nested, dict):
            search_dicts.append(nested)

    for mapping in search_dicts:
        role_val = mapping.get("Role") or mapping.get("role")
        prompt_val = mapping.get("Prompt") or mapping.get("prompt")

        for key in primary_keys:
            if key in ("Role", "role", "Prompt", "prompt"):
                continue
            val = mapping.get(key)
            if isinstance(val, str) and val.strip():
                return _collapse_inline(val, max_len)

        if isinstance(role_val, str) and role_val.strip():
            role_clean = _collapse_inline(role_val, 60)
            if isinstance(prompt_val, str) and prompt_val.strip():
                return f"{role_clean}: {_collapse_inline(prompt_val, prompt_limit)}"
            return role_clean

        if isinstance(prompt_val, str) and prompt_val.strip():
            return _collapse_inline(prompt_val, prompt_limit)

        for key in fallback_keys:
            val = mapping.get(key)
            if isinstance(val, str) and val.strip():
                return _collapse_inline(val, max_len)

    return ""


_SANDBOX_HINTS: tuple[str, ...] = ("bwrap", "approval request failed", "sandbox", "landlock")


class BaseProjector:
    """Base interface for provider-specific NDJSON stream projectors.

    Besides deltas, a projector tracks how the run ended so the runner can judge it:
    ``completed`` (a terminal success event was seen), ``fatal_error`` (a terminal failure
    event), ``last_error`` (any error event, possibly a transient one the CLI recovered
    from), ``sandbox_error`` (a tool call failed because the command sandbox could not
    start) and ``non_json_tail`` (stdout lines that were not stream JSON, e.g. a usage
    message or a crash trace).
    """

    def __init__(self) -> None:
        self.session_id: str = ""
        self.usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self.last_error: str = ""
        self.fatal_error: str = ""
        self.completed: bool = False
        self.sandbox_error: str = ""
        self.non_json_lines: int = 0
        self.non_json_tail: deque[str] = deque(maxlen=20)

    def feed_line(self, line: str) -> list[StreamDelta]:
        """Parse a single NDJSON line from stdout and return zero or more deltas."""
        stripped = line.strip()
        if not stripped:
            return []
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            self._note_non_json(stripped)
            return []
        if not isinstance(data, dict):
            self._note_non_json(stripped)
            return []
        deltas = self._handle_event(data)
        if not self.sandbox_error:
            lowered = stripped.lower()
            if any(hint in lowered for hint in _SANDBOX_HINTS) and self._is_tool_output_event(data):
                match = _failures._SANDBOX_RE.search(stripped.replace("\\n", " "))
                if match is not None:
                    snippet = stripped[max(0, match.start() - 40) : match.end() + 80]
                    self.sandbox_error = "command sandbox failed: " + _collapse_inline(snippet, 220)
                    deltas = list(deltas) + [
                        StreamDelta(
                            is_error=True,
                            error_text=self.sandbox_error,
                            session_id=self.session_id,
                            error_kind=_failures.SANDBOX,
                        )
                    ]
        return deltas

    def _note_non_json(self, text: str) -> None:
        self.non_json_lines += 1
        self.non_json_tail.append(_collapse_inline(text, 300))

    def _is_tool_output_event(self, data: dict[str, Any]) -> bool:
        """True for events that carry tool/command results (where sandbox failures show)."""
        return False

    def run_error(self) -> str:
        """The error that decided the run: a terminal failure, or an error never recovered from."""
        if self.fatal_error:
            return self.fatal_error
        if self.last_error and not self.completed:
            return self.last_error
        return ""

    def flush(self) -> list[StreamDelta]:
        """Flush any buffered state at EOF."""
        return []

    def _handle_event(self, data: dict[str, Any]) -> list[StreamDelta]:
        raise NotImplementedError

    def _update_usage(
        self,
        raw_usage: Any,
        *,
        accumulate: bool = False,
        include_anthropic_cache: bool = False,
    ) -> dict[str, int] | None:
        if not isinstance(raw_usage, dict):
            return None

        prompt = _int_or_none(raw_usage.get("prompt_tokens"))
        used_input_key = False
        if prompt is None:
            for key in (
                "input_tokens",
                "prompt_token_count",
                "promptTokenCount",
                "input_token_count",
                "inputTokenCount",
            ):
                prompt = _int_or_none(raw_usage.get(key))
                if prompt is not None:
                    used_input_key = key == "input_tokens"
                    break

        if include_anthropic_cache and used_input_key and prompt is not None:
            cache_create = _int_or_none(raw_usage.get("cache_creation_input_tokens")) or 0
            cache_read = _int_or_none(raw_usage.get("cache_read_input_tokens")) or 0
            prompt += cache_create + cache_read

        completion = _int_or_none(raw_usage.get("completion_tokens"))
        if completion is None:
            for key in (
                "output_tokens",
                "candidates_token_count",
                "candidatesTokenCount",
                "output_token_count",
                "outputTokenCount",
            ):
                completion = _int_or_none(raw_usage.get(key))
                if completion is not None:
                    break

        total = _int_or_none(raw_usage.get("total_tokens"))
        if total is None:
            for key in ("total_token_count", "totalTokenCount"):
                total = _int_or_none(raw_usage.get(key))
                if total is not None:
                    break

        if prompt is None and completion is None and total is None:
            return None

        p_val = max(0, prompt or 0)
        c_val = max(0, completion or 0)
        t_val = max(0, total) if total is not None else (p_val + c_val)
        if t_val < p_val + c_val:
            t_val = p_val + c_val

        if accumulate:
            self.usage["prompt_tokens"] += p_val
            self.usage["completion_tokens"] += c_val
            self.usage["total_tokens"] = (
                self.usage["prompt_tokens"] + self.usage["completion_tokens"]
            )
        else:
            self.usage["prompt_tokens"] = p_val
            self.usage["completion_tokens"] = c_val
            self.usage["total_tokens"] = t_val

        return dict(self.usage)


class CodexStreamProjector(BaseProjector):
    """Stream projector for ``codex exec --json`` NDJSON output."""

    def __init__(self) -> None:
        super().__init__()
        self._reasoning_emitted: dict[str, str] = {}
        self._content_emitted: dict[str, str] = {}
        self._started_commands: set[str] = set()
        self._seen_file_changes: set[tuple[str, str]] = set()
        self._seen_mcp_calls: set[str] = set()
        self._anon_seq: int = 0
        self._active_anon_ids: dict[str, str] = {}

    def _resolve_item_key(self, event_type: str, item: dict[str, Any], item_type: str) -> str:
        raw_id = item.get("id")
        if raw_id is not None and str(raw_id):
            return str(raw_id)
        if event_type == "item.started" or item_type not in self._active_anon_ids:
            self._anon_seq += 1
            key = f"__anon_{item_type}_{self._anon_seq}"
            self._active_anon_ids[item_type] = key
        else:
            key = self._active_anon_ids[item_type]
        if event_type == "item.completed":
            self._active_anon_ids.pop(item_type, None)
        return key

    def _handle_event(self, data: dict[str, Any]) -> list[StreamDelta]:
        ev_type = str(data.get("type") or "")

        if ev_type == "thread.started":
            thread_id = data.get("thread_id")
            if not thread_id and isinstance(data.get("thread"), dict):
                thread_id = data["thread"].get("id")
            if not thread_id:
                thread_id = data.get("session_id")
            if isinstance(thread_id, str) and thread_id:
                self.session_id = thread_id
                return [StreamDelta(session_id=thread_id)]
            return []

        if ev_type in ("item.started", "item.updated", "item.completed"):
            item = data.get("item")
            if not isinstance(item, dict):
                return []
            return self._handle_item(ev_type, item)

        if ev_type == "turn.completed":
            self.completed = True
            usage = self._update_usage(data.get("usage"), accumulate=True)
            if usage is not None:
                return [StreamDelta(session_id=self.session_id, usage=usage)]
            return []

        if ev_type in ("turn.failed", "error"):
            err_source = data.get("error") if data.get("error") is not None else data
            err_text = _extract_error_text(err_source, fallback=f"Codex {ev_type}")
            self.last_error = err_text
            if ev_type == "turn.failed":
                self.fatal_error = err_text
                self.completed = False
            return [
                StreamDelta(
                    is_error=True,
                    error_text=err_text,
                    session_id=self.session_id,
                )
            ]

        return []

    def _is_tool_output_event(self, data: dict[str, Any]) -> bool:
        if str(data.get("type") or "") not in ("item.started", "item.updated", "item.completed"):
            return False
        item = data.get("item")
        if not isinstance(item, dict):
            return False
        return str(item.get("type") or "") not in ("agent_message", "reasoning", "todo_list", "")

    def _handle_item(self, ev_type: str, item: dict[str, Any]) -> list[StreamDelta]:
        item_type = str(item.get("type") or "")
        item_key = self._resolve_item_key(ev_type, item, item_type)

        if item_type == "reasoning":
            text = _extract_text_blocks(item)
            prev = self._reasoning_emitted.get(item_key, "")
            delta_text, updated = _diff_prefix(prev, text)
            self._reasoning_emitted[item_key] = updated
            if delta_text:
                return [StreamDelta(reasoning=delta_text)]
            return []

        if item_type == "command_execution":
            cmd_raw = item.get("command") or item.get("cmd") or ""
            cmd_str = str(cmd_raw).replace("\r", " ").replace("\n", " ").strip()[:180]
            parts: list[str] = []

            if ev_type == "item.started":
                self._started_commands.add(item_key)
                parts.append(f"\n▸ [codex bash] {cmd_str}\n")
            elif ev_type == "item.updated":
                if item_key not in self._started_commands and cmd_str:
                    self._started_commands.add(item_key)
                    parts.append(f"\n▸ [codex bash] {cmd_str}\n")
            elif ev_type == "item.completed":
                if item_key not in self._started_commands and cmd_str:
                    self._started_commands.add(item_key)
                    parts.append(f"\n▸ [codex bash] {cmd_str}\n")
                exit_code = _int_or_none(item.get("exit_code"))
                status = str(item.get("status") or "").lower()
                if exit_code is not None and exit_code != 0:
                    parts.append(f"\n  ↳ exit {exit_code}\n")
                elif status == "failed":
                    parts.append("\n  ↳ failed\n")
                else:
                    parts.append("\n  ↳ ok\n")

            if parts:
                return [StreamDelta(reasoning="".join(parts))]
            return []

        if item_type == "file_change":
            paths = self._extract_file_change_paths(item)
            if not paths:
                if ev_type != "item.completed":
                    return []
                summary = "files"
            else:
                if len(paths) > 5:
                    summary = ", ".join(paths[:5]) + f" (+{len(paths) - 5} more)"
                else:
                    summary = ", ".join(paths)
            dedupe_key = (item_key, summary)
            if dedupe_key in self._seen_file_changes:
                return []
            self._seen_file_changes.add(dedupe_key)
            return [StreamDelta(reasoning=f"\n✎ [codex edit] {summary}\n")]

        if item_type == "mcp_tool_call":
            server = str(item.get("server") or item.get("server_name") or "").strip()
            tool = str(item.get("tool") or item.get("tool_name") or item.get("name") or "").strip()
            if server and tool:
                target = f"{server}.{tool}"
            else:
                target = server or tool or "mcp"
            parts = []
            if item_key not in self._seen_mcp_calls:
                self._seen_mcp_calls.add(item_key)
                parts.append(f"\n⚡ [codex mcp] {target}\n")
            if ev_type == "item.completed" and item.get("error"):
                err_msg = _collapse_inline(_extract_error_text(item.get("error")), 140)
                parts.append(f"\n  ↳ error: {err_msg}\n")
            if parts:
                return [StreamDelta(reasoning="".join(parts))]
            return []

        if item_type == "agent_message":
            text = _extract_text_blocks(item)
            prev = self._content_emitted.get(item_key, "")
            delta_text, updated = _diff_prefix(prev, text)
            self._content_emitted[item_key] = updated
            if delta_text:
                return [StreamDelta(content=delta_text)]
            return []

        return []

    @staticmethod
    def _extract_file_change_paths(item: dict[str, Any]) -> list[str]:
        paths: list[str] = []
        changes = item.get("changes")
        if isinstance(changes, list):
            for entry in changes:
                if isinstance(entry, str) and entry.strip():
                    paths.append(entry.strip())
                elif isinstance(entry, dict):
                    p = entry.get("path") or entry.get("file_path")
                    if isinstance(p, str) and p.strip():
                        paths.append(p.strip())
        if not paths and isinstance(item.get("paths"), list):
            for entry in item["paths"]:
                if isinstance(entry, str) and entry.strip():
                    paths.append(entry.strip())
        if not paths:
            single = item.get("path") or item.get("file_path")
            if isinstance(single, str) and single.strip():
                paths.append(single.strip())
        # Preserve order while deduplicating.
        seen: set[str] = set()
        unique: list[str] = []
        for p in paths:
            if p not in seen:
                seen.add(p)
                unique.append(p)
        return unique


class AgyStreamProjector(BaseProjector):
    """Stream projector for ``agy -p --output-format stream-json`` NDJSON output."""

    _TOOL_PRIMARY_KEYS: tuple[str, ...] = (
        "Path",
        "path",
        "file_path",
        "AbsolutePath",
        "TargetFile",
        "SearchPath",
        "CommandLine",
        "command",
        "cmd",
        "Role",
        "Prompt",
    )
    _TOOL_FALLBACK_KEYS: tuple[str, ...] = (
        "Query",
        "query",
        "Pattern",
        "pattern",
        "url",
        "Url",
        "URL",
        "Description",
        "description",
        "toolSummary",
    )

    def __init__(self) -> None:
        super().__init__()
        self._seen_tools: set[tuple[Any, str, str]] = set()
        self._last_anon_tool: tuple[str, str] | None = None
        self._thought_emitted: dict[Any, str] = {}
        self._emitted_any_content: bool = False

    def _capture_conversation_id(self, *containers: Any) -> str:
        for obj in containers:
            if not isinstance(obj, dict):
                continue
            cid = obj.get("conversation_id") or obj.get("session_id")
            if isinstance(cid, str) and cid:
                if cid != self.session_id:
                    self.session_id = cid
                    return cid
                return ""
        return ""

    def _handle_event(self, data: dict[str, Any]) -> list[StreamDelta]:
        event = str(data.get("event") or data.get("type") or "")

        if event == "init":
            init_obj = data.get("init") if isinstance(data.get("init"), dict) else {}
            new_cid = self._capture_conversation_id(init_obj, data)
            if new_cid:
                return [StreamDelta(session_id=new_cid)]
            return []

        if event == "step_update":
            step = data.get("step_update")
            if not isinstance(step, dict):
                step = {}

            new_cid = self._capture_conversation_id(step, data)
            step_type = str(step.get("step_type") or step.get("type") or "").lower()
            step_key = step.get("step_id") if step.get("step_id") is not None else step.get("step_index")

            reasoning_parts: list[str] = []
            content_parts: list[str] = []

            thought_delta = step.get("thought_delta")
            if not isinstance(thought_delta, str) or not thought_delta:
                thought_delta = step.get("thinking_delta")
            if isinstance(thought_delta, str) and thought_delta:
                reasoning_parts.append(thought_delta)
                self._last_anon_tool = None

            if step_type in ("thought", "thinking"):
                self._last_anon_tool = None
                if not reasoning_parts:
                    td = step.get("text_delta")
                    if isinstance(td, str) and td:
                        reasoning_parts.append(td)
                    else:
                        full_text = step.get("text")
                        if isinstance(full_text, str) and full_text:
                            tkey = step_key if step_key is not None else "__thought__"
                            prev = self._thought_emitted.get(tkey, "")
                            diff, updated = _diff_prefix(prev, full_text)
                            self._thought_emitted[tkey] = updated
                            if diff:
                                reasoning_parts.append(diff)
            elif step_type == "tool":
                tool_name = str(step.get("tool_name") or step.get("name") or "tool").strip() or "tool"
                summary = _extract_tool_target(
                    step.get("tool_info"),
                    self._TOOL_PRIMARY_KEYS,
                    self._TOOL_FALLBACK_KEYS,
                    prompt_limit=80,
                    max_len=140,
                )
                should_emit = True
                if step_key is not None:
                    dedupe_key = (step_key, tool_name, summary)
                    if dedupe_key in self._seen_tools:
                        should_emit = False
                    else:
                        self._seen_tools.add(dedupe_key)
                else:
                    anon_key = (tool_name, summary)
                    if self._last_anon_tool == anon_key:
                        should_emit = False
                    else:
                        self._last_anon_tool = anon_key

                if should_emit:
                    if summary:
                        reasoning_parts.append(f"\n⚡ [agy · {tool_name}] {summary}\n")
                    else:
                        reasoning_parts.append(f"\n⚡ [agy · {tool_name}]\n")
            else:
                text_delta = step.get("text_delta")
                if isinstance(text_delta, str) and text_delta:
                    content_parts.append(text_delta)
                    self._emitted_any_content = True
                    self._last_anon_tool = None

            raw_usage = step.get("usage") if isinstance(step.get("usage"), dict) else data.get("usage")
            usage = self._update_usage(raw_usage) if isinstance(raw_usage, dict) else None

            reasoning_str = "".join(reasoning_parts)
            content_str = "".join(content_parts)
            if reasoning_str or content_str or new_cid or usage is not None:
                return [
                    StreamDelta(
                        reasoning=reasoning_str,
                        content=content_str,
                        session_id=new_cid,
                        usage=usage,
                    )
                ]
            return []

        if event == "result":
            res = data.get("result") if isinstance(data.get("result"), dict) else data
            self._capture_conversation_id(res, data)
            raw_usage = res.get("usage") if isinstance(res.get("usage"), dict) else data.get("usage")
            usage = self._update_usage(raw_usage) if isinstance(raw_usage, dict) else None

            err_obj = res.get("error")
            status = res.get("status")
            if err_obj or (status and status != "SUCCESS"):
                err_text = _extract_error_text(err_obj, fallback=str(status)) if err_obj else str(status)
                self.last_error = err_text
                self.fatal_error = err_text
                self.completed = False
                return [
                    StreamDelta(
                        is_error=True,
                        error_text=err_text,
                        session_id=self.session_id,
                        usage=usage,
                    )
                ]

            self.completed = True
            fallback_content = ""
            if not self._emitted_any_content:
                cand = res.get("text") or res.get("response")
                if isinstance(cand, str) and cand:
                    fallback_content = cand
                    self._emitted_any_content = True

            if fallback_content or self.session_id or usage is not None:
                return [
                    StreamDelta(
                        content=fallback_content,
                        session_id=self.session_id,
                        usage=usage,
                    )
                ]
            return []

        if event == "error":
            err_source = data.get("error") if data.get("error") is not None else data
            err_text = _extract_error_text(err_source, fallback="Agy CLI error")
            self.last_error = err_text
            return [
                StreamDelta(
                    is_error=True,
                    error_text=err_text,
                    session_id=self.session_id,
                )
            ]

        return []

    _TEXT_STEP_TYPES: frozenset[str] = frozenset(
        {"thought", "thinking", "agent_response", "response", "text", "message", "assistant", ""}
    )

    def _is_tool_output_event(self, data: dict[str, Any]) -> bool:
        event = str(data.get("event") or data.get("type") or "")
        if event != "step_update":
            return False
        step = data.get("step_update")
        if not isinstance(step, dict):
            return False
        step_type = str(step.get("step_type") or step.get("type") or "").lower()
        return step_type not in self._TEXT_STEP_TYPES


@dataclass
class _ClaudeScopeState:
    """Per-scope (main vs subagent) partial-streaming dedupe state."""

    saw_thinking: bool = False
    saw_text: bool = False
    current_msg_id: str = ""
    stream_thinking_buf: str = ""
    stream_text_buf: str = ""
    pending_thinking: str = ""
    pending_text: str = ""
    assistant_consumed_thinking: bool = False
    assistant_consumed_text: bool = False
    in_subagent_text: bool = False


class ClaudeStreamProjector(BaseProjector):
    """Stream projector for ``claude -p --output-format stream-json --verbose ...``."""

    _TOOL_PRIMARY_KEYS: tuple[str, ...] = (
        "file_path",
        "path",
        "command",
        "pattern",
    )
    _TOOL_FALLBACK_KEYS: tuple[str, ...] = (
        "query",
        "url",
        "prompt",
        "notebook_path",
        "subagent_type",
        "description",
    )

    def __init__(self) -> None:
        super().__init__()
        self._saw_stream_thinking: bool = False
        self._saw_stream_text: bool = False
        self._emitted_any_content: bool = False
        self._emitted_any_reasoning: bool = False
        self._scopes: dict[str, _ClaudeScopeState] = {"": _ClaudeScopeState()}
        self._streamed_thinking_msg_ids: set[str] = set()
        self._streamed_text_msg_ids: set[str] = set()

    def _scope_state(self, parent_id: str | None) -> _ClaudeScopeState:
        key = str(parent_id or "")
        state = self._scopes.get(key)
        if state is None:
            state = _ClaudeScopeState()
            self._scopes[key] = state
        return state

    def _sync_main_flags(self) -> None:
        main = self._scopes[""]
        self._saw_stream_thinking = main.saw_thinking
        self._saw_stream_text = main.saw_text

    def _capture_session_id(self, data: dict[str, Any]) -> str:
        sid = data.get("session_id")
        if isinstance(sid, str) and sid:
            if sid != self.session_id:
                self.session_id = sid
                return sid
        return ""

    def _handle_event(self, data: dict[str, Any]) -> list[StreamDelta]:
        ev_type = str(data.get("type") or "")

        if ev_type == "system":
            new_sid = self._capture_session_id(data)
            if new_sid:
                return [StreamDelta(session_id=new_sid)]
            return []

        if ev_type == "stream_event":
            return self._handle_stream_event(data)

        if ev_type == "assistant":
            return self._handle_assistant(data)

        if ev_type == "result":
            return self._handle_result(data)

        if ev_type == "user":
            # Tool results; nothing to show, but sandbox failures are detected in feed_line.
            self._capture_session_id(data)
            return []

        if ev_type == "error":
            err_source = data.get("error") if data.get("error") is not None else data
            err_text = _extract_error_text(err_source, fallback="Claude CLI error")
            self.last_error = err_text
            return [
                StreamDelta(
                    is_error=True,
                    error_text=err_text,
                    session_id=self.session_id,
                )
            ]

        return []

    def _is_tool_output_event(self, data: dict[str, Any]) -> bool:
        return str(data.get("type") or "") == "user"

    def _handle_stream_event(self, data: dict[str, Any]) -> list[StreamDelta]:
        self._capture_session_id(data)
        ev = data.get("event")
        if not isinstance(ev, dict):
            return []

        parent_id = data.get("parent_tool_use_id")
        is_subagent = bool(parent_id)
        parent_prefix = "[subagent] " if is_subagent else ""
        state = self._scope_state(parent_id)
        inner_type = str(ev.get("type") or "")

        if inner_type == "message_start":
            msg = ev.get("message")
            msg_id = str(msg.get("id") or "") if isinstance(msg, dict) else ""
            state.current_msg_id = msg_id
            state.saw_thinking = False
            state.saw_text = False
            state.stream_thinking_buf = ""
            state.stream_text_buf = ""
            state.pending_thinking = ""
            state.pending_text = ""
            state.assistant_consumed_thinking = False
            state.assistant_consumed_text = False
            state.in_subagent_text = False
            if not is_subagent:
                self._sync_main_flags()
            return []

        if inner_type == "content_block_start":
            state.in_subagent_text = False
            cb = ev.get("content_block")
            if isinstance(cb, dict) and cb.get("type") == "tool_use":
                name = str(cb.get("name") or "tool")
                self._emitted_any_reasoning = True
                return [StreamDelta(reasoning=f"\n⚡ [claude {parent_prefix}· {name}]\n")]
            return []

        if inner_type == "content_block_delta":
            delta_obj = ev.get("delta")
            if not isinstance(delta_obj, dict):
                return []
            dtype = str(delta_obj.get("type") or "")

            if dtype == "thinking_delta":
                thinking = delta_obj.get("thinking")
                state.saw_thinking = True
                state.pending_thinking = ""
                state.assistant_consumed_thinking = False
                if state.current_msg_id:
                    self._streamed_thinking_msg_ids.add(state.current_msg_id)
                if not is_subagent:
                    self._sync_main_flags()
                if isinstance(thinking, str) and thinking:
                    state.stream_thinking_buf += thinking
                    self._emitted_any_reasoning = True
                    return [StreamDelta(reasoning=thinking)]
                return []

            if dtype == "text_delta":
                text = delta_obj.get("text")
                state.saw_text = True
                state.pending_text = ""
                state.assistant_consumed_text = False
                if state.current_msg_id:
                    self._streamed_text_msg_ids.add(state.current_msg_id)
                if not is_subagent:
                    self._sync_main_flags()
                if isinstance(text, str) and text:
                    state.stream_text_buf += text
                    if is_subagent:
                        if not state.in_subagent_text:
                            prefix = "\n[subagent] " if self._emitted_any_reasoning else "[subagent] "
                            state.in_subagent_text = True
                            self._emitted_any_reasoning = True
                            return [StreamDelta(reasoning=f"{prefix}{text}")]
                        self._emitted_any_reasoning = True
                        return [StreamDelta(reasoning=text)]
                    self._emitted_any_content = True
                    return [StreamDelta(content=text)]
                return []

            return []

        if inner_type == "content_block_stop":
            state.in_subagent_text = False
            return []

        if inner_type == "message_stop":
            # Retain buffered text once if the companion assistant snapshot arrives after message_stop.
            if state.saw_thinking and not state.assistant_consumed_thinking and state.stream_thinking_buf:
                state.pending_thinking = state.stream_thinking_buf
            if state.saw_text and not state.assistant_consumed_text and state.stream_text_buf:
                state.pending_text = state.stream_text_buf

            state.saw_thinking = False
            state.saw_text = False
            state.current_msg_id = ""
            state.stream_thinking_buf = ""
            state.stream_text_buf = ""
            state.assistant_consumed_thinking = False
            state.assistant_consumed_text = False
            state.in_subagent_text = False
            if not is_subagent:
                self._sync_main_flags()
            return []

        return []

    def _handle_assistant(self, data: dict[str, Any]) -> list[StreamDelta]:
        self._capture_session_id(data)
        parent_id = data.get("parent_tool_use_id")
        is_subagent = bool(parent_id)
        state = self._scope_state(parent_id)

        message = data.get("message")
        if not isinstance(message, dict):
            return []
        msg_id = str(message.get("id") or "")
        blocks = message.get("content")
        if not isinstance(blocks, list):
            return []

        thinking_streamed = state.saw_thinking or (
            bool(msg_id) and msg_id in self._streamed_thinking_msg_ids
        )
        text_streamed = state.saw_text or (
            bool(msg_id) and msg_id in self._streamed_text_msg_ids
        )

        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        processed_thinking = False
        processed_text = False

        for block in blocks:
            if not isinstance(block, dict):
                continue
            btype = str(block.get("type") or "")

            if btype == "thinking":
                processed_thinking = True
                thinking_text = block.get("thinking") or block.get("text") or ""
                already_sent = thinking_streamed or (
                    bool(state.pending_thinking) and thinking_text == state.pending_thinking
                )
                if isinstance(thinking_text, str) and thinking_text and not already_sent:
                    reasoning_parts.append(thinking_text)
                    self._emitted_any_reasoning = True

            elif btype == "tool_use":
                name = str(block.get("name") or "tool")
                target = _extract_tool_target(
                    block.get("input"),
                    self._TOOL_PRIMARY_KEYS,
                    self._TOOL_FALLBACK_KEYS,
                    prompt_limit=100,
                    max_len=160,
                )
                if target:
                    reasoning_parts.append(f"\n  ↳ {name}: {target}\n")
                    self._emitted_any_reasoning = True

            elif btype == "text":
                processed_text = True
                text = block.get("text") or ""
                already_sent = text_streamed or (
                    bool(state.pending_text) and text == state.pending_text
                )
                if isinstance(text, str) and text and not already_sent:
                    if is_subagent:
                        prefix = (
                            "\n[subagent] "
                            if (self._emitted_any_reasoning or reasoning_parts)
                            else "[subagent] "
                        )
                        reasoning_parts.append(f"{prefix}{text}")
                        self._emitted_any_reasoning = True
                    else:
                        content_parts.append(text)
                        self._emitted_any_content = True

        if processed_thinking:
            state.saw_thinking = False
            state.pending_thinking = ""
            state.stream_thinking_buf = ""
            state.assistant_consumed_thinking = True

        if processed_text:
            state.saw_text = False
            state.pending_text = ""
            state.stream_text_buf = ""
            state.assistant_consumed_text = True

        if not is_subagent:
            self._sync_main_flags()

        reasoning_str = "".join(reasoning_parts)
        content_str = "".join(content_parts)
        if reasoning_str or content_str:
            return [StreamDelta(reasoning=reasoning_str, content=content_str)]
        return []

    def _handle_result(self, data: dict[str, Any]) -> list[StreamDelta]:
        self._capture_session_id(data)
        usage = self._update_usage(data.get("usage"), include_anthropic_cache=True)

        errors_list = data.get("errors")
        has_errors_list = isinstance(errors_list, list) and len(errors_list) > 0
        subtype = str(data.get("subtype") or "")
        is_err = (
            bool(data.get("is_error"))
            or has_errors_list
            or subtype.startswith("error")
        )

        if is_err:
            if has_errors_list:
                err_text = _extract_error_text(errors_list, fallback="Claude execution error")
            elif data.get("error"):
                err_text = _extract_error_text(data.get("error"), fallback="Claude execution error")
            elif isinstance(data.get("result"), str) and data["result"].strip():
                err_text = data["result"].strip()
            else:
                err_text = subtype or "Claude execution error"

            self.last_error = err_text
            self.fatal_error = err_text
            self.completed = False
            return [
                StreamDelta(
                    is_error=True,
                    error_text=err_text,
                    session_id=self.session_id,
                    usage=usage,
                )
            ]

        self.completed = True
        content = ""
        res_text = data.get("result")
        if not self._emitted_any_content and isinstance(res_text, str) and res_text:
            content = res_text
            self._emitted_any_content = True

        if content or self.session_id or usage is not None:
            return [
                StreamDelta(
                    content=content,
                    session_id=self.session_id,
                    usage=usage,
                )
            ]
        return []


def make_projector(provider: str) -> BaseProjector:
    """Create a stream projector instance for ``codex``, ``agy``, or ``claude``."""
    norm = provider.strip().lower()
    if norm == "codex":
        return CodexStreamProjector()
    if norm == "agy":
        return AgyStreamProjector()
    if norm == "claude":
        return ClaudeStreamProjector()
    raise ValueError(f"Unsupported provider for stream projector: {provider!r}")


__all__ = [
    "StreamDelta",
    "QuotaLimitError",
    "StageFailure",
    "is_quota_or_rate_error",
    "is_auth_error",
    "is_sandbox_error",
    "BaseProjector",
    "CodexStreamProjector",
    "AgyStreamProjector",
    "ClaudeStreamProjector",
    "make_projector",
]
