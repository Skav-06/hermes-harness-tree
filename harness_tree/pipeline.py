"""Multi-stage Agent Tree orchestration and session state management."""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .accounts import AccountPool
from .config import HarnessConfig, StageConfig
from .projectors import QuotaLimitError, StreamDelta
from .runner import StageExecutionError, enforce_forbidden_paths, stream_stage

QUESTION_MARKER = "[QUESTION_FOR_USER]"
FORWARD_MARKER = "[FORWARD_TO_TREE]"
_MAX_CONTEXT_MSG_CHARS = 2500
_MAX_PLAN_INLINE_CHARS = 12000
_MAX_EXEC_SUMMARY_CHARS = 6000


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
            for key, value in fields.items():
                record[str(key)] = str(value)
            self._save()
            return dict(record)

    def set_provider_session(self, session_id: str, provider: str, provider_session_id: str) -> None:
        if not session_id or not provider or not provider_session_id:
            return
        self.update(session_id, **{provider: provider_session_id})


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


def _ensure_git_exclude(cwd: Path, pattern: str = ".harness_tree/") -> None:
    if not (cwd / ".git").exists():
        return
    exclude_path: Path | None = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-path", "info/exclude"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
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


def _git_change_snapshot(cwd: Path) -> str:
    if not (cwd / ".git").exists():
        return "(not a git repository)"
    parts: list[str] = []
    try:
        diff_stat = subprocess.run(
            ["git", "diff", "--stat"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        if diff_stat.returncode == 0 and diff_stat.stdout.strip():
            parts.append("git diff --stat:\n" + diff_stat.stdout.strip())

        staged_stat = subprocess.run(
            ["git", "diff", "--cached", "--stat"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        if staged_stat.returncode == 0 and staged_stat.stdout.strip():
            parts.append("git diff --cached --stat:\n" + staged_stat.stdout.strip())

        status_proc = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        if status_proc.returncode == 0 and status_proc.stdout.strip():
            parts.append("git status --short:\n" + status_proc.stdout.strip())
    except FileNotFoundError:
        return "(git executable not available)"

    return "\n\n".join(parts) if parts else "(no working tree changes detected)"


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


def _provider_session_key(provider: str, mode: str) -> str:
    """Isolate gate/plan/review CLI sessions from exec so sandboxes and efforts never bleed."""
    norm_mode = (mode or "exec").strip().lower()
    if norm_mode == "exec":
        return provider
    return f"{provider}:{norm_mode}"


def _build_gate_prompt(user_prompt: str, *, force_qa: bool = False) -> str:
    fmt_rule = (
        "Formatting: Write file and code references in plain backticks (e.g. `cdp.py`), "
        "NEVER as markdown file:// links. Only use `![alt](/workspace/v3/path.png)` when displaying an image."
    )
    if force_qa:
        lines = [
            "You are the Front-Door Q&A & Repo Memory Concierge for software development.",
            "Operate strictly in READ-ONLY mode. NEVER create, edit, or delete files.",
            "Inspect the workspace (`CLAUDE.md`, `AGENTS.md`, docs, `git log`, relevant source files) as needed so your answer is grounded in exact repo state.",
            fmt_rule,
            f"Answer the user directly and concisely. NEVER output `{FORWARD_MARKER}`.",
            "",
            "User Request:",
            user_prompt,
        ]
        return "\n".join(lines)

    lines = [
        "You are Stage 1 (Front-Door Q&A & Memory Gate) of a multi-stage software engineering pipeline.",
        "Operate strictly in READ-ONLY mode. NEVER create, edit, or delete files.",
        "",
        "STEP 1 — INSTANT ROUTING CHECK (decide BEFORE calling any tools):",
        "Classify the user's latest message into (A) or (B):",
        "(A) Implementation / coding / bugfix / UI / refactor / config / test / deploy request — including short approvals like 'yes build it', 'apply that fix', or 'do it'.",
        "(B) Catch-up question, repo/history memory lookup ('how did we build X?', 'what changed?', 'remind me'), status check, or architectural discussion where no file changes are requested yet.",
        "",
        "Rules:",
        f"- If (A): DO NOT read files or run any tools. Immediately output ONLY `{FORWARD_MARKER}` and stop.",
        f"- If (B): Inspect workspace files, docs (`CLAUDE.md`, `AGENTS.md`), or `git log` read-only as needed for accuracy, then answer the user directly and concisely. Do NOT output `{FORWARD_MARKER}`.",
        f"- {fmt_rule}",
        "",
        "User Request:",
        user_prompt,
    ]
    return "\n".join(lines)


def _build_planner_prompt(user_prompt: str, forbidden_prefixes: list[str]) -> str:
    lines = [
        "You are Stage 1 (Planner) of a 3-stage software engineering pipeline.",
        "Operate in READ-ONLY planning mode. Inspect the relevant codebase files and produce a",
        "concrete, actionable implementation plan for the Executor stage.",
        "",
        "Requirements for your plan:",
        "1. Summarize the goal and exact files/symbols to inspect or change.",
        "2. Provide ordered, unambiguous implementation steps and key edge cases.",
        "3. Define concrete verification / test checks for the Reviewer stage.",
        f"4. ONLY if critical user clarification is strictly required before writing code, output "
        f"`{QUESTION_MARKER}` followed by concise, specific questions and stop.",
    ]
    if forbidden_prefixes:
        lines.append(
            "5. Forbidden paths (must NEVER be modified or deleted): "
            + ", ".join(forbidden_prefixes)
        )
    lines.extend(["", "User Request:", user_prompt])
    return "\n".join(lines)


def _build_executor_prompt(
    user_prompt: str,
    plan_path: Path | None,
    plan_text: str,
    forbidden_prefixes: list[str],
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

    if test_commands:
        lines.append("")
        lines.append("Configured Test / Verification Commands (run and verify):")
        for cmd in test_commands:
            lines.append(f"- `{cmd}`")

    lines.extend(
        [
            "",
            "Formatting: Write file and code references in plain backticks (e.g. `cdp.py`), "
            "NEVER as markdown file:// links. Only use `![alt](/workspace/v3/path.png)` when displaying an image.",
            "Conclude with a clear, factual final response summarizing:",
            "- What was implemented or fixed",
            "- Verification commands run and their exact results",
            "- Any remaining risks or follow-ups (if any)",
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
        return models

    def _resolve_cwd(self, session_id: str) -> tuple[Path, str]:
        base_cwd = self.cfg.workspace_dir
        if not self.cfg.worktree_isolation or not (base_cwd / ".git").exists():
            return base_cwd, ""

        record = self.sessions.get(session_id)
        existing_wt = record.get("worktree", "").strip()
        if existing_wt and Path(existing_wt).is_dir():
            return Path(existing_wt), ""

        safe_slug = _safe_session_slug(session_id)
        wt_path = self.cfg.state_dir / "worktrees" / safe_slug
        if wt_path.is_dir() and (wt_path / ".git").exists():
            self.sessions.update(session_id, worktree=str(wt_path))
            return wt_path, ""

        wt_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run(
                ["git", "worktree", "add", "--detach", str(wt_path), "HEAD"],
                cwd=str(base_cwd),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and wt_path.is_dir():
                self.sessions.update(session_id, worktree=str(wt_path))
                return wt_path, f"\n⎇ Created isolated git worktree: {wt_path}\n"
            warn = proc.stderr.strip() or f"exit status {proc.returncode}"
            return base_cwd, f"\n⚠ Worktree creation failed ({warn}); using workspace {base_cwd}\n"
        except FileNotFoundError:
            return base_cwd, "\n⚠ git not found; skipping worktree isolation\n"

    def _stage_candidates(self, stage: StageConfig) -> list[StageConfig]:
        candidates = [stage]
        for fb in stage.fallback_providers:
            fb_provider = str(fb.get("provider", "")).strip()
            fb_model = str(fb.get("model", "")).strip()
            if not fb_provider or not fb_model:
                continue
            candidates.append(
                StageConfig(
                    name=str(fb.get("name") or stage.name),
                    provider=fb_provider,
                    model=fb_model,
                    effort=str(fb.get("effort") or stage.effort),
                    mode=str(fb.get("mode") or stage.mode),
                    sandbox=str(fb.get("sandbox") or stage.sandbox),
                    extra_settings=dict(stage.extra_settings)
                    if fb_provider == stage.provider
                    else {},
                    fallback_providers=[],
                )
            )
        return candidates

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
    ) -> Iterator[StreamDelta]:
        session_key = _provider_session_key(stage.provider, stage.mode)
        resume_id = self.sessions.get_provider_session(session_id, session_key)
        pinned_slot = self.sessions.get_provider_session(session_id, session_key + "@slot")
        prompt = _extract_user_prompt(messages, include_context=not bool(resume_id))
        fresh_prompt = _extract_user_prompt(messages, include_context=True) if resume_id else None
        if not prompt:
            yield StreamDelta(is_error=True, error_text="Empty prompt in request messages.")
            return

        captured_session_id = ""
        run_meta: dict[str, Any] = {}
        try:
            for delta in stream_stage(
                self.cfg,
                self.pool,
                stage,
                prompt,
                cwd,
                resume_id=resume_id,
                cancel_event=cancel_event,
                preferred_slot_id=pinned_slot,
                fresh_prompt=fresh_prompt,
                meta=run_meta,
            ):
                if delta.session_id:
                    captured_session_id = delta.session_id
                yield delta
        except (FileNotFoundError, QuotaLimitError, StageExecutionError, ValueError) as exc:
            yield StreamDelta(is_error=True, error_text=str(exc))
            return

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
    ) -> str:
        if cand.mode == "gate":
            return _build_gate_prompt(user_prompt, force_qa=force_qa)
        if cand.mode == "plan":
            return _build_planner_prompt(
                user_prompt,
                self.cfg.forbidden_prefixes,
            )
        if cand.mode == "review":
            git_snapshot = _git_change_snapshot(cwd)
            return _build_reviewer_prompt(
                user_prompt,
                plan_path,
                plan_text,
                exec_summary,
                git_snapshot,
                self.cfg.test_commands,
                self.cfg.forbidden_prefixes,
                last_reverted_paths,
            )
        return _build_executor_prompt(
            user_prompt,
            plan_path,
            plan_text,
            self.cfg.forbidden_prefixes,
        )

    def _run_parallel_branches(
        self,
        stage: StageConfig,
        stage_num: int,
        total_stages: int,
        is_final_stage: bool,
        messages: list[dict[str, Any]],
        session_id: str,
        cwd: Path,
        plan_path: Path | None,
        plan_text: str,
        exec_summary: str,
        last_reverted_paths: list[str],
        cancel_event: threading.Event | None,
        result_box: dict[str, Any],
        include_context: bool = False,
    ) -> Iterator[StreamDelta]:
        """Run a stage's branches concurrently and stream tagged live deltas."""
        branches = stage.branches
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

        def _worker(branch_idx: int, branch_stage: StageConfig) -> None:
            branch_cwd = cwd
            temp_wt: Path | None = None
            needs_write = branch_stage.mode not in {"plan", "gate"} and branch_stage.sandbox != "read-only"
            locked_non_git = False

            try:
                if needs_write and is_git_repo:
                    wt_root = self.cfg.state_dir / "branch_worktrees"
                    wt_root.mkdir(parents=True, exist_ok=True)
                    wt_dir = wt_root / f"{safe_slug}_{stage_num}_{branch_idx}_{uuid.uuid4().hex[:6]}"
                    wt_proc = subprocess.run(
                        ["git", "worktree", "add", "--detach", str(wt_dir), "HEAD"],
                        cwd=str(cwd),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if wt_proc.returncode == 0 and wt_dir.is_dir():
                        temp_wt = wt_dir
                        branch_cwd = wt_dir
                    else:
                        write_lock.acquire()
                        locked_non_git = True
                elif needs_write:
                    write_lock.acquire()
                    locked_non_git = True

                candidates = self._stage_candidates(branch_stage)
                branch_succeeded = False
                branch_content_chunks: list[str] = []
                branch_usage: dict[str, Any] | None = None
                last_err = ""

                for cand_idx, cand in enumerate(candidates):
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    has_more = cand_idx + 1 < len(candidates)
                    next_cand = candidates[cand_idx + 1] if has_more else None

                    if not self._cli_available(cand.provider):
                        if next_cand is not None:
                            event_q.put((
                                "delta",
                                branch_idx,
                                branch_stage.name,
                                StreamDelta(
                                    reasoning=(
                                        f"\n⚠ [{cand.provider}] CLI not found → "
                                        f"falling back to {next_cand.provider}/{next_cand.model}...\n"
                                    )
                                ),
                            ))
                            continue
                        last_err = (
                            f"CLI binary '{self.cfg.cli_command_for(cand.provider)}' "
                            f"for provider '{cand.provider}' not found in PATH."
                        )
                        break

                    user_prompt = _extract_user_prompt(
                        messages,
                        include_context=include_context,
                    )
                    if not user_prompt:
                        last_err = "Empty prompt in request messages."
                        break

                    stage_prompt = self._build_stage_prompt(
                        cand,
                        user_prompt,
                        plan_path=plan_path,
                        plan_text=plan_text,
                        exec_summary=exec_summary,
                        cwd=branch_cwd,
                        last_reverted_paths=last_reverted_paths,
                    )
                    branch_prompt = (
                        f"You are parallel branch '{branch_stage.name}' in stage '{stage.name}'. "
                        "Focus strictly on this branch's scope.\n\n" + stage_prompt
                    )

                    event_q.put((
                        "delta",
                        branch_idx,
                        branch_stage.name,
                        StreamDelta(
                            reasoning=(
                                f"\n▸ [{branch_stage.name}] "
                                f"{cand.provider} / {cand.model} ({cand.effort})\n"
                            )
                        ),
                    ))

                    emitted_meaningful = False
                    branch_content_chunks = []
                    branch_usage = None

                    try:
                        for delta in stream_stage(
                            self.cfg,
                            self.pool,
                            cand,
                            branch_prompt,
                            branch_cwd,
                            resume_id="",
                            cancel_event=cancel_event,
                        ):
                            if delta.usage:
                                branch_usage = delta.usage
                            if delta.reasoning:
                                emitted_meaningful = True
                                event_q.put((
                                    "delta",
                                    branch_idx,
                                    branch_stage.name,
                                    StreamDelta(reasoning=delta.reasoning),
                                ))
                            if delta.content:
                                emitted_meaningful = True
                                branch_content_chunks.append(delta.content)
                                event_q.put((
                                    "delta",
                                    branch_idx,
                                    branch_stage.name,
                                    StreamDelta(reasoning=delta.content),
                                ))
                            if delta.is_error:
                                event_q.put(("delta", branch_idx, branch_stage.name, delta))

                        branch_succeeded = True
                        break
                    except (FileNotFoundError, QuotaLimitError, StageExecutionError) as exc:
                        can_fb = next_cand is not None and (
                            isinstance(exc, (FileNotFoundError, QuotaLimitError))
                            or not emitted_meaningful
                        )
                        if can_fb and next_cand is not None:
                            event_q.put((
                                "delta",
                                branch_idx,
                                branch_stage.name,
                                StreamDelta(
                                    reasoning=(
                                        f"\n⚠ [{branch_stage.name}] {cand.provider} failed ({exc}) "
                                        f"→ falling back to {next_cand.provider}/{next_cand.model}...\n"
                                    )
                                ),
                            ))
                            continue
                        last_err = str(exc)
                        break
                    except ValueError as exc:
                        last_err = str(exc)
                        break

                if branch_succeeded and temp_wt is not None:
                    subprocess.run(
                        ["git", "add", "-A"],
                        cwd=str(temp_wt),
                        capture_output=True,
                        check=False,
                    )
                    diff_proc = subprocess.run(
                        ["git", "diff", "--cached", "--binary"],
                        cwd=str(temp_wt),
                        capture_output=True,
                        check=False,
                    )
                    patch_bytes = diff_proc.stdout or b""
                    if patch_bytes.strip():
                        with write_lock:
                            apply_proc = subprocess.run(
                                ["git", "apply", "--3way", "--whitespace=nowarn"],
                                cwd=str(cwd),
                                input=patch_bytes,
                                capture_output=True,
                                check=False,
                            )
                            if apply_proc.returncode != 0:
                                fallback_apply = subprocess.run(
                                    ["git", "apply", "--whitespace=nowarn"],
                                    cwd=str(cwd),
                                    input=patch_bytes,
                                    capture_output=True,
                                    check=False,
                                )
                                if fallback_apply.returncode != 0:
                                    err_msg = (
                                        fallback_apply.stderr.decode("utf-8", errors="replace").strip()
                                        or apply_proc.stderr.decode("utf-8", errors="replace").strip()
                                    )
                                    event_q.put((
                                        "delta",
                                        branch_idx,
                                        branch_stage.name,
                                        StreamDelta(
                                            reasoning=(
                                                f"\n⚠ [{branch_stage.name}] Could not auto-apply "
                                                f"parallel worktree patch: {err_msg}\n"
                                            )
                                        ),
                                    ))

                event_q.put((
                    "done",
                    branch_idx,
                    branch_stage.name,
                    branch_succeeded,
                    "".join(branch_content_chunks).strip(),
                    branch_usage,
                    last_err,
                ))
            finally:
                if locked_non_git:
                    write_lock.release()
                if temp_wt is not None:
                    subprocess.run(
                        ["git", "worktree", "remove", "--force", str(temp_wt)],
                        cwd=str(cwd),
                        capture_output=True,
                        check=False,
                    )
                    if temp_wt.exists():
                        shutil.rmtree(temp_wt, ignore_errors=True)

        threads: list[threading.Thread] = []
        for b_idx, b_stage in enumerate(branches):
            t = threading.Thread(target=_worker, args=(b_idx, b_stage), daemon=True)
            t.start()
            threads.append(t)

        remaining = len(branches)
        active_speaker: str | None = None
        branch_outputs: dict[int, tuple[str, str]] = {}
        branch_errors: list[str] = []
        merged_usage: dict[str, int] = {}

        while remaining > 0:
            if cancel_event is not None and cancel_event.is_set():
                break
            try:
                item = event_q.get(timeout=0.25)
            except queue.Empty:
                if not any(t.is_alive() for t in threads):
                    break
                continue

            kind = item[0]
            if kind == "delta":
                _, _, b_name, delta = item
                if delta.reasoning:
                    prefix = ""
                    if active_speaker != b_name:
                        active_speaker = b_name
                        prefix = f"\n[{b_name}] "
                    yield StreamDelta(reasoning=f"{prefix}{delta.reasoning}")
                if delta.is_error:
                    yield delta
            elif kind == "done":
                _, b_idx, b_name, ok, text, usage, err_msg = item
                remaining -= 1
                _add_usage(merged_usage, usage)
                if ok:
                    branch_outputs[b_idx] = (b_name, text)
                else:
                    branch_errors.append(f"{b_name}: {err_msg or 'failed'}")

        for t in threads:
            t.join(timeout=2.0)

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
                + "; ".join(branch_errors)
            )
            return

        if is_final_stage and combined_text:
            yield StreamDelta(content=combined_text)

        result_box["succeeded"] = True
        result_box["output"] = combined_text
        result_box["usage"] = merged_usage or None
        if branch_errors:
            yield StreamDelta(
                reasoning="\n⚠ Partial branch failures: " + "; ".join(branch_errors) + "\n"
            )

    def _run_pipeline(
        self,
        stages: list[StageConfig],
        messages: list[dict[str, Any]],
        session_id: str,
        cwd: Path,
        cancel_event: threading.Event | None,
    ) -> Iterator[StreamDelta]:
        if not stages:
            yield StreamDelta(is_error=True, error_text="Pipeline has no configured stages.")
            return

        messages, routing_override = _parse_routing_override(messages)
        first_non_gate_idx = next((i for i, s in enumerate(stages) if s.mode != "gate"), 0)

        total_stages = len(stages)
        total_usage: dict[str, int] = {}
        plan_path: Path | None = None
        plan_text = ""
        exec_summary = ""
        last_reverted_paths: list[str] = []

        for idx, stage in enumerate(stages):
            if cancel_event is not None and cancel_event.is_set():
                return

            stage_num = idx + 1
            is_final_stage = idx == total_stages - 1

            if stage.mode == "gate" and routing_override == "force_tree" and not is_final_stage:
                yield StreamDelta(
                    reasoning="\n⚡ Prefix bypass → skipping Front-Door Q&A straight to Planner...\n"
                )
                continue

            if len(stage.branches) > 1:
                branch_result: dict[str, Any] = {}
                yield from self._run_parallel_branches(
                    stage,
                    stage_num,
                    total_stages,
                    is_final_stage,
                    messages,
                    session_id,
                    cwd,
                    plan_path,
                    plan_text,
                    exec_summary,
                    last_reverted_paths,
                    cancel_event,
                    branch_result,
                    include_context=(idx == first_non_gate_idx),
                )
                if cancel_event is not None and cancel_event.is_set():
                    return
                if not branch_result.get("succeeded"):
                    yield StreamDelta(
                        is_error=True,
                        error_text=str(
                            branch_result.get("error")
                            or f"Parallel stage '{stage.name}' failed."
                        ),
                    )
                    return

                _add_usage(total_usage, branch_result.get("usage"))
                stage_output = str(branch_result.get("output") or "").strip()
                if stage.mode == "plan":
                    plan_text = stage_output
                    safe_slug = _safe_session_slug(session_id)
                    plans_dir = cwd / ".harness_tree" / "plans"
                    plans_dir.mkdir(parents=True, exist_ok=True)
                    _ensure_git_exclude(cwd, ".harness_tree/")
                    plan_path = plans_dir / f"{safe_slug}.md"
                    try:
                        plan_path.write_text(plan_text + "\n", encoding="utf-8")
                    except OSError as exc:
                        yield StreamDelta(
                            reasoning=f"\n⚠ Could not write plan file {plan_path}: {exc}\n"
                        )
                    if QUESTION_MARKER in plan_text:
                        question_text = _extract_user_question(plan_text)
                        yield StreamDelta(
                            content=question_text,
                            usage=total_usage or None,
                        )
                        return
                elif stage.mode == "exec":
                    exec_summary = stage_output
                    last_reverted_paths = enforce_forbidden_paths(cwd, self.cfg.forbidden_prefixes)
                    if last_reverted_paths:
                        yield StreamDelta(
                            reasoning=(
                                "\n🛡 Reverted forbidden path(s) after parallel Executor: "
                                + ", ".join(last_reverted_paths)
                                + "\n"
                            )
                        )
                elif stage.mode == "review":
                    reverted = enforce_forbidden_paths(cwd, self.cfg.forbidden_prefixes)
                    if reverted:
                        notice = (
                            "\n🛡 Reverted forbidden path(s) after parallel Reviewer: "
                            + ", ".join(reverted)
                            + "\n"
                        )
                        yield StreamDelta(reasoning=notice, content=f"\n{notice.strip()}\n")
                continue

            candidates = self._stage_candidates(stage)
            stage_succeeded = False
            stage_content_chunks: list[str] = []
            stage_usage: dict[str, Any] | None = None
            active_provider = stage.provider
            captured_session_id = ""

            for cand_idx, cand in enumerate(candidates):
                has_more_fallbacks = cand_idx + 1 < len(candidates)
                next_cand = candidates[cand_idx + 1] if has_more_fallbacks else None

                if not self._cli_available(cand.provider):
                    if next_cand is not None:
                        yield StreamDelta(
                            reasoning=(
                                f"\n⚠ [{cand.provider}] CLI binary "
                                f"'{self.cfg.cli_command_for(cand.provider)}' not found "
                                f"→ falling back to {next_cand.provider} / {next_cand.model}...\n"
                            )
                        )
                        continue
                    yield StreamDelta(
                        is_error=True,
                        error_text=(
                            f"CLI binary '{self.cfg.cli_command_for(cand.provider)}' for "
                            f"provider '{cand.provider}' not found in PATH."
                        ),
                    )
                    return

                session_key = _provider_session_key(cand.provider, cand.mode)
                resume_id = self.sessions.get_provider_session(session_id, session_key)
                include_context = (
                    (not bool(resume_id))
                    if cand.mode == "gate"
                    else (idx == first_non_gate_idx)
                )
                user_prompt = _extract_user_prompt(
                    messages,
                    include_context=include_context,
                )
                if not user_prompt:
                    yield StreamDelta(is_error=True, error_text="Empty prompt in request messages.")
                    return

                fresh_stage_prompt: str | None = None
                if cand.mode == "gate":
                    stage_prompt = _build_gate_prompt(
                        user_prompt,
                        force_qa=(routing_override == "force_qa"),
                    )
                    if resume_id:
                        fresh_stage_prompt = _build_gate_prompt(
                            _extract_user_prompt(messages, include_context=True),
                            force_qa=(routing_override == "force_qa"),
                        )
                elif cand.mode == "plan":
                    stage_prompt = _build_planner_prompt(
                        user_prompt,
                        self.cfg.forbidden_prefixes,
                    )
                elif cand.mode == "review":
                    git_snapshot = _git_change_snapshot(cwd)
                    stage_prompt = _build_reviewer_prompt(
                        user_prompt,
                        plan_path,
                        plan_text,
                        exec_summary,
                        git_snapshot,
                        self.cfg.test_commands,
                        self.cfg.forbidden_prefixes,
                        last_reverted_paths,
                    )
                else:
                    stage_prompt = _build_executor_prompt(
                        user_prompt,
                        plan_path,
                        plan_text,
                        self.cfg.forbidden_prefixes,
                    )

                yield StreamDelta(
                    reasoning=_format_stage_header(stage_num, total_stages, cand)
                )

                emitted_meaningful_output = False
                stage_content_chunks = []
                stage_usage = None
                captured_session_id = ""
                active_provider = cand.provider
                run_meta: dict[str, Any] = {}

                try:
                    for delta in stream_stage(
                        self.cfg,
                        self.pool,
                        cand,
                        stage_prompt,
                        cwd,
                        resume_id=resume_id,
                        cancel_event=cancel_event,
                        preferred_slot_id=self.sessions.get_provider_session(
                            session_id, session_key + "@slot"
                        ),
                        fresh_prompt=fresh_stage_prompt if fresh_stage_prompt is not None else stage_prompt,
                        meta=run_meta,
                    ):
                        if delta.session_id:
                            captured_session_id = delta.session_id
                        if delta.usage:
                            stage_usage = delta.usage

                        if delta.reasoning:
                            emitted_meaningful_output = True
                            yield StreamDelta(reasoning=delta.reasoning)

                        if delta.content:
                            emitted_meaningful_output = True
                            stage_content_chunks.append(delta.content)
                            if is_final_stage and cand.mode != "gate":
                                yield StreamDelta(content=delta.content)
                            else:
                                yield StreamDelta(reasoning=delta.content)

                        if delta.is_error:
                            yield delta

                    stage_succeeded = True
                    break

                except (FileNotFoundError, QuotaLimitError, StageExecutionError) as exc:
                    can_fallback = next_cand is not None and (
                        isinstance(exc, (FileNotFoundError, QuotaLimitError))
                        or not emitted_meaningful_output
                    )
                    if can_fallback and next_cand is not None:
                        yield StreamDelta(
                            reasoning=(
                                f"\n⚠ [{cand.provider}] Stage '{cand.name}' failed ({exc}) "
                                f"→ falling back to {next_cand.provider} / {next_cand.model}...\n"
                            )
                        )
                        continue
                    yield StreamDelta(is_error=True, error_text=str(exc))
                    return
                except ValueError as exc:
                    yield StreamDelta(is_error=True, error_text=str(exc))
                    return

            if not stage_succeeded:
                yield StreamDelta(
                    is_error=True,
                    error_text=f"Stage '{stage.name}' failed on all configured providers.",
                )
                return

            if cancel_event is not None and cancel_event.is_set():
                return

            if captured_session_id:
                active_session_key = _provider_session_key(active_provider, stage.mode)
                self.sessions.set_provider_session(session_id, active_session_key, captured_session_id)
                if run_meta.get("slot_id"):
                    self.sessions.set_provider_session(
                        session_id, active_session_key + "@slot", run_meta["slot_id"]
                    )

            _add_usage(total_usage, stage_usage)
            stage_output = "".join(stage_content_chunks).strip()

            if stage.mode == "gate":
                if routing_override != "force_qa" and FORWARD_MARKER in stage_output and not is_final_stage:
                    yield StreamDelta(
                        reasoning="\n↳ Dev task → forwarding verbatim to Planner...\n"
                    )
                    continue
                clean_output = stage_output.replace(FORWARD_MARKER, "").strip()
                yield StreamDelta(
                    content=clean_output,
                    usage=total_usage or None,
                )
                return

            if stage.mode == "plan":
                plan_text = stage_output
                safe_slug = _safe_session_slug(session_id)
                plans_dir = cwd / ".harness_tree" / "plans"
                plans_dir.mkdir(parents=True, exist_ok=True)
                _ensure_git_exclude(cwd, ".harness_tree/")
                plan_path = plans_dir / f"{safe_slug}.md"
                try:
                    plan_path.write_text(plan_text + "\n", encoding="utf-8")
                except OSError as exc:
                    yield StreamDelta(
                        reasoning=f"\n⚠ Could not write plan file {plan_path}: {exc}\n"
                    )

                if QUESTION_MARKER in plan_text:
                    question_text = _extract_user_question(plan_text)
                    yield StreamDelta(
                        content=question_text,
                        usage=total_usage or None,
                    )
                    return

            elif stage.mode == "exec":
                exec_summary = stage_output
                last_reverted_paths = enforce_forbidden_paths(cwd, self.cfg.forbidden_prefixes)
                if last_reverted_paths:
                    yield StreamDelta(
                        reasoning=(
                            "\n🛡 Reverted forbidden path(s) after Executor: "
                            + ", ".join(last_reverted_paths)
                            + "\n"
                        )
                    )

            elif stage.mode == "review":
                reverted = enforce_forbidden_paths(cwd, self.cfg.forbidden_prefixes)
                if reverted:
                    notice = (
                        "\n🛡 Reverted forbidden path(s) after Reviewer: "
                        + ", ".join(reverted)
                        + "\n"
                    )
                    yield StreamDelta(reasoning=notice, content=f"\n{notice.strip()}\n")

        if total_usage:
            yield StreamDelta(usage=total_usage)

    def run_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        session_id: str = "",
        cancel_event: threading.Event | None = None,
    ) -> Iterator[StreamDelta]:
        """Run either a single native CLI model or a multi-stage pipeline and stream deltas."""
        active_session_id = session_id.strip() or f"sess-{uuid.uuid4().hex[:12]}"
        cwd, worktree_note = self._resolve_cwd(active_session_id)
        if worktree_note:
            yield StreamDelta(reasoning=worktree_note)

        if model in self.cfg.single_models:
            yield from self._run_single_model(
                self.cfg.single_models[model],
                messages,
                active_session_id,
                cwd,
                cancel_event,
            )
            return

        if model in self.cfg.pipelines:
            yield from self._run_pipeline(
                self.cfg.pipelines[model],
                messages,
                active_session_id,
                cwd,
                cancel_event,
            )
            return

        available = sorted(list(self.cfg.pipelines.keys()) + list(self.cfg.single_models.keys()))
        yield StreamDelta(
            is_error=True,
            error_text=(
                f"Unknown model {model!r}. Available models: {', '.join(available)}"
            ),
        )
