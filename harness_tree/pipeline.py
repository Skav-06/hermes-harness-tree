"""Multi-stage Agent Tree orchestration and session state management."""

from __future__ import annotations

import hashlib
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
from collections.abc import Generator, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import fanout, landing
from .accounts import AccountPool
from .config import HarnessConfig, StageConfig
from .projectors import QuotaLimitError, StreamDelta
from .runner import StageExecutionError, _matches_forbidden_prefix, enforce_forbidden_paths, stream_stage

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
_BRANCH_WORKTREE_MIN_AGE_S = 6 * 3600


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


def _stderr_tail(proc: subprocess.CompletedProcess[bytes]) -> str:
    text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return " / ".join(lines[-3:])


def _apply_patch_bytes(cwd: Path, patch: bytes, *, three_way: bool) -> subprocess.CompletedProcess[bytes]:
    args = ["git", "apply", "--whitespace=nowarn"]
    if three_way:
        args.insert(2, "--3way")
    try:
        return subprocess.run(args, cwd=str(cwd), input=patch, capture_output=True, check=False)
    except (FileNotFoundError, NotADirectoryError) as exc:
        return subprocess.CompletedProcess(args, 127, b"", str(exc).encode("utf-8"))


def _branch_file_patch(temp_wt: Path, since: list[str], path: str) -> bytes:
    """One file's part of a branch patch (binary-safe, no rename detection)."""
    try:
        proc = subprocess.run(
            ["git", "diff", "--cached", "--binary", "--no-renames", *since, "--", f":(literal){path}"],
            cwd=str(temp_wt),
            capture_output=True,
            check=False,
        )
    except (FileNotFoundError, NotADirectoryError):
        return b""
    return proc.stdout or b""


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

    Returns ``conflicted`` (files merged with conflict markers), ``failed`` (files not applied
    at all), ``error`` (git's own words) and ``conflict_digests`` (content right after the merge,
    so a later check can tell whether anyone resolved the conflict).
    """
    before = set(landing.unmerged_paths(cwd))
    if stage_first:
        # Stage everything except files still in conflict (staging would mark them resolved).
        keep = [f":(exclude,literal){path}" for path in sorted(before)]
        landing.run_git(cwd, "add", "-A", "--", ".", *keep)
    info: dict[str, Any] = {"conflicted": [], "failed": [], "error": "", "conflict_digests": {}}
    whole = _apply_patch_bytes(cwd, patch_bytes, three_way=True)
    if whole.returncode == 0:
        return info
    conflicted = sorted(set(landing.unmerged_paths(cwd)) - before)
    failed: list[str] = []
    if conflicted:
        # `--3way` applied the patch and left conflict markers where both sides edited the same
        # lines; a plain re-apply would only fail on the files it already applied.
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
                conflicted.append(path)
                continue
            plain = _apply_patch_bytes(cwd, file_patch, three_way=False)
            if plain.returncode == 0:
                continue
            failed.append(path)
            errors.append(_stderr_tail(plain) or _stderr_tail(three))
        error = " / ".join(err for err in errors if err) or _stderr_tail(whole)
    info["conflicted"] = conflicted
    info["failed"] = failed
    info["error"] = error[:600]
    info["conflict_digests"] = {path: landing.file_digest(cwd / path) for path in conflicted}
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


def _provider_session_key(provider: str, mode: str) -> str:
    """Isolate gate/plan/review CLI sessions from exec so sandboxes and efforts never bleed."""
    norm_mode = (mode or "exec").strip().lower()
    if norm_mode == "exec":
        return provider
    return f"{provider}:{norm_mode}"


def _build_gate_prompt(user_prompt: str, *, force_qa: bool = False, image_root: Path | str = "/workspace/v3") -> str:
    fmt_rule = (
        "Formatting: Write file and code references in plain backticks (e.g. `cdp.py`), "
        f"NEVER as markdown file:// links. Only use `![alt]({image_root}/path.png)` when displaying an image."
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

    if test_commands:
        lines.append("")
        lines.append("Configured Test / Verification Commands (run and verify):")
        for cmd in test_commands:
            lines.append(f"- `{cmd}`")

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
        # One writing turn per chat: held from entering the chat worktree until the turn ends.
        self._writer_locks: dict[str, threading.Lock] = {}
        # Serializes repo-level git admin (worktree add/remove, branch -D) across chats.
        self._git_admin_lock = threading.Lock()
        self._stash_watch = landing.StashWatch()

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
        if status == "landed":
            # fork..head is on the base branch now; later diffs must start after it.
            fields["fork_sha"] = head
        self.sessions.update(session_id, **fields)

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
            if record.get("last_land_status") == "landed":
                yield from self._refresh_landed_worktree(turn, record)
            yield from self._requeue_committed(turn)
            turn.fork_sha = self.sessions.get(turn.session_id).get("fork_sha", "")
            self._enter_worktree(turn, worktree)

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
        with self._keyed_lock(self._prep_locks, turn.session_id):
            record = self.sessions.get(turn.session_id)
            existing = self._record_worktree(record)
            if existing is not None:
                turn.branch = record.get("branch") or turn.branch
                turn.base_branch = record.get("base_branch") or landing.resolve_base_branch(
                    turn.main_dir, self.cfg.base_branch
                )
                turn.fork_sha = record.get("fork_sha", "")
                self._enter_worktree(turn, existing)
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
            self.sessions.update(
                turn.session_id,
                worktree=str(turn.worktree_path),
                branch=turn.branch,
                base_branch=base,
                fork_sha=fork_sha,
                head_sha="",
                last_land_status="",
                land_intent="",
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
                return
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
        markers = landing.conflict_marker_paths(worktree)
        if markers:
            problems.append("conflict markers left in " + ", ".join(markers[:8]))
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
        on_branch = landing.current_branch(worktree)
        if on_branch != turn.branch:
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

        dirty = landing.dirty_paths(worktree)
        head_now = landing.rev_parse(worktree, "HEAD")
        if not dirty and head_now == turn.turn_start_sha:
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
            return  # changes cancelled out

        mode = self._land_mode()
        self.sessions.update(
            turn.session_id,
            head_sha=head_sha,
            verdict=verdict,
            last_land_status="committed",
            land_intent=mode if mode != "off" else "",
        )
        turn.turn_start_sha = head_sha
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
        text = landing.land_outcome_text(
            result,
            base=turn.base_branch,
            branch=turn.branch,
            verdict=verdict,
        )
        yield StreamDelta(content=f"\n\n{text}\n")

    def _run_isolated_turn(
        self,
        model: str,
        messages: list[dict[str, Any]],
        session_id: str,
        cancel_event: threading.Event | None,
    ) -> Iterator[StreamDelta]:
        turn = self._open_turn(session_id)
        try:
            yield from self._prepare_turn(turn)

            if model in self.cfg.single_models:
                stage = self.cfg.single_models[model]
                writes = _stage_writes(stage)
                if writes and not (yield from self._ensure_turn_worktree(turn, cancel_event)):
                    return
                had_error = False
                for delta in self._run_single_model(stage, messages, session_id, turn.cwd, cancel_event):
                    had_error = had_error or delta.is_error
                    yield delta
                if writes and not had_error:
                    turn.wrote = True
                    turn.completed = True
            else:
                yield from self._run_pipeline(
                    self.cfg.pipelines[model],
                    messages,
                    session_id,
                    turn.cwd,
                    cancel_event,
                    turn=turn,
                )

            if cancel_event is not None and cancel_event.is_set():
                return
            if turn.completed and turn.wrote and turn.in_worktree:
                yield from self._commit_and_land(turn, model, messages, cancel_event)
        finally:
            self._close_turn(turn)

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
        review_base: str = "",
        image_root: Path | None = None,
    ) -> str:
        shown_root = image_root or cwd
        if cand.mode == "gate":
            return _build_gate_prompt(user_prompt, force_qa=force_qa, image_root=shown_root)
        if cand.mode == "plan":
            return _build_planner_prompt(
                user_prompt,
                self.cfg.forbidden_prefixes,
            )
        if cand.mode == "review":
            git_snapshot = _git_change_snapshot(cwd, since=review_base)
            return _build_reviewer_prompt(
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
        return _build_executor_prompt(
            user_prompt,
            plan_path,
            plan_text,
            self.cfg.forbidden_prefixes,
            harness_commits=self._isolation_active(),
        )

    def _branch_worktree_root(self) -> Path:
        """Where temporary parallel-branch worktrees go.

        Under worktree isolation they sit next to the chat worktrees (``<worktree_root>/.branches``)
        so the path is the same on the host and in the container; otherwise in the state dir.
        """
        if self._isolation_active():
            return self.cfg.resolved_worktree_root / ".branches"
        return self.cfg.state_dir / "branch_worktrees"

    def _sweep_stale_branch_worktrees(self, wt_root: Path, repo: Path) -> None:
        """Remove temporary branch worktrees left behind by a crashed run (older than any turn)."""
        if not wt_root.is_dir():
            return
        max_age = max(float(_BRANCH_WORKTREE_MIN_AGE_S), 2.0 * float(self.cfg.turn_timeout_s or 0))
        cutoff = time.time() - max_age
        try:
            entries = list(wt_root.iterdir())
        except OSError:
            return
        for entry in entries:
            try:
                if not entry.is_dir() or entry.stat().st_mtime > cutoff:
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
        branch_preambles: list[str] | None = None,
        review_base: str = "",
    ) -> Iterator[StreamDelta]:
        """Run a stage's branches concurrently and stream tagged live deltas.

        Writing branches in a git repo each get a temporary detached worktree that starts
        from the current state of ``cwd`` (uncommitted and untracked changes included);
        their patches are merged back into ``cwd`` with ``git apply --3way`` as they finish
        (file by file when the whole patch cannot be applied; a patch that does not fully merge
        is saved under ``.harness_tree/fanout/``). ``branch_preambles`` replaces the default
        per-branch scope line (used by fan-out).
        """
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
        wt_root = self._branch_worktree_root()
        # Under isolation the chat worktree's index is the harness's own: staging it before each
        # merge keeps `git apply --3way` from refusing files with uncommitted edits.
        stage_before_merge = self._isolation_active() and cwd != self.cfg.workspace_dir
        base_ref = "HEAD"
        if is_git_repo and any(_stage_writes(branch) for branch in branches):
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

        def _worker(branch_idx: int, branch_stage: StageConfig) -> None:
            branch_cwd = cwd
            temp_wt: Path | None = None
            needs_write = branch_stage.mode not in {"plan", "gate"} and branch_stage.sandbox != "read-only"
            locked_non_git = False
            changed_files: list[str] = []
            apply_error = ""
            merge_info: dict[str, Any] = {}
            temp_start = ""

            try:
                if needs_write and is_git_repo:
                    wt_dir = wt_root / f"{safe_slug}_{stage_num}_{branch_idx}_{uuid.uuid4().hex[:6]}"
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
                        event_q.put((
                            "delta",
                            branch_idx,
                            branch_stage.name,
                            StreamDelta(
                                reasoning=(
                                    f"\n⚠ [{branch_stage.name}] No temporary worktree "
                                    f"({landing.git_error(wt_proc)}); running in place, "
                                    "one writing branch at a time\n"
                                )
                            ),
                        ))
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
                        review_base=review_base,
                        image_root=cwd,
                    )
                    if branch_preambles and branch_idx < len(branch_preambles):
                        preamble = branch_preambles[branch_idx]
                    else:
                        preamble = (
                            f"You are parallel branch '{branch_stage.name}' in stage '{stage.name}'. "
                            "Focus strictly on this branch's scope."
                        )
                    branch_prompt = preamble + "\n\n" + stage_prompt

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
                    # Diff against the branch's start commit, so commits an agent made in
                    # its temporary worktree are part of the patch too. No rename detection:
                    # every file is its own add/delete/modify, so files can be applied one by one.
                    since = [temp_start] if temp_start else []
                    names_proc = landing.run_git(
                        temp_wt, "diff", "--cached", "--name-only", "-z", "--no-renames", *since
                    )
                    changed_files = [name for name in names_proc.stdout.split("\0") if name]
                    diff_proc = subprocess.run(
                        ["git", "diff", "--cached", "--binary", "--no-renames", *since],
                        cwd=str(temp_wt),
                        capture_output=True,
                        check=False,
                    )
                    patch_bytes = diff_proc.stdout or b""
                    cancelled = cancel_event is not None and cancel_event.is_set()
                    if patch_bytes.strip() and cancelled:
                        # A killed Executor's half-done edits are never merged; keep them on disk.
                        saved = _save_branch_patch(cwd, safe_slug, stage_num, branch_stage.name, patch_bytes)
                        event_q.put((
                            "delta",
                            branch_idx,
                            branch_stage.name,
                            StreamDelta(
                                reasoning=(
                                    f"\n⚠ [{branch_stage.name}] cancelled: partial edits not merged"
                                    + (f" (patch saved at {saved})" if saved else "")
                                    + "\n"
                                )
                            ),
                        ))
                    elif patch_bytes.strip():
                        with write_lock:
                            merge_info = _merge_branch_patch(
                                cwd,
                                temp_wt,
                                since,
                                patch_bytes,
                                changed_files,
                                stage_first=stage_before_merge,
                            )
                        if merge_info.get("conflicted") or merge_info.get("failed"):
                            saved = _save_branch_patch(cwd, safe_slug, stage_num, branch_stage.name, patch_bytes)
                            merge_info["saved"] = str(saved or "")
                            notes: list[str] = []
                            if merge_info.get("conflicted"):
                                notes.append(
                                    "conflict markers in " + ", ".join(merge_info["conflicted"])
                                    + " (merged with another branch's edits; resolve them, unresolved "
                                    "conflicts block landing)"
                                )
                            if merge_info.get("failed"):
                                notes.append(
                                    "NOT applied: " + ", ".join(merge_info["failed"])
                                    + " (that work is missing from the worktree; this turn will not auto-land)"
                                )
                            if saved:
                                notes.append(f"full patch saved at {saved}")
                            if merge_info.get("error"):
                                notes.append(f"git: {merge_info['error']}")
                            apply_error = "; ".join(notes)
                            event_q.put((
                                "delta",
                                branch_idx,
                                branch_stage.name,
                                StreamDelta(
                                    reasoning=(
                                        f"\n⚠ [{branch_stage.name}] Parallel worktree patch did not merge "
                                        f"cleanly: {apply_error}\n"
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
                    changed_files,
                    apply_error,
                    merge_info,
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
        branch_changed: dict[int, tuple[str, list[str]]] = {}
        apply_errors: list[str] = []
        merge_failed: list[str] = []
        merge_conflicts: dict[str, str] = {}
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
                _, b_idx, b_name, ok, text, usage, err_msg, changed, apply_err, merge_info = item
                remaining -= 1
                _add_usage(merged_usage, usage)
                if ok:
                    branch_outputs[b_idx] = (b_name, text)
                    branch_changed[b_idx] = (b_name, list(changed or []))
                    if apply_err:
                        apply_errors.append(f"{b_name}: {apply_err}")
                    merge_conflicts.update(merge_info.get("conflict_digests") or {})
                    if merge_info.get("failed"):
                        saved = merge_info.get("saved") or ""
                        merge_failed.append(
                            f"{b_name}: " + ", ".join(merge_info["failed"])
                            + (f", patch at {saved}" if saved else "")
                        )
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
        result_box["branch_texts"] = [branch_outputs[b_idx][1] for b_idx in sorted(branch_outputs)]
        result_box["branch_errors"] = list(branch_errors)
        result_box["branch_changed_files"] = {
            branch_changed[b_idx][0]: branch_changed[b_idx][1] for b_idx in sorted(branch_changed)
        }
        result_box["apply_errors"] = list(apply_errors)
        result_box["merge_failed"] = list(merge_failed)
        result_box["merge_conflicts"] = dict(merge_conflicts)
        result_box["usage"] = merged_usage or None
        if branch_errors:
            yield StreamDelta(
                reasoning="\n⚠ Partial branch failures: " + "; ".join(branch_errors) + "\n"
            )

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
            if turn.review_line is not None:
                turn.review_line = ""

    def _run_pipeline(
        self,
        stages: list[StageConfig],
        messages: list[dict[str, Any]],
        session_id: str,
        cwd: Path,
        cancel_event: threading.Event | None,
        *,
        turn: _ChatTurn | None = None,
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
        fanout_offer = False  # the Planner just ran with the harness-packages instructions

        for idx, stage in enumerate(stages):
            if cancel_event is not None and cancel_event.is_set():
                return

            stage_num = idx + 1
            is_final_stage = idx == total_stages - 1
            fanout_check = fanout_offer and stage.mode == "exec"
            fanout_offer = False

            if stage.mode == "gate" and routing_override == "force_tree" and not is_final_stage:
                yield StreamDelta(
                    reasoning="\n⚡ Prefix bypass → skipping Front-Door Q&A straight to Planner...\n"
                )
                continue

            if turn is not None and stage.mode != "gate":
                # Read-only gates may run in the shared checkout; everything past the
                # gate (plan files, edits, reviews) runs in the chat's own worktree.
                if not (yield from self._ensure_turn_worktree(turn, cancel_event)):
                    return
                cwd = turn.cwd
            review_base = self._review_base(turn)

            fanout_pkgs: list[fanout.WorkPackage] = []
            branch_preambles: list[str] | None = None
            if fanout_check:
                fanout_pkgs, fanout_err = fanout.plan_packages(
                    plan_text, cwd, self.cfg.exec_fanout_max
                )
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
                    yield StreamDelta(
                        reasoning=f"\n⇉ Fan-out rejected: {fanout_err} → single Executor\n"
                    )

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
                    branch_preambles=branch_preambles,
                    review_base=review_base,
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
                if turn is not None:
                    turn.merge_conflicts.update(branch_result.get("merge_conflicts") or {})
                    for failure in branch_result.get("merge_failed") or []:
                        turn.land_blockers.append(f"a parallel branch's patch was not fully applied ({failure})")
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
                    if fanout_pkgs:
                        exec_summary = yield from self._fanout_exec_summary(
                            fanout_pkgs, branch_result, stage_output
                        )
                    elif branch_result.get("apply_errors"):
                        exec_summary = (
                            "⚠ Patches that did NOT merge cleanly (look for conflict markers or missing changes): "
                            + "; ".join(branch_result["apply_errors"])
                            + ("\n\n" + stage_output if stage_output else "")
                        )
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
                if turn is not None:
                    self._note_stage_for_landing(
                        turn,
                        stage,
                        branch_texts=list(branch_result.get("branch_texts") or []),
                        branch_errors=list(branch_result.get("branch_errors") or []),
                    )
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
                        image_root=cwd,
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
                        fanout_max=(
                            self.cfg.exec_fanout_max if self._fanout_offered(stages, idx) else 0
                        ),
                    )
                elif cand.mode == "review":
                    git_snapshot = _git_change_snapshot(cwd, since=review_base)
                    stage_prompt = _build_reviewer_prompt(
                        user_prompt,
                        plan_path,
                        plan_text,
                        exec_summary,
                        git_snapshot,
                        self.cfg.test_commands,
                        self.cfg.forbidden_prefixes,
                        last_reverted_paths,
                        harness_commits=turn is not None,
                        image_root=cwd,
                    )
                else:
                    stage_prompt = _build_executor_prompt(
                        user_prompt,
                        plan_path,
                        plan_text,
                        self.cfg.forbidden_prefixes,
                        harness_commits=turn is not None,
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
                fanout_offer = self._fanout_offered(stages, idx)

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

            if turn is not None:
                self._note_stage_for_landing(turn, stage, branch_texts=[stage_output])

        if turn is not None:
            turn.completed = True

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
        if self._isolation_active() and (
            model in self.cfg.single_models or model in self.cfg.pipelines
        ):
            yield from self._run_isolated_turn(model, messages, active_session_id, cancel_event)
            return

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
