"""Typed stage failures: what went wrong with a CLI run, and what the caller may do next.

Every failure the runner raises is a :class:`StageFailure` (``QuotaLimitError`` and
``StageExecutionError`` both derive from it) and carries a ``kind`` from :data:`KINDS`.
The pipeline can act on the kind instead of parsing messages:

* ``retry_same_provider``: another account of the same provider could succeed
  (``stream_stage`` already tried every eligible account before raising).
* ``fallback_ok``: running the stage's next fallback provider is useful and safe.
* ``summary()``: one clear line for the user ("Planner (codex/gpt-6.3-astra) failed: ...").
"""

from __future__ import annotations

import re
from typing import Any

# --------------------------------------------------------------------------- kinds

AUTH = "auth"
QUOTA = "quota"
RATE = "rate"
OVERLOAD = "overload"
RESUME_MISS = "resume_miss"
SANDBOX = "sandbox"
TIMEOUT = "timeout"
STALL = "stall"
EMPTY_OUTPUT = "empty_output"
CRASH = "crash"
SPAWN = "spawn"
CLI_MISSING = "cli_missing"
READONLY_VIOLATION = "readonly_violation"
NO_ACCOUNTS = "no_accounts"
CANCELLED = "cancelled"

KINDS: frozenset[str] = frozenset(
    {
        AUTH,
        QUOTA,
        RATE,
        OVERLOAD,
        RESUME_MISS,
        SANDBOX,
        TIMEOUT,
        STALL,
        EMPTY_OUTPUT,
        CRASH,
        SPAWN,
        CLI_MISSING,
        READONLY_VIOLATION,
        NO_ACCOUNTS,
        CANCELLED,
    }
)

# Kinds that come from the account (another slot of the same provider may work).
ACCOUNT_KINDS: frozenset[str] = frozenset({AUTH, QUOTA, RATE, OVERLOAD, NO_ACCOUNTS})

_KIND_LABELS: dict[str, str] = {
    AUTH: "login/auth error",
    QUOTA: "quota used up",
    RATE: "rate limited",
    OVERLOAD: "provider overloaded",
    RESUME_MISS: "previous session not found",
    SANDBOX: "command sandbox could not start",
    TIMEOUT: "timed out",
    STALL: "stalled (no output)",
    EMPTY_OUTPUT: "returned no answer",
    CRASH: "CLI failed",
    SPAWN: "CLI could not start",
    CLI_MISSING: "CLI not installed",
    READONLY_VIOLATION: "changed files in a read-only stage (reverted)",
    NO_ACCOUNTS: "no usable account",
    CANCELLED: "cancelled",
}


def kind_label(kind: str) -> str:
    return _KIND_LABELS.get(kind, kind or "failed")


# --------------------------------------------------------------------------- exception


class StageFailure(RuntimeError):
    """Base class of every typed CLI stage failure."""

    default_kind: str = CRASH

    def __init__(
        self,
        message: str = "",
        *,
        kind: str = "",
        provider: str = "",
        model: str = "",
        stage_name: str = "",
        slot_id: str = "",
        returncode: int | None = None,
        emitted_output: bool = False,
        timed_out: bool = False,
        detail: str = "",
        attempts: int = 0,
        retry_same_provider: bool | None = None,
        fallback_ok: bool | None = None,
    ) -> None:
        super().__init__(message)
        if not kind and timed_out:
            kind = TIMEOUT
        self.kind = kind if kind in KINDS else self.default_kind
        self.provider = provider
        self.model = model
        self.stage_name = stage_name
        self.slot_id = slot_id
        self.returncode = returncode
        self.emitted_output = emitted_output
        self.timed_out = timed_out or self.kind in {TIMEOUT, STALL}
        self.detail = detail or message
        self.attempts = attempts
        self._retry_same = retry_same_provider
        self._fallback_ok = fallback_ok

    @property
    def retry_same_provider(self) -> bool:
        if self._retry_same is not None:
            return self._retry_same
        return self.kind in ACCOUNT_KINDS

    @property
    def fallback_ok(self) -> bool:
        if self._fallback_ok is not None:
            return self._fallback_ok
        return self.kind != CANCELLED

    def summary(self, stage_name: str = "") -> str:
        """One line: ``<Stage> (<provider>/<model>) failed: <label>: <detail>``."""
        name = stage_name or self.stage_name or "Stage"
        who = "/".join(part for part in (self.provider, self.model) if part)
        head = f"{name} ({who})" if who else name
        detail = one_line(self.detail, 220)
        label = kind_label(self.kind)
        if detail and detail.lower() != label.lower():
            return f"{head} failed: {label}: {detail}"
        return f"{head} failed: {label}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "provider": self.provider,
            "model": self.model,
            "stage": self.stage_name,
            "slot_id": self.slot_id,
            "returncode": self.returncode,
            "emitted_output": self.emitted_output,
            "attempts": self.attempts,
            "retry_same_provider": self.retry_same_provider,
            "fallback_ok": self.fallback_ok,
            "detail": one_line(self.detail, 500),
        }


def failure_kind_of(exc: BaseException) -> str:
    """Map any exception a stage can raise to a failure kind."""
    kind = getattr(exc, "kind", "")
    if isinstance(kind, str) and kind in KINDS:
        return kind
    if isinstance(exc, FileNotFoundError):
        return CLI_MISSING
    if isinstance(exc, TimeoutError):
        return TIMEOUT
    if isinstance(exc, OSError):
        return SPAWN
    return CRASH


def should_fallback(exc: BaseException) -> bool:
    """True when the stage's next fallback provider should run after ``exc``."""
    flag = getattr(exc, "fallback_ok", None)
    if isinstance(flag, bool):
        return flag
    return failure_kind_of(exc) != CANCELLED


def describe_failure(exc: BaseException, stage_name: str = "") -> str:
    """One clear line naming the stage and why it failed (safe to show the user)."""
    if isinstance(exc, StageFailure):
        return exc.summary(stage_name)
    kind = failure_kind_of(exc)
    name = stage_name or "Stage"
    return f"{name} failed: {kind_label(kind)}: {one_line(redact(str(exc)), 220)}"


# --------------------------------------------------------------------------- text helpers

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(bearer|token|api[_-]?key|authorization|password|secret)\b(\s*[:=]\s*|\s+)([^\s\"',;]{8,})"),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{12,}|sk-ant-[A-Za-z0-9_\-]{12,}|ya29\.[A-Za-z0-9_\-\.]{12,}|gh[pousr]_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{20,})"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}"),
)


def redact(text: str) -> str:
    """Mask things that look like credentials before text is logged or shown."""
    if not text:
        return ""
    out = str(text)
    out = _SECRET_PATTERNS[0].sub(lambda m: f"{m.group(1)}{m.group(2)}***", out)
    for pat in _SECRET_PATTERNS[1:]:
        out = pat.sub("***", out)
    return out


def one_line(text: str, limit: int = 200) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)] + "…"


# --------------------------------------------------------------------------- classification

_RESUME_NOT_FOUND_RE = re.compile(
    r"(conversation|session|thread|rollout)[^\n]{0,80}not\s+found"
    r"|no\s+(conversation|session|thread|rollout)[^\n]{0,30}found"
    r"|(could\s+not|couldn't|unable\s+to|failed\s+to)\s+(find|load|resume)[^\n]{0,40}(conversation|session|thread|rollout)",
    re.IGNORECASE,
)

# Hard limits: the account is done until its window resets.
_QUOTA_PHRASES: tuple[str, ...] = (
    "usage limit",
    "quota exceeded",
    "exceeded your current quota",
    "resource_exhausted",
    "resource exhausted",
    "insufficient credits",
    "insufficient_quota",
    "credit balance is too low",
    "credits balance is too low",
    "out of credits",
    "limit reached",
    # Claude Code subscription caps: "You've hit your weekly limit · resets 11am (UTC)",
    # "5-hour limit reached", "Claude usage limit reached".
    "hit your weekly limit",
    "hit your session limit",
    "hit your limit",
    "weekly limit",
    "5-hour limit",
    "session limit reached",
)

# Per-minute quotas are throttling, not an exhausted account.
_PER_MINUTE_RE = re.compile(r"per[ _-]?minute|\brpm\b|\btpm\b|per[ _-]?second", re.IGNORECASE)

# Context-window errors mention "limit" too but have nothing to do with the account.
_CONTEXT_LIMIT_RE = re.compile(
    r"context(?:[ _-]window)?[ _-](?:limit|length|low|too long)|prompt is too long|maximum context|"
    r"context_length_exceeded|input is too long",
    re.IGNORECASE,
)

# Short-lived throttling: back off for minutes, not an hour.
_RATE_PHRASES: tuple[str, ...] = (
    "rate_limit",
    "rate limit",
    "rate-limit",
    "ratelimit",
    "too many requests",
)

_OVERLOAD_PHRASES: tuple[str, ...] = (
    "overloaded_error",
    "overloaded",
    "server is busy",
    "service unavailable",
    "temporarily unavailable",
    "model is currently experiencing high demand",
)

_HTTP_429_RE = re.compile(
    r"(?:\b(?:http|status|code|error|response)\b[^\n\d]{0,12}429(?!\d))|(?:(?<!\d)429\b[^\n]{0,24}(?:too many|rate|resource|quota|limit))",
    re.IGNORECASE,
)
_HTTP_529_RE = re.compile(
    r"(?:\b(?:http|status|code|error|response)\b[^\n\d]{0,12}(?:529|503)(?!\d))|(?:(?<!\d)(?:529|503)\b[^\n]{0,24}(?:overload|unavailable|busy))",
    re.IGNORECASE,
)

_AUTH_PHRASES: tuple[str, ...] = (
    "authentication failed",
    "authentication required",
    "authentication_error",
    "not logged in",
    "please run /login",
    "please log in",
    "login required",
    "invalid api key",
    "invalid_api_key",
    "invalid x-api-key",
    "unauthorized",
    "oauth token",
    "expired token",
    "token has expired",
    "token expired",
    "invalid_grant",
    "token refresh failed",
    "failed to refresh token",
    "permission_denied: the caller does not have permission",
    # A rotated OAuth refresh token used by a second copy of the login (claude/codex).
    "refresh token was already used",
    "refresh_token_reused",
    "log out and sign in again",
)

# Codex/Claude command sandbox that cannot start (bubblewrap without user namespaces) or an
# approval request nobody can answer in headless mode.
_SANDBOX_RE = re.compile(
    r"bwrap:\s*(?:no permissions to create (?:a )?new namespace|creating new namespace failed|setting up uid map|"
    r"operation not permitted|permission denied|can't mount|failed to make / slave)"
    r"|approval request failed"
    r"|sandbox(?:ing)? (?:is )?not (?:supported|available)|failed to (?:create|start|initiali[sz]e) (?:the )?sandbox"
    r"|landlock[^\n]{0,40}(?:not supported|failed)",
    re.IGNORECASE,
)


def is_resume_not_found_error(text: str) -> bool:
    """True when a CLI failed because the session it was asked to resume does not exist."""
    return bool(text) and bool(_RESUME_NOT_FOUND_RE.search(text))


def limit_class(text: str) -> str:
    """``quota`` | ``rate`` | ``overload`` | ``""`` for a provider error message."""
    if not text:
        return ""
    lowered = str(text).lower()
    if _CONTEXT_LIMIT_RE.search(lowered) and not _HTTP_429_RE.search(lowered):
        return ""
    if any(phrase in lowered for phrase in _QUOTA_PHRASES):
        return RATE if _PER_MINUTE_RE.search(lowered) else QUOTA
    if any(phrase in lowered for phrase in _OVERLOAD_PHRASES) or _HTTP_529_RE.search(lowered):
        return OVERLOAD
    if any(phrase in lowered for phrase in _RATE_PHRASES) or _HTTP_429_RE.search(lowered):
        return RATE
    return ""


def is_quota_or_rate_error(text: str) -> bool:
    """True for a quota, credit, rate-limit (HTTP 429) or overload (529) error."""
    return bool(limit_class(text))


def is_auth_error(text: str) -> bool:
    """True when ``text`` describes a CLI authentication or missing-login error."""
    if not text:
        return False
    lowered = str(text).lower()
    return any(phrase in lowered for phrase in _AUTH_PHRASES)


def is_sandbox_error(text: str) -> bool:
    return bool(text) and bool(_SANDBOX_RE.search(text))


def classify_error_text(text: str, *, resuming: bool = False) -> str:
    """Best failure kind for an error message, or ``""`` when nothing specific matches."""
    if not text:
        return ""
    if resuming and is_resume_not_found_error(text):
        return RESUME_MISS
    if is_sandbox_error(text):
        return SANDBOX
    cls = limit_class(text)
    if cls:
        return cls
    if is_auth_error(text):
        return AUTH
    return ""


__all__ = [
    "AUTH",
    "QUOTA",
    "RATE",
    "OVERLOAD",
    "RESUME_MISS",
    "SANDBOX",
    "TIMEOUT",
    "STALL",
    "EMPTY_OUTPUT",
    "CRASH",
    "SPAWN",
    "CLI_MISSING",
    "READONLY_VIOLATION",
    "NO_ACCOUNTS",
    "CANCELLED",
    "KINDS",
    "StageFailure",
    "classify_error_text",
    "describe_failure",
    "failure_kind_of",
    "is_auth_error",
    "is_quota_or_rate_error",
    "is_resume_not_found_error",
    "is_sandbox_error",
    "kind_label",
    "limit_class",
    "one_line",
    "redact",
    "should_fallback",
]
