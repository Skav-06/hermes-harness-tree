"""Subprocess execution, streaming, quota rollover, and path guards."""

from __future__ import annotations

import fnmatch
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .accounts import AccountPool, AccountSlot
from .config import HarnessConfig, StageConfig
from .projectors import (
    QuotaLimitError,
    StreamDelta,
    is_auth_error,
    is_quota_or_rate_error,
    make_projector,
)


class StageExecutionError(RuntimeError):
    """Raised when a native CLI stage fails or times out."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        returncode: int | None = None,
        emitted_output: bool = False,
        timed_out: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.returncode = returncode
        self.emitted_output = emitted_output
        self.timed_out = timed_out


EFFORT_LADDER: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "ultra",
)

_EFFORT_ALIASES: dict[str, str] = {
    "extra_high": "xhigh",
    "extra-high": "xhigh",
    "extra high": "xhigh",
    "x-high": "xhigh",
    "disabled": "none",
    "off": "none",
}

_CODEX_ASTRA_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
_CODEX_LEGACY_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh")
_CLAUDE_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
_AGY_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh", "max")
_AGY_CARBON_EFFORTS: tuple[str, ...] = ("low", "medium", "high")


def _clamp_effort(eff: str, allowed: tuple[str, ...]) -> str:
    """Return ``eff`` verbatim if in ``allowed``, else nearest weaker supported level."""
    if eff in allowed:
        return eff
    if eff not in EFFORT_LADDER:
        return eff
    pool = tuple(lvl for lvl in allowed if lvl != "none") or allowed if eff != "none" else allowed
    target_idx = EFFORT_LADDER.index(eff)
    weaker = [lvl for lvl in pool if lvl in EFFORT_LADDER and EFFORT_LADDER.index(lvl) <= target_idx]
    if weaker:
        return weaker[-1]
    return pool[0]


def normalize_effort_for_cli(provider: str, model: str, effort: str) -> str:
    """Normalize and clamp reasoning effort to the target CLI's supported wire vocabulary."""
    raw = (effort or "").strip().lower()
    if not raw:
        return ""
    eff = _EFFORT_ALIASES.get(raw, raw)
    prov = (provider or "").strip().lower()
    m_low = (model or "").strip().lower()

    if prov == "codex":
        if "astra" in m_low or m_low.startswith(("gpt-6", "gpt-5.6")):
            return _clamp_effort(eff, _CODEX_ASTRA_EFFORTS)
        return _clamp_effort(eff, _CODEX_LEGACY_EFFORTS)
    if prov == "claude":
        return _clamp_effort(eff, _CLAUDE_EFFORTS)
    if prov == "agy":
        return _clamp_effort(eff, _AGY_EFFORTS)
    return eff


def build_cli_command(
    cfg: HarnessConfig,
    stage: StageConfig,
    prompt: str,
    resume_id: str = "",
) -> list[str]:
    """Build the native CLI invocation for a given provider and stage."""
    cli_bin = cfg.cli_command_for(stage.provider)
    provider = stage.provider.strip().lower()

    if provider == "codex":
        codex_aliases = {
            "gpt-astra-6.3": "gpt-6.3-astra",
            "astra-6.3": "gpt-6.3-astra",
        }
        codex_model = codex_aliases.get((stage.model or "").strip().lower(), stage.model)
        norm_effort = normalize_effort_for_cli("codex", codex_model, stage.effort)
        if resume_id:
            cmd = [cli_bin, "exec", "resume", resume_id, "--json"]
            if codex_model:
                cmd.extend(["--model", codex_model])
            if norm_effort:
                cmd.extend(["-c", f'model_reasoning_effort="{norm_effort}"'])
            cmd.append(prompt)
            return cmd
        cmd = [cli_bin, "exec", "--json", "--model", codex_model]
        if norm_effort:
            cmd.extend(["-c", f'model_reasoning_effort="{norm_effort}"'])
        if stage.sandbox:
            cmd.extend(["--sandbox", stage.sandbox])
        cmd.append(prompt)
        return cmd

    if provider == "agy":
        raw_model = (stage.model or "").strip()
        m_low = raw_model.lower()
        norm_effort = normalize_effort_for_cli("agy", raw_model, stage.effort)
        if m_low in {"gemini-4-carbon", "carbon"}:
            carbon_eff = _clamp_effort(norm_effort or "medium", _AGY_CARBON_EFFORTS)
            agy_model = f"gemini-4-carbon-{carbon_eff}"
        elif m_low in {"gemini-4-carbon-low", "gemini-4-carbon-medium", "gemini-4-carbon-high"} and norm_effort:
            carbon_eff = _clamp_effort(norm_effort, _AGY_CARBON_EFFORTS)
            agy_model = f"gemini-4-carbon-{carbon_eff}"
        else:
            agy_model = raw_model
        m_norm = agy_model.lower()
        cmd = [
            cli_bin,
            "-p",
            prompt,
            "--model",
            agy_model,
        ]
        has_effort_suffix = m_norm.endswith(("-none", "-low", "-medium", "-high", "-xhigh", "-max"))
        if norm_effort and not has_effort_suffix and m_norm != "gemini-pro-orchestrator":
            cmd.extend(["--effort", norm_effort])
        cmd.extend([
            "--output-format",
            "stream-json",
            "--dangerously-skip-permissions",
        ])
        if stage.mode in {"plan", "gate"}:
            cmd.extend(["--mode", "plan"])
        if stage.extra_settings:
            cmd.extend(["--settings", json.dumps(stage.extra_settings, separators=(",", ":"))])
        if resume_id:
            cmd.extend(["--resume", resume_id])
        return cmd

    if provider == "claude":
        norm_effort = normalize_effort_for_cli("claude", stage.model, stage.effort)
        cmd = [
            cli_bin,
            "-p",
            prompt,
            "--model",
            stage.model,
        ]
        if norm_effort:
            cmd.extend(["--effort", norm_effort])
        cmd.extend([
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--forward-subagent-text",
        ])
        if stage.mode in {"plan", "gate"}:
            cmd.extend(["--permission-mode", "plan"])
        else:
            cmd.extend(["--permission-mode", "bypassPermissions", "--permission-prompts", "none"])
        if stage.extra_settings:
            cmd.extend(["--settings", json.dumps(stage.extra_settings, separators=(",", ":"))])
        if resume_id:
            cmd.extend(["--resume", resume_id])
        return cmd

    raise ValueError(f"Unsupported CLI provider: {stage.provider!r}")


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    """Terminate a subprocess and its entire process group cleanly."""
    if proc.poll() is None:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass

        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    for stream in (proc.stdout, proc.stderr, proc.stdin):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _reader_thread(stream: Any, out_queue: queue.Queue[str | None]) -> None:
    try:
        for line in stream:
            out_queue.put(line)
    except (OSError, ValueError):
        pass
    finally:
        out_queue.put(None)


def _stderr_drainer(stream: Any, tail: deque[str]) -> None:
    try:
        for line in stream:
            tail.append(line.rstrip("\r\n"))
    except (OSError, ValueError):
        pass


_RESUME_NOT_FOUND_RE = re.compile(
    r"(conversation|session|thread|rollout)[^\n]{0,80}not\s+found"
    r"|no\s+(conversation|session|thread)[^\n]{0,20}found"
    r"|(could\s+not|couldn't|unable\s+to|failed\s+to)\s+(find|load|resume)[^\n]{0,40}(conversation|session|thread|rollout)",
    re.IGNORECASE,
)


def is_resume_not_found_error(text: str) -> bool:
    """True when a CLI failed because the session it was asked to resume does not exist."""
    return bool(text) and bool(_RESUME_NOT_FOUND_RE.search(text))


def _slot_id(slot: AccountSlot | dict[str, Any]) -> str:
    if isinstance(slot, dict):
        return str(slot.get("id", ""))
    return str(slot.id)


def stream_stage(
    cfg: HarnessConfig,
    pool: AccountPool,
    stage: StageConfig,
    prompt: str,
    cwd: Path,
    *,
    resume_id: str = "",
    cancel_event: threading.Event | None = None,
    preferred_slot_id: str = "",
    fresh_prompt: str | None = None,
    meta: dict[str, Any] | None = None,
) -> Iterator[StreamDelta]:
    """Execute a CLI stage, stream deltas live, and roll over accounts on quota errors.

    A resumed CLI session only exists inside the account home that created it, so a
    resume is pinned to ``preferred_slot_id``. If that slot is unavailable, or the CLI
    reports the session as not found, the stage restarts fresh with ``fresh_prompt``
    (the prompt that carries the full chat context). ``meta['slot_id']`` reports the
    slot that ran the stage so callers can pin the next resume to it.
    """
    if not cwd.exists():
        raise FileNotFoundError(f"Working directory does not exist: {cwd}")

    cli_bin = cfg.cli_command_for(stage.provider)
    if shutil.which(cli_bin) is None and not Path(cli_bin).is_file():
        raise FileNotFoundError(
            f"CLI binary '{cli_bin}' for provider '{stage.provider}' not found in PATH"
        )

    registered_slots = pool.list_slots(provider=stage.provider) if pool is not None else []
    use_pool = len(registered_slots) > 0
    # +1 so a "resumed session not found" restart never costs the last account attempt.
    max_attempts = (len(registered_slots) if use_pool else 1) + 1
    excluded_ids: set[str] = set()
    active_resume_id = resume_id
    resume_retry_done = False
    pinned_slot_id = preferred_slot_id.strip() if preferred_slot_id else ""

    def _go_fresh() -> None:
        nonlocal active_resume_id, prompt, pinned_slot_id
        active_resume_id = ""
        pinned_slot_id = ""
        if fresh_prompt:
            prompt = fresh_prompt

    for attempt in range(max_attempts):
        if cancel_event is not None and cancel_event.is_set():
            return

        slot: AccountSlot | None = None
        if use_pool:
            slot = None
            if active_resume_id and pinned_slot_id and pinned_slot_id not in excluded_ids:
                # Exclude every other slot so select_slot returns the pinned one
                # only if it is still eligible (not benched).
                others = {
                    _slot_id(s)
                    for s in registered_slots
                    if _slot_id(s) != pinned_slot_id
                }
                slot = pool.select_slot(
                    stage.provider,
                    allow_reserve=cfg.allow_reserve_accounts,
                    exclude_ids=others | excluded_ids,
                )
                if slot is None:
                    # The account that owns this conversation is benched or gone.
                    _go_fresh()
            if slot is None:
                slot = pool.select_slot(
                    stage.provider,
                    allow_reserve=cfg.allow_reserve_accounts,
                    exclude_ids=excluded_ids,
                )
            if slot is None:
                if attempt == 0:
                    raise QuotaLimitError(
                        f"[{stage.provider}] No available account slots "
                        "(all accounts benched or reserved)."
                    )
                raise QuotaLimitError(
                    f"[{stage.provider}] All eligible account slots exhausted."
                )

        if meta is not None:
            meta["slot_id"] = _slot_id(slot) if slot is not None else ""
        cmd = build_cli_command(cfg, stage, prompt, resume_id=active_resume_id)
        if pool is not None:
            env = pool.build_env(slot, stage.provider)
        else:
            env = os.environ.copy()

        projector = make_projector(stage.provider)
        stdout_queue: queue.Queue[str | None] = queue.Queue()
        stderr_tail: deque[str] = deque(maxlen=200)

        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )

        stdout_thread = threading.Thread(
            target=_reader_thread,
            args=(proc.stdout, stdout_queue),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=_stderr_drainer,
            args=(proc.stderr, stderr_tail),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()

        start_ts = time.monotonic()
        last_activity_ts = start_ts
        emitted_output = False
        quota_error_text = ""
        non_quota_error_text = ""
        emitted_session_id = ""
        emitted_usage: dict[str, Any] | None = None
        timed_out_reason = ""
        cancelled = False

        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                now = time.monotonic()
                if cfg.turn_timeout_s > 0 and (now - start_ts) >= cfg.turn_timeout_s:
                    timed_out_reason = (
                        f"Turn exceeded timeout of {cfg.turn_timeout_s:.0f}s"
                    )
                    break
                if cfg.stall_timeout_s > 0 and (now - last_activity_ts) >= cfg.stall_timeout_s:
                    timed_out_reason = (
                        f"No output received for {cfg.stall_timeout_s:.0f}s (stall timeout)"
                    )
                    break

                try:
                    line = stdout_queue.get(timeout=0.25)
                except queue.Empty:
                    if proc.poll() is not None and not stdout_thread.is_alive():
                        break
                    continue

                if line is None:
                    break

                last_activity_ts = time.monotonic()
                deltas = projector.feed_line(line)
                for delta in deltas:
                    if delta.session_id:
                        emitted_session_id = delta.session_id
                    if delta.usage:
                        emitted_usage = delta.usage

                    if delta.is_error:
                        err_text = (
                            delta.error_text
                            or getattr(projector, "last_error", "")
                            or "Unknown CLI error"
                        )
                        if is_quota_or_rate_error(err_text):
                            quota_error_text = err_text
                            break
                        non_quota_error_text = err_text
                        continue

                    if delta.content or delta.reasoning:
                        emitted_output = True
                    yield delta

                if quota_error_text:
                    break

            if cancelled or timed_out_reason or quota_error_text:
                _terminate_process_group(proc)
            else:
                try:
                    proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    _terminate_process_group(proc)
        finally:
            _terminate_process_group(proc)
            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)

        if cancelled:
            return

        if timed_out_reason:
            raise StageExecutionError(
                f"[{stage.provider}] {timed_out_reason}",
                provider=stage.provider,
                returncode=proc.returncode,
                emitted_output=emitted_output,
                timed_out=True,
            )

        flush_fn = getattr(projector, "flush", None)
        if callable(flush_fn):
            for delta in flush_fn() or []:
                if delta.session_id:
                    emitted_session_id = delta.session_id
                if delta.usage:
                    emitted_usage = delta.usage
                if delta.is_error:
                    err_text = delta.error_text or "Unknown CLI error"
                    if is_quota_or_rate_error(err_text):
                        quota_error_text = err_text
                    else:
                        non_quota_error_text = err_text
                else:
                    if delta.content or delta.reasoning:
                        emitted_output = True
                    yield delta

        stderr_text = "\n".join(line for line in stderr_tail if line).strip()
        projector_error = str(getattr(projector, "last_error", "") or "").strip()
        combined_error = "\n".join(
            part
            for part in (quota_error_text, non_quota_error_text, projector_error, stderr_text)
            if part
        ).strip()

        failed = proc.returncode not in (0, None) or bool(non_quota_error_text) or bool(projector_error)
        if (
            failed
            and active_resume_id
            and not resume_retry_done
            and not quota_error_text
            and is_resume_not_found_error(combined_error)
        ):
            resume_retry_done = True
            _go_fresh()
            yield StreamDelta(
                reasoning=(
                    f"\n⟳ [{stage.provider}] Previous conversation not found on this account "
                    "→ starting a fresh one with the chat history...\n"
                )
            )
            continue

        is_quota = bool(quota_error_text) or (
            (proc.returncode not in (0, None) or bool(projector_error))
            and is_quota_or_rate_error(combined_error)
        )

        if is_quota:
            reason = quota_error_text or projector_error or stderr_text or "Quota or rate limit hit"
            if slot is not None:
                sid = _slot_id(slot)
                pool.bench_slot(
                    stage.provider,
                    sid,
                    reason[:500],
                    cooldown_s=cfg.quota_cooldown_s,
                )
                excluded_ids.add(sid)
                next_slot = pool.select_slot(
                    stage.provider,
                    allow_reserve=cfg.allow_reserve_accounts,
                    exclude_ids=excluded_ids,
                )
                if next_slot is not None:
                    yield StreamDelta(
                        reasoning=(
                            f"\n⟳ [{stage.provider}] Account '{sid}' hit quota limit "
                            "→ rolling over to next account...\n"
                        )
                    )
                    # Session IDs belong to the previous isolated account home.
                    active_resume_id = ""
                    continue

                raise QuotaLimitError(
                    f"[{stage.provider}] Account '{sid}' hit quota limit and no alternate "
                    f"accounts are available: {reason}"
                )

            raise QuotaLimitError(f"[{stage.provider}] Quota or rate limit reached: {reason}")

        is_auth = (
            not is_quota
            and (proc.returncode not in (0, None) or bool(non_quota_error_text) or bool(projector_error))
            and is_auth_error(combined_error)
        )
        if is_auth and slot is not None:
            reason = non_quota_error_text or projector_error or stderr_text or "Authentication failed"
            sid = _slot_id(slot)
            pool.bench_slot(
                stage.provider,
                sid,
                reason[:500],
                cooldown_s=cfg.quota_cooldown_s,
            )
            excluded_ids.add(sid)
            next_slot = pool.select_slot(
                stage.provider,
                allow_reserve=cfg.allow_reserve_accounts,
                exclude_ids=excluded_ids,
            )
            if next_slot is not None:
                yield StreamDelta(
                    reasoning=(
                        f"\n⟳ [{stage.provider}] Account '{sid}' auth failed "
                        "→ rolling over to next account...\n"
                    )
                )
                active_resume_id = ""
                continue

        if proc.returncode != 0 or non_quota_error_text:
            err_detail = (
                non_quota_error_text
                or projector_error
                or stderr_text
                or f"CLI exited with status {proc.returncode}"
            )
            raise StageExecutionError(
                f"[{stage.provider}] {err_detail}",
                provider=stage.provider,
                returncode=proc.returncode,
                emitted_output=emitted_output,
            )

        if slot is not None:
            pool.record_turn(stage.provider, _slot_id(slot))

        final_session_id = str(getattr(projector, "session_id", "") or emitted_session_id)
        final_usage = getattr(projector, "usage", None) or emitted_usage
        if (final_session_id and final_session_id != emitted_session_id) or (
            final_usage and final_usage != emitted_usage
        ):
            yield StreamDelta(session_id=final_session_id, usage=final_usage)
        return


def _normalize_rel_path(raw: str) -> str:
    rel = raw.replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    return rel.lstrip("/")


def _matches_forbidden_prefix(rel_path: str, forbidden_prefixes: list[str]) -> bool:
    rel = _normalize_rel_path(rel_path)
    for raw_prefix in forbidden_prefixes:
        if not raw_prefix:
            continue
        norm = _normalize_rel_path(raw_prefix)
        if not norm:
            continue
        if any(ch in norm for ch in "*?["):
            if fnmatch.fnmatch(rel, norm):
                return True
            continue
        if norm.endswith("/"):
            if rel.startswith(norm) or rel == norm.rstrip("/"):
                return True
        else:
            if rel == norm or rel.startswith(norm + "/"):
                return True
    return False


def _safe_unlink(cwd: Path, rel_path: str) -> None:
    cwd_resolved = cwd.resolve()
    target = cwd / rel_path
    if target.is_symlink():
        if target.parent.resolve().is_relative_to(cwd_resolved):
            target.unlink(missing_ok=True)
        return
    try:
        target_resolved = target.resolve()
    except OSError:
        return
    if not target_resolved.is_relative_to(cwd_resolved) or target_resolved == cwd_resolved:
        return
    if target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
    elif target.exists():
        target.unlink(missing_ok=True)


def enforce_forbidden_paths(cwd: Path, forbidden_prefixes: list[str]) -> list[str]:
    """Revert any modified or untracked git paths matching forbidden_prefixes."""
    if not forbidden_prefixes or not (cwd / ".git").exists():
        return []

    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain=v1", "-z", "-uall"],
            cwd=str(cwd),
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return []

    if proc.returncode != 0 or not proc.stdout:
        return []

    tokens = proc.stdout.decode("utf-8", errors="replace").split("\0")
    reverted: list[str] = []
    seen: set[str] = set()

    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if not entry or len(entry) < 4:
            continue

        status = entry[:2]
        path_a = entry[3:]
        path_b: str | None = None

        if "R" in status or "C" in status:
            if idx < len(tokens):
                path_b = tokens[idx]
                idx += 1

        if path_b is not None:
            new_match = _matches_forbidden_prefix(path_a, forbidden_prefixes)
            old_match = _matches_forbidden_prefix(path_b, forbidden_prefixes)
            if not (new_match or old_match):
                continue
            subprocess.run(
                ["git", "reset", "-q", "HEAD", "--", path_a, path_b],
                cwd=str(cwd),
                capture_output=True,
                check=False,
            )
            subprocess.run(
                ["git", "checkout", "--", path_b],
                cwd=str(cwd),
                capture_output=True,
                check=False,
            )
            if path_a != path_b:
                _safe_unlink(cwd, path_a)
            for p in (path_a, path_b):
                if p not in seen and _matches_forbidden_prefix(p, forbidden_prefixes):
                    seen.add(p)
                    reverted.append(p)
            continue

        if not _matches_forbidden_prefix(path_a, forbidden_prefixes):
            continue

        if status == "??":
            _safe_unlink(cwd, path_a)
        elif status[0] == "A":
            subprocess.run(
                ["git", "reset", "-q", "HEAD", "--", path_a],
                cwd=str(cwd),
                capture_output=True,
                check=False,
            )
            _safe_unlink(cwd, path_a)
        else:
            subprocess.run(
                ["git", "reset", "-q", "HEAD", "--", path_a],
                cwd=str(cwd),
                capture_output=True,
                check=False,
            )
            subprocess.run(
                ["git", "checkout", "--", path_a],
                cwd=str(cwd),
                capture_output=True,
                check=False,
            )

        if path_a not in seen:
            seen.add(path_a)
            reverted.append(path_a)

    return reverted
