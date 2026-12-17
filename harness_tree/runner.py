"""Subprocess execution, streaming, account rollover, typed failures, and path guards.

R1 ("one agent stopping must not wreck the tree"): every CLI runs in its own process
group and is killed with its whole tree on cancel, stall, timeout, generator close or
server shutdown; every failure is typed (``failures.KINDS``) and retried on another
account where that can help before a typed ``StageFailure`` reaches the pipeline;
read-only stages (gate/plan) are checked against a git snapshot and undone if they
edited anything.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import failures as F
from . import procs, sandbox_home, stage_guard
from .accounts import AccountPool, AccountSlot
from .config import HarnessConfig, StageConfig
from .gitsafe import git_cmd, git_env
from .failures import (
    StageFailure,
    classify_error_text,
    describe_failure,
    failure_kind_of,
    is_resume_not_found_error,
    limit_class,
    should_fallback,
)
from .projectors import (
    QuotaLimitError,
    StreamDelta,
    is_auth_error,
    is_quota_or_rate_error,
    make_projector,
)

log = logging.getLogger("harness_tree.runner")


class StageExecutionError(StageFailure):
    """Raised when a native CLI stage fails (crash, timeout, stall, sandbox, empty answer...)."""

    default_kind = F.CRASH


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

# Linux caps a single argv string at 128 KiB (MAX_ARG_STRLEN); larger prompts go via stdin/file.
ARGV_PROMPT_LIMIT = 120_000
# Seconds between descendant scans / CPU samples, and CPU seconds per scan that count as progress
# (a silent test run is busy; a hung network call is not).
_PROGRESS_POLL_S = 2.0
_STALL_CPU_S = 0.5
_KILL_GRACE_S = 3.0
_EXIT_WAIT_S = 15.0
_SPAWN_RETRY_DELAY_S = 2.0
_RATE_COOLDOWN_DEFAULT_S = 300.0
_OVERLOAD_COOLDOWN_DEFAULT_S = 60.0
READ_ONLY_MODES: frozenset[str] = frozenset({"gate", "plan"})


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


# --------------------------------------------------------------------------- command building


@dataclass
class CliInvocation:
    """argv plus how the prompt travels (argv, stdin, or a prompt file for huge prompts)."""

    argv: list[str]
    stdin_text: str | None = None
    cleanup: list[Path] = field(default_factory=list)


def agy_session_settings(stage: StageConfig) -> dict[str, Any]:
    """Session ``--settings`` for agy: the stage's settings with AI credits always forced off."""
    settings: dict[str, Any] = {}
    if isinstance(stage.extra_settings, dict):
        settings.update(stage.extra_settings)
    settings["useG1Credits"] = False  # R5: plan quota only, never paid Google AI credits
    return settings


def _argv_prompt(prompt: str) -> str:
    # A prompt starting with "-" would be parsed as a flag by every CLI.
    return " " + prompt if prompt.startswith("-") else prompt


def _too_long_for_argv(prompt: str) -> bool:
    return len(prompt.encode("utf-8", "surrogatepass")) > ARGV_PROMPT_LIMIT


def _codex_bypass(cfg: HarnessConfig) -> bool:
    # The container is the sandbox: codex's bubblewrap cannot create a user namespace there,
    # so with its own sandbox on every command fails and the stage runs blind (audit #6).
    return not bool(getattr(cfg, "codex_native_sandbox", False))


def build_cli_invocation(
    cfg: HarnessConfig,
    stage: StageConfig,
    prompt: str,
    resume_id: str = "",
    *,
    cwd: Path | None = None,
) -> CliInvocation:
    """Build the native CLI invocation for a given provider and stage."""
    cli_bin = cfg.cli_command_for(stage.provider)
    provider = stage.provider.strip().lower()
    prompt = _argv_prompt(prompt)
    too_long = _too_long_for_argv(prompt)

    if provider == "codex":
        codex_aliases = {
            "gpt-astra-6.3": "gpt-6.3-astra",
            "astra-6.3": "gpt-6.3-astra",
        }
        codex_model = codex_aliases.get((stage.model or "").strip().lower(), stage.model)
        norm_effort = normalize_effort_for_cli("codex", codex_model, stage.effort)
        bypass = _codex_bypass(cfg)
        prompt_arg = "-" if too_long else prompt
        if resume_id:
            cmd = [cli_bin, "exec", "resume", resume_id, "--json"]
            if bypass:
                cmd.append("--dangerously-bypass-approvals-and-sandbox")
            elif stage.sandbox:
                # `exec resume` has no --sandbox flag; the config key keeps the mode on resume.
                cmd.extend(["-c", f'sandbox_mode="{stage.sandbox}"'])
            if codex_model:
                cmd.extend(["--model", codex_model])
            if norm_effort:
                cmd.extend(["-c", f'model_reasoning_effort="{norm_effort}"'])
            cmd.append(prompt_arg)
        else:
            cmd = [cli_bin, "exec", "--json"]
            if bypass:
                cmd.append("--dangerously-bypass-approvals-and-sandbox")
            if codex_model:
                cmd.extend(["--model", codex_model])
            if norm_effort:
                cmd.extend(["-c", f'model_reasoning_effort="{norm_effort}"'])
            if not bypass and stage.sandbox:
                cmd.extend(["--sandbox", stage.sandbox])
            cmd.append(prompt_arg)
        return CliInvocation(cmd, stdin_text=prompt if too_long else None)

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
        cleanup: list[Path] = []
        prompt_arg = prompt
        if too_long and cwd is not None:
            # agy has no plain-text stdin prompt; hand it a file inside the (git-excluded) harness dir.
            prompt_dir = cwd / ".harness_tree" / "prompts"
            try:
                prompt_dir.mkdir(parents=True, exist_ok=True)
                prompt_file = prompt_dir / f"prompt-{uuid.uuid4().hex[:12]}.md"
                fd = os.open(prompt_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(prompt)
                cleanup.append(prompt_file)
                rel = prompt_file.relative_to(cwd).as_posix()
                prompt_arg = (
                    f"Your complete instructions are in the file {rel} (too long for the command line). "
                    "Read that whole file first, then follow it exactly as if it were this message. "
                    "Do not edit or delete that file."
                )
            except OSError:
                prompt_arg = prompt
        cmd = [
            cli_bin,
            "-p",
            prompt_arg,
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
        if stage.mode in READ_ONLY_MODES:
            cmd.extend(["--mode", "plan"])
        cmd.extend(["--settings", json.dumps(agy_session_settings(stage), separators=(",", ":"))])
        if resume_id:
            cmd.extend(["--resume", resume_id])
        return CliInvocation(cmd, cleanup=cleanup)

    if provider == "claude":
        norm_effort = normalize_effort_for_cli("claude", stage.model, stage.effort)
        cmd = [cli_bin, "-p"]
        if not too_long:
            cmd.append(prompt)
        cmd.extend(["--model", stage.model])
        if norm_effort:
            cmd.extend(["--effort", norm_effort])
        cmd.extend([
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--forward-subagent-text",
        ])
        if stage.mode in READ_ONLY_MODES:
            cmd.extend(["--permission-mode", "plan"])
        else:
            cmd.extend(["--permission-mode", "bypassPermissions", "--permission-prompts", "none"])
        if stage.extra_settings:
            cmd.extend(["--settings", json.dumps(stage.extra_settings, separators=(",", ":"))])
        if resume_id:
            cmd.extend(["--resume", resume_id])
        return CliInvocation(cmd, stdin_text=prompt if too_long else None)

    raise ValueError(f"Unsupported CLI provider: {stage.provider!r}")


def build_cli_command(
    cfg: HarnessConfig,
    stage: StageConfig,
    prompt: str,
    resume_id: str = "",
) -> list[str]:
    """argv of :func:`build_cli_invocation` (prompts over the argv limit read stdin: ``-``)."""
    return build_cli_invocation(cfg, stage, prompt, resume_id).argv


# --------------------------------------------------------------------------- agy credits (R5)

_agy_settings_lock = threading.Lock()


def _pin_credits_off(path: Path, *, create: bool) -> str:
    data: dict[str, Any] = {}
    try:
        if path.is_file():
            raw = path.read_text(encoding="utf-8-sig")
            if raw.strip():
                loaded = json.loads(raw)
                if not isinstance(loaded, dict):
                    return "unparsable"
                data = loaded
        elif not create:
            return "ok"
    except ValueError:
        return "unparsable"
    except OSError as exc:
        return f"error: {exc.strerror or exc}"
    if data.get("useG1Credits") is False or (not create and data.get("useG1Credits") is not True):
        return "ok"
    data["useG1Credits"] = False
    tmp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass
        return f"error: {exc.strerror or exc}"
    return "written"


def ensure_agy_credits_off(home: Path) -> str:
    """Pin ``useG1Credits: false`` in an agy home's settings (never prints their contents).

    agy can inherit ``useG1Credits=true`` from another settings file when its own leaves the
    key unset, so ``~/.gemini/antigravity-cli/settings.json`` gets the key explicitly and a
    legacy ``~/.gemini/settings.json`` that turns credits on is switched off (it is never
    created). ``--settings`` forces the key off for every run as well. Returns ``ok``,
    ``written``, ``unparsable`` (left alone; the per-run override still applies) or
    ``error: ...`` for the agy settings file, plus ``; legacy ...`` when the legacy file
    needed attention.
    """
    with _agy_settings_lock:
        status = _pin_credits_off(home / ".gemini" / "antigravity-cli" / "settings.json", create=True)
        legacy = _pin_credits_off(home / ".gemini" / "settings.json", create=False)
    return status if legacy == "ok" else f"{status}; legacy {legacy}"


# --------------------------------------------------------------------------- process helpers


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    """Terminate a subprocess and every process it started (kept for older callers)."""
    tree = procs.ProcessTree(proc)
    tree.kill(_KILL_GRACE_S)


def _reader_thread(stream: Any, out_queue: queue.Queue[str | None]) -> None:
    try:
        for line in stream:
            out_queue.put(line)
    except (OSError, ValueError):
        pass
    finally:
        out_queue.put(None)


def _stderr_drainer(stream: Any, tail: deque[str], activity: dict[str, float]) -> None:
    try:
        for line in stream:
            activity["stderr_ts"] = time.monotonic()
            tail.append(line.rstrip("\r\n")[:2000])
    except (OSError, ValueError):
        pass


def _stdin_writer(stream: Any, text: str) -> None:
    try:
        stream.write(text)
        stream.flush()
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except (OSError, ValueError):
            pass


# agy sends files an agent opens (videos, audio, images) inline with every later request of its
# conversation, and refuses a request carrying more than 24 MiB of media ("request inline media budget
# exceeded"). A retry that repeats the same steps fails the same way, so every agy stage gets the rule
# up front and the retry after that error is told what went wrong.
_MEDIA_RULE = (
    "\n\nHarness rule: never open video or audio files, or large images, with your file tools. They are sent "
    "inline, and one request may carry at most 24 MiB of media for the whole conversation, so opening a few "
    "clips makes this stage fail. Use ffprobe for facts, and look only at a few small frames you extract with "
    "ffmpeg (JPEG, at most 512 px wide). "
    "Write those frames only into .harness_tree/frames/ (never anywhere else in the project, so they are never "
    "committed) and delete them when done.\n"
)
_MEDIA_RETRY_NOTE = (
    "\n\nNote from the harness: the previous attempt of this stage failed because its conversation carried "
    "more than 24 MiB of inline media (it opened video, audio or image files directly). Do not open media files "
    "with your file tools this time; follow the harness rule above.\n"
)


def _media_budget_error(text: str) -> bool:
    return "inline media budget exceeded" in (text or "").lower()


def _slot_id(slot: AccountSlot | dict[str, Any] | None) -> str:
    if slot is None:
        return ""
    if isinstance(slot, dict):
        return str(slot.get("id", ""))
    return str(slot.id)


def _cancel_requested(cancel_event: threading.Event | None) -> bool:
    return (cancel_event is not None and cancel_event.is_set()) or procs.shutting_down()


def _sleep_cancellable(seconds: float, cancel_event: threading.Event | None) -> bool:
    """Sleep up to ``seconds``; False if cancelled meanwhile."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if _cancel_requested(cancel_event):
            return False
        time.sleep(0.1)
    return True


# --------------------------------------------------------------------------- one attempt


@dataclass
class _Attempt:
    ok: bool = False
    cancelled: bool = False
    kind: str = ""
    error_text: str = ""
    returncode: int | None = None
    transient_spawn: bool = False
    content_chars: int = 0
    emitted_content: bool = False
    emitted_reasoning: bool = False
    no_summary: bool = False
    duration_s: float = 0.0
    session_id: str = ""


def _run_attempt(
    cfg: HarnessConfig,
    stage: StageConfig,
    inv: CliInvocation,
    cwd: Path,
    env: dict[str, str],
    cancel_event: threading.Event | None,
    *,
    resuming_id: str,
    label: str,
) -> Generator[StreamDelta, None, _Attempt]:
    """Run one CLI process to the end, streaming its deltas; never leaves a process behind."""
    out = _Attempt()
    provider = stage.provider.strip().lower()
    started = time.monotonic()

    sem, must_wait = procs.try_acquire_cli_slot(cfg)
    if must_wait:
        yield StreamDelta(
            reasoning=(
                f"\n⏳ [{provider}] waiting for a free CLI slot "
                f"(max {procs.concurrency_cap(cfg)} running)...\n"
            )
        )
        sem = procs.wait_cli_slot(cfg, lambda: _cancel_requested(cancel_event))
        if sem is None:
            out.cancelled = True
            return out
        started = time.monotonic()

    projector = make_projector(stage.provider)
    stdout_q: queue.Queue[str | None] = queue.Queue()
    stderr_tail: deque[str] = deque(maxlen=200)
    activity: dict[str, float] = {"stderr_ts": 0.0}
    tree: procs.ProcessTree | None = None
    threads: list[threading.Thread] = []
    state: dict[str, Any] = {
        "session_id": "",
        "usage": None,
        "stop_kind": "",
        "stop_text": "",
    }

    def _process_line(line: str) -> list[StreamDelta]:
        """Feed one stdout line; returns the deltas to yield and flags a stop in ``state``."""
        ready: list[StreamDelta] = []
        for delta in projector.feed_line(line):
            if delta.session_id:
                if (
                    provider == "agy"
                    and resuming_id
                    and not state["session_id"]
                    and delta.session_id != resuming_id
                ):
                    # agy can silently start a new conversation when the one to resume is
                    # missing; the latest-message-only prompt would then lack all context.
                    state["stop_kind"] = F.RESUME_MISS
                    state["stop_text"] = (
                        f"conversation {resuming_id} not found on this account "
                        f"(agy started {delta.session_id} instead)"
                    )
                    break
                state["session_id"] = delta.session_id
            if delta.usage:
                state["usage"] = delta.usage
            if delta.is_error:
                err_text = delta.error_text or projector.last_error or "Unknown CLI error"
                if delta.error_kind == F.SANDBOX:
                    state["stop_kind"], state["stop_text"] = F.SANDBOX, err_text
                    break
                cls = limit_class(err_text)
                # A hard quota ends the run now. Throttling/overload notices the CLI is still
                # retrying itself (codex "Reconnecting... 429") only count if the run fails.
                if cls == F.QUOTA or (cls and projector.fatal_error):
                    state["stop_kind"], state["stop_text"] = cls, err_text
                    break
                continue  # recorded on the projector; judged when the run ends
            if delta.content:
                out.emitted_content = True
                out.content_chars += len(delta.content.strip())
            if delta.reasoning:
                out.emitted_reasoning = True
            ready.append(delta)
        return ready

    eof_kill = False
    try:
        try:
            tree = procs.spawn(inv.argv, cwd=cwd, env=env, stdin_text=inv.stdin_text, label=label)
        except procs.SpawnError as exc:
            out.kind = F.SPAWN
            out.error_text = str(exc)
            out.transient_spawn = exc.transient
            return out
        except FileNotFoundError as exc:
            out.kind = F.CLI_MISSING
            out.error_text = f"CLI binary not found: {exc}"
            return out

        proc = tree.proc
        try:
            threads.append(procs.start_daemon_thread(_reader_thread, proc.stdout, stdout_q))
            threads.append(procs.start_daemon_thread(_stderr_drainer, proc.stderr, stderr_tail, activity))
            if inv.stdin_text is not None and proc.stdin is not None:
                threads.append(procs.start_daemon_thread(_stdin_writer, proc.stdin, inv.stdin_text))
        except RuntimeError as exc:  # "can't start new thread" under the pids limit
            out.kind = F.SPAWN
            out.error_text = f"could not start reader threads: {exc}"
            out.transient_spawn = True
            return out

        last_line_ts = started
        cpu_progress_ts = started
        next_poll = started + _PROGRESS_POLL_S
        last_cpu = 0.0
        exited_at: float | None = None

        while True:
            if _cancel_requested(cancel_event):
                out.cancelled = True
                break
            now = time.monotonic()
            if now >= next_poll:
                next_poll = now + _PROGRESS_POLL_S
                tree.refresh()
                cpu = tree.cpu_seconds()
                if cpu - last_cpu >= _STALL_CPU_S:
                    cpu_progress_ts = now
                last_cpu = cpu
            if cfg.turn_timeout_s > 0 and (now - started) >= cfg.turn_timeout_s:
                state["stop_kind"] = F.TIMEOUT
                state["stop_text"] = f"Turn exceeded timeout of {cfg.turn_timeout_s:.0f}s"
                break
            last_progress = max(last_line_ts, activity["stderr_ts"], cpu_progress_ts)
            if cfg.stall_timeout_s > 0 and (now - last_progress) >= cfg.stall_timeout_s:
                state["stop_kind"] = F.STALL
                state["stop_text"] = f"No output received for {cfg.stall_timeout_s:.0f}s (stall timeout)"
                break

            try:
                line = stdout_q.get(timeout=0.25)
            except queue.Empty:
                if proc.poll() is not None:
                    # The CLI exited. A child it left behind may still hold stdout open, so do
                    # not wait for EOF forever: the tree kill below closes the pipe.
                    if exited_at is None:
                        exited_at = time.monotonic()
                    elif not threads[0].is_alive() or time.monotonic() - exited_at >= 2.0:
                        break
                continue
            if line is None:
                break

            last_line_ts = time.monotonic()
            for delta in _process_line(line):
                yield delta
            if state["stop_kind"]:
                break

        if not (out.cancelled or state["stop_kind"]):
            try:
                proc.wait(timeout=_EXIT_WAIT_S)
            except subprocess.TimeoutExpired:
                eof_kill = True  # closed stdout but lingers; killed below
    finally:
        if tree is not None:
            tree.kill(_KILL_GRACE_S)
            procs.unregister(tree)
        for th in threads:
            th.join(timeout=1.0)
        if sem is not None:
            sem.release()
        for path in inv.cleanup:
            try:
                path.unlink()
            except OSError:
                pass

    out.duration_s = time.monotonic() - started
    out.returncode = tree.proc.returncode if tree is not None else None
    if out.cancelled:
        return out

    # Lines that arrived after the loop stopped reading (exit race, pipe held by a child).
    if not state["stop_kind"]:
        while True:
            try:
                line = stdout_q.get_nowait()
            except queue.Empty:
                break
            if line is None:
                continue
            for delta in _process_line(line):
                yield delta
            if state["stop_kind"]:
                break

    if state["stop_kind"]:
        out.kind = state["stop_kind"]
        out.error_text = state["stop_text"]
        return out

    for delta in projector.flush() or []:
        if delta.session_id:
            state["session_id"] = delta.session_id
        if delta.usage:
            state["usage"] = delta.usage
        if delta.is_error:
            continue
        if delta.content:
            out.emitted_content = True
            out.content_chars += len(delta.content.strip())
        if delta.reasoning:
            out.emitted_reasoning = True
        yield delta

    stderr_text = "\n".join(line for line in stderr_tail if line).strip()
    non_json = "\n".join(projector.non_json_tail).strip()
    run_error = projector.run_error()
    rc = out.returncode
    rc_failed = rc not in (0, None) and not (eof_kill and projector.completed)

    if projector.sandbox_error:
        out.kind = F.SANDBOX
        out.error_text = projector.sandbox_error
        return out

    if rc_failed or run_error:
        combined = "\n".join(
            part for part in (run_error, projector.last_error, stderr_text, non_json) if part
        )
        out.kind = classify_error_text(combined, resuming=bool(resuming_id)) or F.CRASH
        out.error_text = (
            run_error
            or projector.last_error
            or stderr_text[-800:]
            or non_json[-800:]
            or f"CLI exited with status {rc}"
        )
        return out

    if out.content_chars == 0:
        if stage.mode == "exec" and out.emitted_reasoning:
            # An Executor that worked through tools but wrote no closing summary still did its job.
            out.no_summary = True
        else:
            detail = "the CLI exited without an answer"
            if non_json:
                detail += f" (stdout: {F.one_line(non_json, 300)})"
            elif stderr_text:
                detail += f" (stderr: {F.one_line(stderr_text[-300:], 300)})"
            out.kind = F.EMPTY_OUTPUT
            out.error_text = detail
            return out

    out.ok = True
    emitted_session_id = state["session_id"]
    emitted_usage = state["usage"]
    final_session_id = str(getattr(projector, "session_id", "") or emitted_session_id)
    final_usage = getattr(projector, "usage", None) or emitted_usage
    out.session_id = final_session_id
    if (final_session_id and final_session_id != emitted_session_id) or (
        final_usage and final_usage != emitted_usage
    ):
        yield StreamDelta(session_id=final_session_id, usage=final_usage)
    return out


# --------------------------------------------------------------------------- read-only guard


def scrub_child_env(env: dict[str, str]) -> dict[str, str]:
    """Drop the harness's own settings and secrets (HARNESS_TREE_*) from a CLI's environment.

    Agent CLIs run commands without a sandbox (the container is the sandbox), so anything in
    their environment is readable by the model.
    """
    return {k: v for k, v in env.items() if not k.upper().startswith("HARNESS_TREE_")}


def _is_shared_checkout(cfg: HarnessConfig, cwd: Path) -> bool:
    try:
        return cwd.resolve() == Path(cfg.workspace_dir).resolve()
    except OSError:
        return False


def readonly_guard_wanted(cfg: HarnessConfig, stage: StageConfig, cwd: Path) -> bool:
    """Auto rule: guard gate/plan stages, except in the legacy shared checkout.

    Without worktree isolation every chat edits the one shared checkout, so a concurrent
    Executor of another chat would look like (and be undone as) a read-only violation.
    ``cfg.readonly_guard``: ``auto`` (default), ``off``, or ``always`` (also the shared
    checkout: only safe when one chat runs at a time).
    """
    if stage.mode not in READ_ONLY_MODES:
        return False
    setting = str(getattr(cfg, "readonly_guard", "auto")).strip().lower()
    if setting in ("false", "off", "0", "no"):
        return False
    if setting == "always":
        return True
    if _is_shared_checkout(cfg, cwd) and not getattr(cfg, "worktree_isolation", False):
        return False
    return True


_ROSANDBOX_SCRIPT = Path(__file__).resolve().with_name("rosandbox.py")
_landlock_abi: int | None = None


def rosandbox_abi() -> int:
    """This kernel's Landlock ABI version (0: no kernel write block for read-only stages)."""
    global _landlock_abi
    if _landlock_abi is None:
        from . import rosandbox

        _landlock_abi = rosandbox.abi_version()
        if _landlock_abi <= 0:
            log.warning("Landlock is not available: read-only stages run without the kernel write block")
    return _landlock_abi


def _landlock_available() -> bool:
    return rosandbox_abi() > 0


def readonly_sandbox_mode(cfg: HarnessConfig, stage: StageConfig) -> str:
    """"" (no sandbox), "auto" (use it when the kernel supports it) or "require" for ``stage``."""
    if stage.mode not in READ_ONLY_MODES:
        return ""
    setting = str(getattr(cfg, "readonly_sandbox", "auto")).strip().lower()
    if setting == "off":
        return ""
    if setting == "on":
        return "require"
    # auto: the CLIs with no write protection of their own (codex with its sandbox bypassed).
    if stage.provider.strip().lower() == "codex" and _codex_bypass(cfg):
        return "auto"
    return ""


def _git_common_dir(cwd: Path) -> Path | None:
    try:
        proc = subprocess.run(
            git_cmd("rev-parse", "--path-format=absolute", "--git-common-dir"),
            cwd=str(cwd), capture_output=True, text=True, timeout=15, env=git_env(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = proc.stdout.strip()
    return Path(text) if proc.returncode == 0 and text.startswith("/") else None


def _protected_paths(cfg: HarnessConfig, cwd: Path) -> list[Path]:
    paths = [Path(cfg.workspace_dir), cfg.resolved_worktree_root, Path(cfg.state_dir), cwd]
    if cfg.config_path is not None:
        paths.append(Path(cfg.config_path).parent)
    common = _git_common_dir(cwd)
    if common is not None:
        paths.append(common)
    out: list[Path] = []
    for path in paths:
        try:
            out.append(path.resolve())
        except OSError:
            continue
    return out


def readonly_sandbox_dirs(cfg: HarnessConfig, cwd: Path, scratch: Path | str) -> list[str]:
    """Directories a sandboxed read-only stage may still write: its run's scratch dir and /dev.

    The scratch dir (see ``sandbox_home``) holds the stage's throwaway HOME, TMPDIR, XDG dirs and
    the per-run copy of its CLI's state dir. Never the real home, CODEX_HOME or /tmp: whatever is
    written there outlives the run and is read by unsandboxed git, python and agent CLIs later.
    A directory that contains anything the stage must not write (the workspace, a worktree, the
    harness state with the land queue, the git dir, the config) is left out entirely: Landlock
    can only allow subtrees, not carve holes in them.
    """
    candidates = [str(scratch), "/dev"]
    protected = _protected_paths(cfg, cwd)
    allowed: list[str] = []
    for raw in candidates:
        if not raw or not raw.startswith("/"):
            continue
        try:
            path = Path(raw).resolve()
        except OSError:
            continue
        if path == Path("/") or not path.is_dir():
            continue
        if any(prot == path or path in prot.parents for prot in protected):
            continue
        if str(path) not in allowed:
            allowed.append(str(path))
    return allowed


def wrap_readonly_sandbox(cmd: list[str], allowed: list[str], *, require: bool) -> list[str]:
    wrapped = [sys.executable, "-I", str(_ROSANDBOX_SCRIPT)]
    if require:
        wrapped.append("--require")
    for path in allowed:
        wrapped.extend(["--allow", path])
    return wrapped + ["--", *cmd]


def _check_readonly(
    snap: stage_guard.WorktreeSnapshot, meta: dict[str, Any] | None
) -> tuple[stage_guard.GuardReport, bool, list[str]]:
    report = stage_guard.check_snapshot(snap)
    restored, notes = True, []
    if report.error and not report.current_tree:
        notes = [report.error]
        restored = not report.violation
    elif report.any_change:
        restored, notes = stage_guard.restore_snapshot(snap, report)
    if meta is not None:
        meta["readonly"] = {
            "checked": True,
            "violation": report.violation,
            "changes": report.describe() if report.any_change else "",
            "restored": restored,
            "notes": notes,
            "external_ff": report.external_ff,
        }
    return report, restored, notes


# --------------------------------------------------------------------------- the stage


def _cooldown_for(cfg: HarnessConfig, kind: str) -> float:
    quota_s = float(getattr(cfg, "quota_cooldown_s", 3600.0) or 3600.0)
    if kind == F.RATE:
        return min(quota_s, float(getattr(cfg, "rate_limit_cooldown_s", _RATE_COOLDOWN_DEFAULT_S) or _RATE_COOLDOWN_DEFAULT_S))
    if kind == F.OVERLOAD:
        return min(quota_s, float(getattr(cfg, "overload_cooldown_s", _OVERLOAD_COOLDOWN_DEFAULT_S) or _OVERLOAD_COOLDOWN_DEFAULT_S))
    if kind == F.AUTH:
        return float(getattr(cfg, "auth_cooldown_s", quota_s) or quota_s)
    return quota_s


def _log_attempt(stage: StageConfig, slot_id: str, attempt_no: int, res: _Attempt, action: str) -> None:
    outcome = "ok" if res.ok else ("cancelled" if res.cancelled else res.kind or "failed")
    log.info(
        "stage=%s provider=%s model=%s slot=%s attempt=%d rc=%s dur=%.1fs outcome=%s action=%s%s",
        stage.name,
        stage.provider,
        stage.model,
        slot_id or "-",
        attempt_no,
        res.returncode,
        res.duration_s,
        outcome,
        action,
        f" detail={F.one_line(F.redact(res.error_text), 240)!r}" if res.error_text else "",
    )


def _bench(pool: AccountPool, provider: str, slot_id: str, reason: str, cooldown_s: float, kind: str) -> None:
    """Bench a slot with its failure kind (the pool caps overload/rate benches; never raises)."""
    text = F.redact(reason)[:500]
    try:
        pool.bench_slot(provider, slot_id, text, cooldown_s=cooldown_s, kind=kind)
    except TypeError:  # an older pool without ``kind``
        pool.bench_slot(provider, slot_id, text, cooldown_s=cooldown_s)
    except Exception:  # noqa: BLE001 - benching is best effort; the stage carries on
        log.exception("could not bench %s/%s", provider, slot_id)


def _no_slot_detail(pool: AccountPool | None, provider: str, registered: list[dict[str, Any]]) -> str:
    """Why no account of ``provider`` can run now, from the pool's own status lines."""
    try:
        rows = pool.list_slots(provider=provider) if pool is not None else registered
    except Exception:  # noqa: BLE001 - fall back to what was listed at the stage start
        rows = registered
    parts: list[str] = []
    for row in rows or []:
        status = str(row.get("status") or ("benched" if row.get("benched_until") else "?"))
        detail = str(row.get("status_detail") or "").strip()
        if row.get("reserve") and status == "ready":
            status, detail = "reserve", "reserve account (allow_reserve_accounts is off)"
        parts.append(f"{row.get('id')}: {detail or status}")
    if not parts:
        return f"No available {provider} account slots."
    return f"No usable {provider} account ({len(parts)} slot(s)): " + "; ".join(parts[:6])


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
    readonly_guard: bool | None = None,
    rollback_on_retry: bool = False,
    raise_on_cancel: bool = False,
    exclude_slot_ids: tuple[str, ...] | list[str] | set[str] = (),
    patch_dir: Path | None = None,
) -> Iterator[StreamDelta]:
    """Execute a CLI stage, stream deltas live, and retry on other accounts when that can help.

    Account handling: a resumed CLI session only exists inside the account home that created
    it, so a resume is pinned to ``preferred_slot_id``; if that slot is unavailable or the CLI
    reports the session missing, the stage restarts fresh with ``fresh_prompt`` (the prompt
    carrying the full chat context). Quota/rate/overload/auth errors bench the slot and roll
    over to the next account. A crash, stall or empty answer is retried once (on another
    account when there is one). Every retry yields a delta with ``restart=True``: content the
    stage streamed before it is void.

    Failures raise a typed :class:`StageFailure` (``QuotaLimitError`` for exhausted accounts,
    ``StageExecutionError`` otherwise) with ``kind``, ``fallback_ok`` and ``summary()``.
    A stage that exits 0 without an answer fails with kind ``empty_output``.

    Read-only stages (``readonly_guard``; default: gate/plan modes, see
    :func:`readonly_guard_wanted`) are compared with a git snapshot after every attempt;
    edits are undone and the stage fails with kind ``readonly_violation`` (stray new
    untracked files are just removed). ``rollback_on_retry`` (writing stages) restores the
    stage's starting snapshot before each retry, saving the partial work as a patch under
    ``patch_dir`` (default ``<cwd>/.harness_tree/failed/``; a temporary branch worktree passes
    its chat worktree's, which outlives it); the snapshot is in ``meta['start_snapshot']``.

    Cancel (``cancel_event`` or server shutdown) kills the CLI tree and returns, or raises
    kind ``cancelled`` when ``raise_on_cancel``. ``meta`` receives ``slot_id`` (pin the next
    resume to it), ``attempts``, ``outcome``, ``failure``, ``session_id`` and ``readonly``.

    ``exclude_slot_ids``: accounts that already failed this stage (a caller's earlier
    attempt); other accounts are preferred, these are used only when nothing else is left.
    An unusable ``accounts.json`` raises :class:`accounts.AccountStateError` (a ValueError).
    """
    if not cwd.exists():
        raise FileNotFoundError(f"Working directory does not exist: {cwd}")

    cli_bin = cfg.cli_command_for(stage.provider)
    if shutil.which(cli_bin) is None and not Path(cli_bin).is_file():
        raise FileNotFoundError(
            f"CLI binary '{cli_bin}' for provider '{stage.provider}' not found in PATH"
        )

    if meta is None:
        meta = {}
    meta.setdefault("attempts", [])
    meta["provider"] = stage.provider
    meta["model"] = stage.model
    meta["stage"] = stage.name
    meta["outcome"] = "running"

    guard_on = readonly_guard if readonly_guard is not None else readonly_guard_wanted(cfg, stage, cwd)
    guard_snap: stage_guard.WorktreeSnapshot | None = None
    if guard_on:
        guard_snap, guard_err = stage_guard.take_snapshot(cwd, shared=_is_shared_checkout(cfg, cwd))
        if guard_snap is None and guard_err != "not a git checkout":
            yield StreamDelta(reasoning=f"\n⚠ Read-only check unavailable for {stage.name} ({guard_err})\n")
    write_snap: stage_guard.WorktreeSnapshot | None = None
    if rollback_on_retry and guard_snap is None:
        write_snap, _ = stage_guard.take_snapshot(cwd)
        meta["start_snapshot"] = write_snap

    try:
        yield from _stage_attempts(
            cfg,
            pool,
            stage,
            prompt,
            cwd,
            resume_id=resume_id,
            cancel_event=cancel_event,
            preferred_slot_id=preferred_slot_id,
            fresh_prompt=fresh_prompt,
            meta=meta,
            guard_snap=guard_snap,
            write_snap=write_snap,
            raise_on_cancel=raise_on_cancel,
            avoid_slot_ids={str(x).strip() for x in exclude_slot_ids or () if str(x).strip()},
            patch_dir=patch_dir,
        )
    finally:
        if guard_snap is not None and meta.pop("readonly_pending", False):
            # Closed mid-attempt (client gone, exception): still undo edits the stage made.
            try:
                _check_readonly(guard_snap, meta)
            except Exception:  # pragma: no cover - best effort while unwinding
                log.exception("read-only restore failed for stage %s", stage.name)
        if meta.get("outcome") == "running":
            meta["outcome"] = "aborted"


def _stage_attempts(
    cfg: HarnessConfig,
    pool: AccountPool | None,
    stage: StageConfig,
    prompt: str,
    cwd: Path,
    *,
    resume_id: str,
    cancel_event: threading.Event | None,
    preferred_slot_id: str,
    fresh_prompt: str | None,
    meta: dict[str, Any],
    guard_snap: stage_guard.WorktreeSnapshot | None,
    write_snap: stage_guard.WorktreeSnapshot | None,
    raise_on_cancel: bool,
    avoid_slot_ids: set[str] | None = None,
    patch_dir: Path | None = None,
) -> Iterator[StreamDelta]:
    provider = stage.provider.strip().lower()
    registered_slots = pool.list_slots(provider=stage.provider) if pool is not None else []
    use_pool = pool is not None and len(registered_slots) > 0
    # Every account once, plus one fresh restart after a resume miss, one soft retry
    # (crash/stall/empty answer) and one retry of a transient spawn failure.
    max_attempts = (len(registered_slots) if use_pool else 1) + 3
    excluded_ids: set[str] = set()
    # Accounts that failed softly (crash/stall/empty, or a caller's earlier attempt): avoided
    # while another account is free, used again when nothing else is left.
    soft_failed_ids: set[str] = set(avoid_slot_ids or ())
    active_resume_id = resume_id
    if stage.provider == "agy" and stage.mode != "gate":
        prompt = prompt + _MEDIA_RULE
        if fresh_prompt:
            fresh_prompt = fresh_prompt + _MEDIA_RULE
    active_prompt = prompt
    resume_retry_done = False
    soft_retries_left = 1
    spawn_retries_left = 1
    pinned_slot_id = preferred_slot_id.strip() if preferred_slot_id else ""
    any_output = False
    last_failure: StageFailure | None = None

    media_note = False  # set once a media-budget failure was seen: every later attempt is told

    def _go_fresh() -> None:
        nonlocal active_resume_id, active_prompt, pinned_slot_id
        active_resume_id = ""
        pinned_slot_id = ""
        if fresh_prompt:
            active_prompt = fresh_prompt + (_MEDIA_RETRY_NOTE if media_note else "")

    def _fail(
        kind: str,
        detail: str,
        *,
        slot_id: str,
        rc: int | None,
        attempts: int,
        exc_type: type[StageFailure] = StageExecutionError,
        retry_same: bool | None = None,
    ) -> StageFailure:
        """Build the typed failure (``_final`` records it in ``meta`` right before raising)."""
        return exc_type(
            f"[{stage.provider}] {F.kind_label(kind)}: {F.one_line(F.redact(detail), 600)}",
            kind=kind,
            provider=stage.provider,
            model=stage.model,
            stage_name=stage.name,
            slot_id=slot_id,
            returncode=rc,
            emitted_output=any_output,
            detail=F.redact(detail),
            attempts=attempts,
            retry_same_provider=retry_same,
        )

    def _final(exc: StageFailure) -> StageFailure:
        exc.emitted_output = exc.emitted_output or any_output
        meta["outcome"] = "failed"
        meta["failure"] = exc.as_dict()
        return exc

    def _pick_slot() -> AccountSlot | None:
        if not use_pool or pool is None:
            return None
        if active_resume_id and pinned_slot_id and pinned_slot_id not in excluded_ids:
            # Exclude every other slot so select_slot returns the pinned one only if eligible.
            others = {_slot_id(s) for s in registered_slots if _slot_id(s) != pinned_slot_id}
            slot = pool.select_slot(
                stage.provider,
                allow_reserve=cfg.allow_reserve_accounts,
                exclude_ids=others | excluded_ids,
            )
            if slot is not None:
                return slot
            _go_fresh()  # the account that owns this conversation is benched or gone
        slot = pool.select_slot(
            stage.provider,
            allow_reserve=cfg.allow_reserve_accounts,
            exclude_ids=excluded_ids | soft_failed_ids,
        )
        if slot is None and soft_failed_ids:
            slot = pool.select_slot(
                stage.provider,
                allow_reserve=cfg.allow_reserve_accounts,
                exclude_ids=excluded_ids,
            )
        return slot

    def _has_other_slot() -> bool:
        if not use_pool or pool is None:
            return False
        return pool.select_slot(
            stage.provider, allow_reserve=cfg.allow_reserve_accounts, exclude_ids=excluded_ids
        ) is not None

    for attempt_no in range(1, max_attempts + 1):
        if _cancel_requested(cancel_event):
            break

        slot = _pick_slot()
        if use_pool and slot is None:
            if last_failure is not None:
                raise _final(last_failure)
            raise _final(_fail(
                F.NO_ACCOUNTS,
                _no_slot_detail(pool, stage.provider, registered_slots),
                slot_id="",
                rc=None,
                attempts=attempt_no - 1,
                exc_type=QuotaLimitError,
            ))
        sid = _slot_id(slot)
        meta["slot_id"] = sid

        if write_snap is not None and attempt_no > 1:
            cur_tree = stage_guard.current_tree(write_snap)
            if cur_tree and cur_tree != write_snap.tree:
                saved = stage_guard.save_patch(
                    write_snap, cur_tree, patch_dir or (cwd / ".harness_tree" / "failed"), stage.name
                )
                ok, notes = stage_guard.restore_snapshot(write_snap)
                yield StreamDelta(
                    reasoning=(
                        f"\n↺ [{stage.name}] reset the worktree to the stage start before retrying"
                        + (f" (partial work saved at {saved})" if saved else "")
                        + ("" if ok else f"; ⚠ {'; '.join(notes[:3])}")
                        + "\n"
                    )
                )

        inv = build_cli_invocation(cfg, stage, active_prompt, active_resume_id, cwd=cwd)
        if pool is not None:
            env = pool.build_env(slot, stage.provider)
        else:
            env = os.environ.copy()
        env = scrub_child_env(env)
        if provider == "agy" and slot is not None and slot.home_dir:
            status = ensure_agy_credits_off(Path(env.get("HOME") or slot.home_dir))
            if status != "ok" and status != "written":
                log.warning("agy slot %s settings.json: %s (useG1Credits still forced off via --settings)", sid, status)

        sandbox = readonly_sandbox_mode(cfg, stage)
        ro_home: sandbox_home.SandboxHome | None = None
        if sandbox:
            if _landlock_available():
                # A private HOME, TMPDIR and CLI state copy for this run only: the write block
                # allows nothing else, so the stage leaves nothing behind for a later run.
                try:
                    ro_home = sandbox_home.prepare(
                        sandbox_home.scratch_base(cfg.state_dir), stage.provider, env,
                        resume_id=active_resume_id,
                    )
                    inv.argv = wrap_readonly_sandbox(
                        inv.argv, readonly_sandbox_dirs(cfg, cwd, ro_home.root), require=sandbox == "require"
                    )
                except Exception as exc:  # noqa: BLE001 - whatever broke, this is a sandbox failure
                    # Not only OSError: a failure here must never look like a failed CLI run (the
                    # pipeline would then fall back to an unsandboxed Planner).
                    if ro_home is not None:
                        ro_home.close()
                    raise _final(_fail(
                        F.SANDBOX,
                        f"could not prepare the read-only stage's private home: {type(exc).__name__}: {exc}",
                        slot_id=sid,
                        rc=None,
                        attempts=attempt_no,
                        retry_same=False,
                    ))
                env = ro_home.env
                meta["readonly_sandbox"] = True
            elif sandbox == "require":
                raise _final(_fail(
                    F.SANDBOX,
                    "readonly_sandbox is 'on' but this kernel has no Landlock support "
                    "(set readonly_sandbox: auto to run read-only stages with the after-the-fact check only)",
                    slot_id=sid,
                    rc=None,
                    attempts=attempt_no,
                    retry_same=False,
                ))

        if guard_snap is not None:
            meta["readonly_pending"] = True
        res: _Attempt | None = None
        try:
            res = yield from _run_attempt(
                cfg,
                stage,
                inv,
                cwd,
                env,
                cancel_event,
                resuming_id=active_resume_id,
                label=f"{stage.name}/{stage.provider}/{sid or '-'}",
            )
        finally:
            if ro_home is not None:
                # Only this run's own transcript comes back: the resumed one, or the new session
                # the CLI reported (set only when the run succeeded, as only then it is resumed).
                reported = res.session_id if res is not None else ""
                for note in ro_home.close(session_id=reported):
                    log.warning("stage=%s slot=%s read-only sandbox: %s", stage.name, sid or "-", note)
        assert res is not None
        any_output = any_output or res.emitted_content or res.emitted_reasoning
        record = {
            "attempt": attempt_no,
            "slot_id": sid,
            "resumed": bool(active_resume_id),
            "rc": res.returncode,
            "duration_s": round(res.duration_s, 1),
            "outcome": "ok" if res.ok else ("cancelled" if res.cancelled else res.kind),
            "detail": F.one_line(F.redact(res.error_text), 300),
        }
        meta["attempts"].append(record)

        # Read-only stages: undo anything the attempt changed, whatever its outcome.
        if guard_snap is not None:
            report, restored, notes = _check_readonly(guard_snap, meta)
            meta.pop("readonly_pending", None)
            if report.violation:
                _log_attempt(stage, sid, attempt_no, res, "readonly-violation")
                detail = report.describe() + ("" if restored else " — restore incomplete: " + "; ".join(notes[:3]))
                yield StreamDelta(reasoning=f"\n🛡 [{stage.name}] read-only stage {report.describe()} → undone\n")
                raise _final(_fail(
                    F.READONLY_VIOLATION,
                    detail,
                    slot_id=sid,
                    rc=res.returncode,
                    attempts=attempt_no,
                    retry_same=False,
                ))
            if report.new_untracked:
                yield StreamDelta(
                    reasoning=f"\n🛡 [{stage.name}] removed stray files from a read-only stage: {report.describe()}\n"
                )
            elif report.error:
                yield StreamDelta(reasoning=f"\n⚠ Read-only check failed for {stage.name}: {report.error}\n")

        if res.cancelled:
            _log_attempt(stage, sid, attempt_no, res, "cancelled")
            break

        if res.ok:
            _log_attempt(stage, sid, attempt_no, res, "done")
            if slot is not None and pool is not None:
                pool.record_turn(stage.provider, sid)
            if res.no_summary:
                yield StreamDelta(reasoning=f"\n(note: {stage.name} finished without a closing summary)\n")
            meta["outcome"] = "ok"
            meta["session_id"] = res.session_id
            meta["content_chars"] = res.content_chars
            return

        kind = res.kind or F.CRASH
        reason = res.error_text or F.kind_label(kind)
        last_failure = _fail(
            kind,
            reason,
            slot_id=sid,
            rc=res.returncode,
            attempts=attempt_no,
            exc_type=QuotaLimitError if kind in (F.QUOTA, F.RATE, F.OVERLOAD) else StageExecutionError,
        )

        # 1. The session to resume is gone: one fresh restart with the full chat context.
        if kind == F.RESUME_MISS and active_resume_id and not resume_retry_done:
            resume_retry_done = True
            _go_fresh()
            _log_attempt(stage, sid, attempt_no, res, "fresh-session")
            yield StreamDelta(
                reasoning=(
                    f"\n⟳ [{stage.provider}] Previous conversation not found on this account "
                    "→ starting a fresh one with the chat history...\n"
                ),
                restart=True,
            )
            continue

        # 2. Account limits: bench (short for throttling/overload) and roll over.
        if kind in (F.QUOTA, F.RATE, F.OVERLOAD):
            if slot is not None and pool is not None:
                _bench(pool, stage.provider, sid, reason, _cooldown_for(cfg, kind), kind)
                excluded_ids.add(sid)
                last_failure = _fail(
                    kind,
                    f"account '{sid}' is benched and no other {stage.provider} account is available: {reason}",
                    slot_id=sid,
                    rc=res.returncode,
                    attempts=attempt_no,
                    exc_type=QuotaLimitError,
                )
                if _has_other_slot():
                    _log_attempt(stage, sid, attempt_no, res, f"bench+rollover({kind})")
                    _go_fresh()  # session ids belong to the previous account home
                    yield StreamDelta(
                        reasoning=(
                            f"\n⟳ [{stage.provider}] Account '{sid}' hit "
                            f"{'quota limit' if kind == F.QUOTA else F.kind_label(kind)} "
                            "→ rolling over to next account...\n"
                        ),
                        restart=True,
                    )
                    continue
                _log_attempt(stage, sid, attempt_no, res, f"bench+fail({kind})")
                raise _final(last_failure)
            _log_attempt(stage, sid, attempt_no, res, f"fail({kind})")
            raise _final(last_failure)

        # 3. Login problems: bench this account, try the next.
        if kind == F.AUTH:
            if slot is not None and pool is not None:
                _bench(pool, stage.provider, sid, reason, _cooldown_for(cfg, kind), kind)
                excluded_ids.add(sid)
                if _has_other_slot():
                    _log_attempt(stage, sid, attempt_no, res, "bench+rollover(auth)")
                    _go_fresh()
                    yield StreamDelta(
                        reasoning=(
                            f"\n⟳ [{stage.provider}] Account '{sid}' auth failed "
                            "→ rolling over to next account...\n"
                        ),
                        restart=True,
                    )
                    continue
            _log_attempt(stage, sid, attempt_no, res, "fail(auth)")
            raise _final(last_failure)

        # 4. Could not start the process (fork EAGAIN under the pids limit...): one delayed retry.
        if kind == F.SPAWN and res.transient_spawn and spawn_retries_left > 0:
            spawn_retries_left -= 1
            _log_attempt(stage, sid, attempt_no, res, "spawn-retry")
            yield StreamDelta(reasoning=f"\n⟳ [{stage.provider}] {reason} → retrying in {_SPAWN_RETRY_DELAY_S:.0f}s...\n")
            if not _sleep_cancellable(_SPAWN_RETRY_DELAY_S, cancel_event):
                break
            continue

        # 5. Crash / stall / empty answer: one retry, on another account when there is one.
        if kind in (F.CRASH, F.STALL, F.EMPTY_OUTPUT) and soft_retries_left > 0:
            soft_retries_left -= 1
            if sid:
                soft_failed_ids.add(sid)
            if _media_budget_error(reason):
                media_note = True  # this and every later fresh start carries the note
            _go_fresh()
            if media_note and _MEDIA_RETRY_NOTE not in active_prompt:
                active_prompt = active_prompt + _MEDIA_RETRY_NOTE
            other = _pick_slot() if use_pool else None
            target = (
                f"account '{_slot_id(other)}'"
                if other is not None and _slot_id(other) != sid
                else "the same account"
            )
            _log_attempt(stage, sid, attempt_no, res, f"retry({kind})")
            yield StreamDelta(
                reasoning=(
                    f"\n⟳ [{stage.provider}] {F.kind_label(kind)} ({F.one_line(F.redact(reason), 160)}) "
                    f"→ retrying once on {target}...\n"
                ),
                restart=True,
            )
            continue

        # 6. Sandbox, timeout, second crash, missing CLI...: the stage fails here.
        _log_attempt(stage, sid, attempt_no, res, f"fail({kind})")
        raise _final(last_failure)

    else:
        # Out of attempts without success or cancel: report the last failure.
        if last_failure is None:
            last_failure = _fail(F.CRASH, "no attempt succeeded", slot_id=str(meta.get("slot_id", "")), rc=None, attempts=max_attempts)
        raise _final(last_failure)

    # Cancelled (cancel_event or server shutdown).
    meta["outcome"] = "cancelled"
    if raise_on_cancel:
        raise StageExecutionError(
            f"[{stage.provider}] cancelled",
            kind=F.CANCELLED,
            provider=stage.provider,
            model=stage.model,
            stage_name=stage.name,
            slot_id=str(meta.get("slot_id", "")),
            emitted_output=any_output,
            fallback_ok=False,
        )
    return


def terminate_all_cli(reason: str = "server shutdown") -> int:
    """Kill every running agent CLI tree (call from the server's SIGTERM/shutdown path)."""
    return procs.terminate_all(reason)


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
            git_cmd("status", "--porcelain=v1", "-z", "-uall"),
            cwd=str(cwd),
            capture_output=True,
            check=False,
            env=git_env(),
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
                git_cmd("reset", "-q", "HEAD", "--", path_a, path_b),
                cwd=str(cwd),
                capture_output=True,
                check=False,
                env=git_env(),
            )
            subprocess.run(
                git_cmd("checkout", "--", path_b),
                cwd=str(cwd),
                capture_output=True,
                check=False,
                env=git_env(),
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
                git_cmd("reset", "-q", "HEAD", "--", path_a),
                cwd=str(cwd),
                capture_output=True,
                check=False,
                env=git_env(),
            )
            _safe_unlink(cwd, path_a)
        else:
            subprocess.run(
                git_cmd("reset", "-q", "HEAD", "--", path_a),
                cwd=str(cwd),
                capture_output=True,
                check=False,
                env=git_env(),
            )
            subprocess.run(
                git_cmd("checkout", "--", path_a),
                cwd=str(cwd),
                capture_output=True,
                check=False,
                env=git_env(),
            )

        if path_a not in seen:
            seen.add(path_a)
            reverted.append(path_a)

    return reverted


__all__ = [
    "ARGV_PROMPT_LIMIT",
    "CliInvocation",
    "QuotaLimitError",
    "READ_ONLY_MODES",
    "StageExecutionError",
    "StageFailure",
    "StreamDelta",
    "agy_session_settings",
    "build_cli_command",
    "build_cli_invocation",
    "classify_error_text",
    "describe_failure",
    "enforce_forbidden_paths",
    "ensure_agy_credits_off",
    "failure_kind_of",
    "is_auth_error",
    "is_quota_or_rate_error",
    "is_resume_not_found_error",
    "normalize_effort_for_cli",
    "readonly_guard_wanted",
    "scrub_child_env",
    "should_fallback",
    "stream_stage",
    "terminate_all_cli",
]
