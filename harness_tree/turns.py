"""One running turn per chat: attach/replay for client retries, busy/stop/status answers, and
clean cancellation when the client goes away.

Each chat completion runs on its own worker thread and its deltas are buffered, so the HTTP
request only *watches* the turn:

* a client retry of the very same turn (same chat, same messages) attaches to the running or
  just-finished turn and replays its output from the start instead of starting a second tree;
  a turn that ended by being cancelled is not replayed: the retry starts a new run, which
  resumes it from the last finished stage;
* ``continue`` while the chat's turn still runs (the stream was cut, the agents are healthy)
  attaches to that run instead of killing it;
* a different message while a turn runs is answered at once ("still working on Stage 3/4 ·
  Executor"), never queued behind it and never killing it; ``stop`` cancels the running turn,
  ``status`` reports it;
* when the last watcher disconnects (Stop pressed, stream cut), the turn is cancelled after
  ``detach_grace_s`` unless a retry re-attaches first (``detach_policy: finish`` lets it finish
  in the background instead); cancelling kills the stage's CLI process group, so nothing is
  left running, and the run's answer ends with one line saying where it stopped;
* on shutdown every running turn is stopped and recorded as interrupted, so the next message
  can resume it from the last finished stage.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from .config import HarnessConfig
from .pipeline import (
    CONTINUE_ANSWERS,
    STATUS_ANSWERS,
    STOP_ANSWERS,
    HarnessOrchestrator,
    _normalize_answer,
    last_user_text,
    turn_fingerprint,
)
from .projectors import StreamDelta

_STOP_WAIT_S = 90.0
_REAP_INTERVAL_S = 1.0


@dataclass
class TurnRun:
    key: str
    fingerprint: str
    model: str
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started: float = field(default_factory=time.monotonic)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    deltas: list[StreamDelta] = field(default_factory=list)
    cond: threading.Condition = field(default_factory=threading.Condition)
    done: bool = False
    finished_at: float = 0.0
    subscribers: int = 0
    detached_at: float = 0.0
    thread: threading.Thread | None = None
    ended_cancelled: bool = False  # finished because it was cancelled (stop, detach, shutdown)

    def minutes(self) -> int:
        return int(max(0.0, time.monotonic() - self.started) // 60)


class TurnManager:
    """Owns every running chat turn of one harness process."""

    def __init__(self, orchestrator: HarnessOrchestrator, cfg: HarnessConfig) -> None:
        self.orchestrator = orchestrator
        self.cfg = cfg
        self._lock = threading.Lock()
        self._runs: dict[str, TurnRun] = {}
        self._closing = False
        self._reaper = threading.Thread(target=self._reap_loop, daemon=True, name="harness-turn-reaper")
        self._reaper.start()

    # ------------------------------------------------------------------ public API

    def open(
        self,
        key: str,
        model: str,
        messages: list[dict[str, Any]],
        chat_role: str = "",
    ) -> tuple[TurnRun | None, str]:
        """Start or attach to the chat's turn. Returns ``(run, "")`` or ``(None, direct_reply)``.

        A returned run has one subscriber registered; call :meth:`release` when done watching.
        """
        key = key or f"anon-{uuid.uuid4().hex[:12]}"
        fingerprint = turn_fingerprint(model, messages)
        norm = _normalize_answer(last_user_text(messages))
        deadline = time.monotonic() + _STOP_WAIT_S
        while True:
            with self._lock:
                if self._closing:
                    return None, "The harness is restarting; send the message again in a moment."
                run = self._runs.get(key)
                if run is not None and run.fingerprint == fingerprint and run.model == model:
                    if not run.done:
                        return self._attach(run, "attached to its running turn (replay)"), ""
                    if run.ended_cancelled:
                        # A cancelled run is never replayed (its answer has no ending): this
                        # retry starts a new run, which resumes the turn from its last stage.
                        self.orchestrator._log(f"chat={key} retry of a cancelled turn: resuming it")
                    elif time.monotonic() - run.finished_at <= self.cfg.replay_keep_s:
                        return self._attach(run, "attached to its finished turn (replay)"), ""
                waiting: TurnRun | None = None
                if run is not None and not run.done:
                    if norm in STOP_ANSWERS:
                        run.cancel_event.set()
                        waiting = run
                    elif norm in STATUS_ANSWERS:
                        return None, f"⏳ Working: {self._where(run)}. Reply `stop` to cancel it."
                    elif norm in CONTINUE_ANSWERS and not run.cancel_event.is_set():
                        # The stream was cut but the agents are fine: follow the running turn
                        # (its output so far, then the rest) instead of killing and redoing it.
                        return self._attach(run, "`continue` attached to its running turn"), ""
                    elif run.cancel_event.is_set():
                        # Already being cancelled (Stop pressed / nobody reconnected in time):
                        # let it wind down, then run the new message.
                        waiting = run
                    else:
                        return None, (
                            f"⏳ Still working on your previous request ({self._where(run)}). This message "
                            "was not run. Reply `continue` to follow the running turn, `stop` to cancel it, "
                            "or wait for it to finish and send it again."
                        )
                if waiting is None:
                    new_run = TurnRun(key=key, fingerprint=fingerprint, model=model, subscribers=1)
                    self._runs[key] = new_run
                    new_run.thread = threading.Thread(
                        target=self._work,
                        args=(new_run, messages, chat_role),
                        daemon=True,
                        name=f"harness-turn-{key[:24]}",
                    )
                    new_run.thread.start()
                    return new_run, ""
            # Wait (outside the lock) for a cancelled turn to wind down.
            where = self._where(waiting)
            finished = self._wait_done(waiting, max(1.0, deadline - time.monotonic()))
            if norm in STOP_ANSWERS:
                if not finished:
                    return None, f"⏹ Stopping ({where}); the agent is still shutting down."
                return None, f"⏹ Stopped ({where}). {self._end_note(waiting)}"
            if not finished:
                return None, f"⏳ The previous turn ({where}) is still stopping; send the message again in a moment."
            # Loop: the old turn is done, start the new one.

    def stream(self, run: TurnRun, heartbeat_s: float | None = None) -> Iterator[StreamDelta | None]:
        """Every delta of ``run`` from the start; ``None`` when nothing arrived for ``heartbeat_s``."""
        wait_s = max(0.5, float(heartbeat_s or self.cfg.heartbeat_s))
        index = 0
        while True:
            with run.cond:
                if index >= len(run.deltas) and not run.done:
                    run.cond.wait(timeout=wait_s)
                batch = run.deltas[index:]
                index += len(batch)
                finished = run.done and index >= len(run.deltas)
            if not batch and not finished:
                yield None
                continue
            yield from batch
            if finished:
                return

    def release(self, run: TurnRun) -> None:
        """One watcher of ``run`` is gone (finished reading, or the client disconnected)."""
        with self._lock:
            run.subscribers = max(0, run.subscribers - 1)
            if run.subscribers == 0 and not run.done:
                run.detached_at = time.monotonic()
                self.orchestrator._log(
                    f"chat={run.key} client detached mid-turn; "
                    + (
                        f"cancelling in {int(self.cfg.detach_grace_s)} s unless it reconnects"
                        if self.cfg.detach_policy == "cancel"
                        else "the turn keeps running in the background"
                    )
                )

    def active(self) -> list[dict[str, Any]]:
        with self._lock:
            runs = list(self._runs.values())
        return [
            {
                "chat": run.key,
                "model": run.model,
                "running": not run.done,
                "watchers": run.subscribers,
                "minutes": run.minutes(),
                "where": self.orchestrator.turn_status_line(run.key),
            }
            for run in runs
        ]

    def shutdown(self, timeout: float = 8.0) -> None:
        """Stop every running turn (recorded as interrupted) and wait briefly for them to end."""
        with self._lock:
            self._closing = True
            runs = [run for run in self._runs.values() if not run.done]
        self.orchestrator.begin_shutdown()
        for run in runs:
            run.cancel_event.set()
        deadline = time.monotonic() + max(0.0, timeout)
        for run in runs:
            self._wait_done(run, max(0.0, deadline - time.monotonic()))

    # ------------------------------------------------------------------ internals

    def _attach(self, run: TurnRun, why: str) -> TurnRun:
        """Register one more watcher of ``run`` (caller holds ``self._lock``)."""
        run.subscribers += 1
        run.detached_at = 0.0
        self.orchestrator._log(f"chat={run.key} {why}")
        return run

    def _end_note(self, run: TurnRun, *, restarting: bool = False) -> str:
        """What the run left behind (committed? handed to the lander? resumable?)."""
        note_fn = getattr(self.orchestrator, "turn_end_note", None)
        if callable(note_fn):
            try:
                return str(note_fn(run.key, run.run_id, restarting=restarting))
            except Exception:  # noqa: BLE001 - the answer line must always be written
                pass
        later = " once it is back" if restarting else ""
        return f"Nothing was landed. Reply `continue`{later} to resume from the last finished stage."

    def _where(self, run: TurnRun) -> str:
        line = self.orchestrator.turn_status_line(run.key)
        if line and run.minutes() >= 0:
            return line
        return f"{run.minutes()} min"

    @staticmethod
    def _wait_done(run: TurnRun, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        with run.cond:
            while not run.done:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                run.cond.wait(timeout=min(left, 1.0))
        return True

    def _push(self, run: TurnRun, delta: StreamDelta) -> None:
        with run.cond:
            run.deltas.append(delta)
            run.cond.notify_all()

    def _work(self, run: TurnRun, messages: list[dict[str, Any]], chat_role: str) -> None:
        gen = None
        crashed = False
        try:
            gen = self.orchestrator.run_stream(
                run.model,
                messages,
                session_id=run.key if not run.key.startswith("anon-") else "",
                cancel_event=run.cancel_event,
                chat_role=chat_role,
                fingerprint=run.fingerprint,
                run_id=run.run_id,
            )
            for delta in gen:
                self._push(run, delta)
        except Exception as exc:  # noqa: BLE001 - the turn must always end with an answer
            self.orchestrator._log(f"chat={run.key} turn crashed:\n{traceback.format_exc()}")
            crashed = True
            self._push(
                run,
                StreamDelta(content=f"\n\n✗ Harness error ({type(exc).__name__}: {exc}). {self._end_note(run)}"),
            )
        finally:
            if gen is not None:
                try:
                    gen.close()
                except Exception:  # noqa: BLE001
                    pass
            if run.cancel_event.is_set():
                run.ended_cancelled = True
                if self._closing:
                    self._push(
                        run,
                        StreamDelta(
                            content=(
                                "\n\n⚠ The harness is restarting, so this turn stopped. "
                                + self._end_note(run, restarting=True)
                            )
                        ),
                    )
                elif not crashed:
                    # Stop pressed or nobody reconnected in time: the answer still ends with
                    # one clear line (a cancelled stage itself says nothing).
                    try:
                        where = self.orchestrator.turn_status_line(run.key)
                    except Exception:  # noqa: BLE001 - the closing line must always be written
                        where = ""
                    self._push(
                        run,
                        StreamDelta(
                            content=f"\n\n⏹ Stopped{f' ({where})' if where else ''}. {self._end_note(run)}"
                        ),
                    )
            with run.cond:
                run.done = True
                run.finished_at = time.monotonic()
                run.cond.notify_all()

    def _reap_loop(self) -> None:
        while True:
            time.sleep(_REAP_INTERVAL_S)
            now = time.monotonic()
            with self._lock:
                if self._closing:
                    return
                for key, run in list(self._runs.items()):
                    if run.done:
                        if now - run.finished_at > self.cfg.replay_keep_s and run.subscribers <= 0:
                            del self._runs[key]
                        continue
                    if (
                        self.cfg.detach_policy == "cancel"
                        and run.subscribers <= 0
                        and run.detached_at
                        and now - run.detached_at >= self.cfg.detach_grace_s
                        and not run.cancel_event.is_set()
                    ):
                        self.orchestrator._log(f"chat={key} nobody reconnected; cancelling the turn")
                        run.cancel_event.set()
