"""CLI process lifecycle: own process group, descendant tracking, tree kill, live registry.

Every agent CLI runs as the leader of its own session/process group. The tracker also
records descendants by walking ``/proc`` (parent chain and session id), so children that
move to another process group, or are re-parented after their parent exits, are still
killed when the stage ends, is cancelled, stalls, times out, or the server shuts down.

Each spawned tree also gets its own environment marker (``JAVY_HARNESS_RUN=<id>``), which
every process it starts inherits. A daemon that ``setsid()``s and whose parent exits before
the next ``/proc`` poll is re-parented to the container's init and invisible to the parent
chain; the kill also scans ``/proc/*/environ`` for the marker, so ``nohup server &`` or
``setsid sleep … &`` started by an agent tool never outlives its stage.
"""

from __future__ import annotations

import atexit
import errno
import logging
import os
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger("harness_tree.procs")

_PROC = Path("/proc")
_HAS_PROC = _PROC.is_dir() and (_PROC / "self" / "stat").exists()
try:
    _CLK_TCK = int(os.sysconf("SC_CLK_TCK"))
except (ValueError, OSError, AttributeError):
    _CLK_TCK = 100


def _read_stat(pid: int) -> tuple[int, int, int, int, int] | None:
    """``(ppid, pgrp, session, cpu_ticks, starttime)`` for ``pid``, or None if gone."""
    try:
        raw = (_PROC / str(pid) / "stat").read_bytes().decode("utf-8", "replace")
    except OSError:
        return None
    close = raw.rfind(")")
    if close < 0:
        return None
    fields = raw[close + 2 :].split()
    # fields[0] is the state (field 3 in proc(5)), so field N is fields[N - 3].
    try:
        if fields[0] == "Z":
            return None
        ppid = int(fields[1])
        pgrp = int(fields[2])
        session = int(fields[3])
        cpu = int(fields[11]) + int(fields[12])
        start = int(fields[19])
    except (IndexError, ValueError):
        return None
    return ppid, pgrp, session, cpu, start


def _all_pids() -> list[int]:
    try:
        return [int(name) for name in os.listdir(_PROC) if name.isdigit()]
    except OSError:
        return []


def _pid_alive(pid: int, start: int | None) -> bool:
    stat = _read_stat(pid)
    if stat is None:
        return False
    return start is None or stat[4] == start


# Not under the HARNESS_TREE_ prefix (scrubbed from agent environments) and no secret: just an
# id that ties every process of one CLI run (or harness test command) to it.
RUN_MARKER_ENV = "JAVY_HARNESS_RUN"


def new_run_marker() -> str:
    return uuid.uuid4().hex


def marked_pids(marker: str) -> dict[int, int]:
    """``{pid: starttime}`` of every live process whose environment carries ``marker``."""
    if not marker or not _HAS_PROC:
        return {}
    needle = f"{RUN_MARKER_ENV}={marker}".encode()
    me = os.getpid()
    found: dict[int, int] = {}
    for pid in _all_pids():
        if pid == me:
            continue
        try:
            data = (_PROC / str(pid) / "environ").read_bytes()
        except OSError:
            continue  # gone, or another user's process
        if needle not in data or needle not in data.split(b"\0"):
            continue
        st = _read_stat(pid)
        if st is not None:
            found[pid] = st[4]
    return found


def kill_marked(marker: str, grace_s: float = 1.0) -> int:
    """SIGTERM, then SIGKILL, every process carrying ``marker``; returns how many were found."""
    victims = marked_pids(marker)
    if not victims:
        return 0
    for pid, start in victims.items():
        if _pid_alive(pid, start):
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
    deadline = time.monotonic() + max(0.0, grace_s)
    while time.monotonic() < deadline and any(_pid_alive(p, s) for p, s in victims.items()):
        time.sleep(0.05)
    victims.update(marked_pids(marker))  # anything forked meanwhile
    for pid, start in victims.items():
        if _pid_alive(pid, start):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
    return len(victims)


class ProcessTree:
    """A spawned CLI and every process it starts."""

    def __init__(self, proc: subprocess.Popen[Any], label: str = "", marker: str = "") -> None:
        self.proc = proc
        self.label = label
        self.marker = marker  # RUN_MARKER_ENV value every process of this tree inherits
        self.root = proc.pid
        root_stat = _read_stat(self.root) if _HAS_PROC else None
        self.root_start = root_stat[4] if root_stat else None
        # pid -> starttime (guards against PID reuse when killing later)
        self.members: dict[int, int] = {}
        self._cpu_by_pid: dict[int, int] = {}
        self._lock = threading.Lock()
        self.killed = False

    # ------------------------------------------------------------ tracking

    def _root_id_ok(self) -> bool:
        """False once the root's PID belongs to an unrelated process (then our group/session
        ids are gone too: Linux never reuses a PID still used as a process-group/session id)."""
        if not _HAS_PROC or self.root_start is None:
            return True
        st = _read_stat(self.root)
        return st is None or st[4] == self.root_start

    def refresh(self) -> None:
        """Record current descendants (parent chain) and session members of the root."""
        if not _HAS_PROC:
            return
        stats: dict[int, tuple[int, int, int, int, int]] = {}
        for pid in _all_pids():
            st = _read_stat(pid)
            if st is not None:
                stats[pid] = st
        children: dict[int, list[int]] = {}
        for pid, st in stats.items():
            children.setdefault(st[0], []).append(pid)
        found: set[int] = set()
        stack = [self.root]
        with self._lock:
            known = set(self.members)
        # Re-parented orphans we saw before keep their own subtrees in scope.
        stack.extend(pid for pid in known if pid in stats)
        while stack:
            cur = stack.pop()
            for child in children.get(cur, ()):
                if child not in found:
                    found.add(child)
                    stack.append(child)
        if self._root_id_ok():
            for pid, st in stats.items():
                if st[2] == self.root and pid != self.root:
                    found.add(pid)
        with self._lock:
            for pid in found:
                st = stats.get(pid)
                if st is None or pid == os.getpid():
                    continue
                prev = self.members.get(pid)
                if prev is not None and prev != st[4]:
                    continue  # PID reused by an unrelated process
                self.members[pid] = st[4]
                self._cpu_by_pid[pid] = st[3]
            root_st = stats.get(self.root)
            if root_st is not None and (self.root_start is None or root_st[4] == self.root_start):
                self._cpu_by_pid[self.root] = root_st[3]

    def cpu_seconds(self) -> float:
        """CPU time used so far by the tree (live members, last sample for exited ones)."""
        with self._lock:
            return sum(self._cpu_by_pid.values()) / float(_CLK_TCK or 100)

    def live_members(self) -> list[int]:
        with self._lock:
            items = list(self.members.items())
        return [pid for pid, start in items if _pid_alive(pid, start)]

    # ------------------------------------------------------------ killing

    def _signal_all(self, sig: int) -> None:
        if self._root_id_ok():
            try:
                os.killpg(self.root, sig)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if self.proc.poll() is None:
            try:
                self.proc.send_signal(sig)
            except (ProcessLookupError, OSError):
                pass
        with self._lock:
            items = list(self.members.items())
        for pid, start in items:
            if not _pid_alive(pid, start):
                continue
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                pass

    def _anything_alive(self) -> bool:
        if self.proc.poll() is None:
            return True
        return bool(self.live_members())

    def _adopt_marked(self) -> None:
        """Track every process carrying this tree's marker (detached daemons included)."""
        if not self.marker:
            return
        found = marked_pids(self.marker)
        with self._lock:
            for pid, start in found.items():
                prev = self.members.get(pid)
                if prev is None or prev == start:
                    self.members[pid] = start

    def kill(self, grace_s: float = 3.0) -> None:
        """SIGTERM the whole tree, wait ``grace_s``, then SIGKILL what is left; reap the root."""
        try:
            self.refresh()
            self._adopt_marked()
        except Exception:  # pragma: no cover - /proc races
            pass
        if self._anything_alive() or self._group_alive():
            self._signal_all(signal.SIGTERM)
            deadline = time.monotonic() + max(0.0, grace_s)
            while time.monotonic() < deadline:
                if not self._anything_alive() and not self._group_alive():
                    break
                time.sleep(0.05)
            try:
                self._adopt_marked()  # forked while we waited
            except Exception:  # pragma: no cover - /proc races
                pass
            if self._anything_alive() or self._group_alive():
                self._signal_all(signal.SIGKILL)
        try:
            self.proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        except OSError:
            pass
        self.killed = True
        for stream in (self.proc.stdout, self.proc.stderr, self.proc.stdin):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass

    def _group_alive(self) -> bool:
        if not self._root_id_ok():
            return False
        try:
            os.killpg(self.root, 0)
        except ProcessLookupError:
            return False
        except (PermissionError, OSError):
            return False
        # The leader may be a zombie awaiting wait(); that is not a live group member.
        if self.proc.poll() is not None and _HAS_PROC:
            for pid in _all_pids():
                st = _read_stat(pid)
                if st is not None and st[1] == self.root:
                    return True
            return False
        return True


# --------------------------------------------------------------------------- registry

_registry_lock = threading.Lock()
_registry: dict[int, ProcessTree] = {}
_shutting_down = threading.Event()


def register(tree: ProcessTree) -> None:
    with _registry_lock:
        _registry[id(tree)] = tree


def unregister(tree: ProcessTree) -> None:
    with _registry_lock:
        _registry.pop(id(tree), None)


def live_trees() -> list[ProcessTree]:
    with _registry_lock:
        return list(_registry.values())


def shutting_down() -> bool:
    return _shutting_down.is_set()


def terminate_all(reason: str = "shutdown", grace_s: float = 3.0) -> int:
    """Kill every CLI tree the runner started (server shutdown / SIGTERM). Returns the count."""
    _shutting_down.set()
    trees = live_trees()
    for tree in trees:
        log.warning("terminating CLI %s (pid %s): %s", tree.label or "?", tree.root, reason)
        try:
            tree.kill(grace_s)
        except Exception:  # pragma: no cover - best effort during exit
            pass
        unregister(tree)
    return len(trees)


atexit.register(terminate_all, "interpreter exit", 2.0)


# --------------------------------------------------------------------------- spawning

class SpawnError(OSError):
    """Popen failed (fork EAGAIN under the pids limit, E2BIG, ENOMEM, missing binary...)."""

    def __init__(self, message: str, *, err: int = 0, transient: bool = False) -> None:
        super().__init__(err, message)
        self.message = message
        self.transient = transient

    def __str__(self) -> str:
        return self.message


_TRANSIENT_ERRNOS = {errno.EAGAIN, errno.ENOMEM, errno.EMFILE, errno.ENFILE, errno.EINTR}


def spawn(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stdin_text: str | None = None,
    label: str = "",
) -> ProcessTree:
    """Start ``cmd`` as a new session leader with piped stdout/stderr and register it."""
    marker = new_run_marker()
    env = dict(env)
    env[RUN_MARKER_ENV] = marker
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
    except FileNotFoundError:
        raise
    except OSError as exc:
        code = exc.errno or 0
        if code == errno.E2BIG:
            msg = "command line too long for the OS (prompt too large for argv)"
        elif code in _TRANSIENT_ERRNOS:
            msg = f"could not start the CLI ({os.strerror(code)}); the container may be at its process limit"
        else:
            msg = f"could not start the CLI: {exc}"
        raise SpawnError(msg, err=code, transient=code in _TRANSIENT_ERRNOS) from exc
    tree = ProcessTree(proc, label, marker)
    register(tree)
    return tree


def start_daemon_thread(target: Callable[..., Any], *args: Any) -> threading.Thread:
    thread = threading.Thread(target=target, args=args, daemon=True)
    thread.start()
    return thread


# --------------------------------------------------------------------------- concurrency cap

_cap_lock = threading.Lock()
_cap_sem: threading.BoundedSemaphore | None = None
_cap_size = 0


def concurrency_cap(cfg: Any) -> int:
    raw = getattr(cfg, "max_concurrent_cli", None)
    if raw in (None, ""):
        raw = os.environ.get("HARNESS_TREE_MAX_CONCURRENT_CLI", "0")
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


def try_acquire_cli_slot(cfg: Any) -> tuple[threading.BoundedSemaphore | None, bool]:
    """Take a server-wide CLI slot without waiting (``max_concurrent_cli``; 0 = unlimited).

    Returns ``(semaphore_to_release, must_wait)``. ``must_wait`` means every slot is busy:
    call :func:`wait_cli_slot`.
    """
    global _cap_sem, _cap_size
    size = concurrency_cap(cfg)
    if size <= 0:
        return None, False
    with _cap_lock:
        if _cap_sem is None or _cap_size != size:
            _cap_sem = threading.BoundedSemaphore(size)
            _cap_size = size
        sem = _cap_sem
    if sem.acquire(blocking=False):
        return sem, False
    return None, True


def wait_cli_slot(cfg: Any, cancelled: Callable[[], bool]) -> threading.BoundedSemaphore | None:
    """Block until a CLI slot is free; None if ``cancelled()`` turned true meanwhile."""
    while True:
        sem, must_wait = try_acquire_cli_slot(cfg)
        if not must_wait:
            return sem
        if cancelled():
            return None
        with _cap_lock:
            current = _cap_sem
        if current is not None and current.acquire(timeout=0.25):
            return current


__all__ = [
    "RUN_MARKER_ENV",
    "ProcessTree",
    "kill_marked",
    "marked_pids",
    "new_run_marker",
    "SpawnError",
    "concurrency_cap",
    "try_acquire_cli_slot",
    "wait_cli_slot",
    "live_trees",
    "register",
    "shutting_down",
    "spawn",
    "start_daemon_thread",
    "terminate_all",
    "unregister",
]
