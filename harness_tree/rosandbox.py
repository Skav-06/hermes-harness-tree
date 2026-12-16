"""Run a command whose filesystem is read-only except for a few writable directories (Landlock).

Used for read-only agent stages (gate / plan) whose CLI runs without a sandbox of its own
(codex bypasses its bubblewrap sandbox in the container, which cannot create user
namespaces). Landlock needs no privileges and no namespaces: the restriction is applied to
this process and inherited by everything it starts, then this process ``exec``s the CLI (same
pid, same process group), so a prompt-injected Planner cannot write the land queue, another
chat's worktree, the shared repository's ``.git`` or the config, whatever tool it runs.

Usage (the runner builds it; stdlib only, run with ``python3 -I`` by absolute path)::

    python3 -I rosandbox.py [--require] --allow DIR [--allow DIR ...] -- CMD [ARGS...]

Only write-type access is restricted (create, write, truncate, delete, rename, link); reading
and executing stay unrestricted. Without Landlock support (old kernel, seccomp filter) the
command runs unrestricted, unless ``--require`` is given (then exit 126).
"""

from __future__ import annotations

import ctypes
import os
import sys

_SYS_LANDLOCK_CREATE_RULESET = 444  # same number on x86_64 and aarch64 (generic syscall table)
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38

_WRITE_FILE = 1 << 1
_REMOVE_DIR = 1 << 4
_REMOVE_FILE = 1 << 5
_MAKE_CHAR = 1 << 6
_MAKE_DIR = 1 << 7
_MAKE_REG = 1 << 8
_MAKE_SOCK = 1 << 9
_MAKE_FIFO = 1 << 10
_MAKE_BLOCK = 1 << 11
_MAKE_SYM = 1 << 12
_REFER = 1 << 13  # ABI 2
_TRUNCATE = 1 << 14  # ABI 3

EXIT_UNAVAILABLE = 126


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _libc() -> ctypes.CDLL:
    return ctypes.CDLL(None, use_errno=True)


def abi_version() -> int:
    """Landlock ABI version (0 when unavailable)."""
    try:
        libc = _libc()
        libc.syscall.restype = ctypes.c_long
        version = libc.syscall(
            ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET), None, ctypes.c_size_t(0),
            ctypes.c_uint32(_LANDLOCK_CREATE_RULESET_VERSION),
        )
    except (OSError, AttributeError):
        return 0
    return int(version) if version > 0 else 0


def write_access_mask(abi: int) -> int:
    mask = (
        _WRITE_FILE | _REMOVE_DIR | _REMOVE_FILE | _MAKE_CHAR | _MAKE_DIR | _MAKE_REG
        | _MAKE_SOCK | _MAKE_FIFO | _MAKE_BLOCK | _MAKE_SYM
    )
    if abi >= 2:
        mask |= _REFER
    if abi >= 3:
        mask |= _TRUNCATE
    return mask


def restrict_writes(allowed_dirs: list[str]) -> str:
    """Apply the restriction to this process; returns "" on success or why it was not applied."""
    abi = abi_version()
    if abi <= 0:
        return "landlock unavailable"
    libc = _libc()
    libc.syscall.restype = ctypes.c_long
    mask = write_access_mask(abi)
    attr = _RulesetAttr(mask)
    ruleset_fd = libc.syscall(
        ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET), ctypes.byref(attr),
        ctypes.c_size_t(ctypes.sizeof(attr)), ctypes.c_uint32(0),
    )
    if ruleset_fd < 0:
        return f"landlock_create_ruleset failed: {os.strerror(ctypes.get_errno())}"
    try:
        for path in allowed_dirs:
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC | os.O_DIRECTORY)
            except OSError:
                continue  # missing or not a directory: nothing to allow
            try:
                rule = _PathBeneathAttr(mask, fd)
                rc = libc.syscall(
                    ctypes.c_long(_SYS_LANDLOCK_ADD_RULE), ctypes.c_int(ruleset_fd),
                    ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH), ctypes.byref(rule), ctypes.c_uint32(0),
                )
                if rc < 0:
                    return f"landlock_add_rule({path}) failed: {os.strerror(ctypes.get_errno())}"
            finally:
                os.close(fd)
        if libc.prctl(ctypes.c_int(_PR_SET_NO_NEW_PRIVS), ctypes.c_ulong(1), ctypes.c_ulong(0),
                      ctypes.c_ulong(0), ctypes.c_ulong(0)) != 0:
            return f"prctl(NO_NEW_PRIVS) failed: {os.strerror(ctypes.get_errno())}"
        rc = libc.syscall(
            ctypes.c_long(_SYS_LANDLOCK_RESTRICT_SELF), ctypes.c_int(ruleset_fd), ctypes.c_uint32(0)
        )
        if rc < 0:
            return f"landlock_restrict_self failed: {os.strerror(ctypes.get_errno())}"
    finally:
        os.close(ruleset_fd)
    return ""


def main(argv: list[str]) -> int:
    allowed: list[str] = []
    require = False
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            i += 1
            break
        if arg == "--require":
            require = True
        elif arg == "--allow" and i + 1 < len(argv):
            i += 1
            allowed.append(argv[i])
        else:
            print(f"rosandbox: unknown argument {arg!r}", file=sys.stderr)
            return 2
        i += 1
    cmd = argv[i:]
    if not cmd:
        print("rosandbox: no command", file=sys.stderr)
        return 2
    problem = restrict_writes(allowed)
    if problem and require:
        print(f"rosandbox: read-only sandbox required but not applied: {problem}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    try:
        os.execvp(cmd[0], cmd)
    except OSError as exc:
        print(f"rosandbox: cannot run {cmd[0]}: {exc}", file=sys.stderr)
        return 127
    return 127  # pragma: no cover - execvp does not return


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
