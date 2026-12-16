"""How the harness runs git itself: never with hooks or config an agent could have planted.

Agent CLIs run as the same uid as the harness. Any git config the harness's own git calls read
(the user's ``~/.gitconfig`` or ``$XDG_CONFIG_HOME/git/config``, the repository's ``.git/config``)
is therefore something an agent may have written, and some of it runs commands with the harness's
rights: ``core.hooksPath`` (a ``pre-commit`` hook on the harness's commit, a ``post-checkout`` hook
on ``git worktree add``), ``core.fsmonitor`` (a command on every ``git status``) and more.

Every git command the harness starts therefore

* passes ``-c core.hooksPath=/dev/null -c core.fsmonitor=false`` (command-line config beats every
  config file, the repository's own included), and
* reads its global config from a file no agent can change: ``GIT_CONFIG_GLOBAL`` from the
  environment when this uid can neither write nor replace that file (the root-owned, read-only
  file the image points it at), else ``/dev/null``. ``$XDG_CONFIG_HOME/git/config`` is never read
  while ``GIT_CONFIG_GLOBAL`` is set.

Nothing the harness does needs the user's global config: commit identities are passed in the
environment (``git_author_name`` / ``git_author_email``), and the harness never fetches or pushes.
The system config (``/etc/gitconfig``) stays in effect: it is root-owned.

Stdlib only; imported by ``landing``, ``stage_guard`` and ``runner``.
"""

from __future__ import annotations

import logging
import os
import stat as stat_mod
from collections.abc import Mapping

log = logging.getLogger("harness_tree.gitsafe")

# Command-line config for every git the harness runs (agents' hooks and fsmonitor never run).
SAFE_CONFIG_ARGS: tuple[str, ...] = ("-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false")

_warned: set[str] = set()


def git_cmd(*args: str) -> list[str]:
    """``["git", <safe -c options>, *args]``."""
    return ["git", *SAFE_CONFIG_ARGS, *args]


def _owned_or_writable(path: str, uid: int) -> bool:
    try:
        st = os.stat(path)
    except OSError:
        return True
    return st.st_uid == uid or os.access(path, os.W_OK)


def trusted_global_config(path: str) -> bool:
    """True when ``path`` is a git config file this process (and so no agent) can change.

    The file must be a regular file that this uid neither owns nor may write, in directories
    (up to ``/``) that this uid neither owns nor may write, so it cannot be replaced by a rename
    either. ``/dev/null`` is always fine. Running as root nothing is trusted (root can write all).
    """
    if path == os.devnull:
        return True
    if not path or not os.path.isabs(path):
        return False
    uid = os.geteuid()
    if uid == 0:
        return False
    real = os.path.realpath(path)
    try:
        st = os.stat(real)
    except OSError:
        return False
    if not stat_mod.S_ISREG(st.st_mode) or _owned_or_writable(real, uid):
        return False
    parent = os.path.dirname(real)
    while True:
        if _owned_or_writable(parent, uid):
            return False
        up = os.path.dirname(parent)
        if up == parent:
            return True
        parent = up


def global_config(env: Mapping[str, str] | None = None) -> str:
    """The global git config file for the harness's own git calls (see the module docstring)."""
    source = os.environ if env is None else env
    configured = str(source.get("GIT_CONFIG_GLOBAL", "") or "")
    if configured and trusted_global_config(configured):
        return configured
    if configured and configured not in _warned:
        _warned.add(configured)
        log.warning(
            "GIT_CONFIG_GLOBAL=%s can be changed by this uid (so by any agent): "
            "the harness's own git calls use /dev/null instead", configured,
        )
    return os.devnull


def git_env(extra: Mapping[str, str] | None = None, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment for a harness git command: ``base`` (default ``os.environ``), a safe global
    config, never a credential prompt, then ``extra``."""
    env = dict(os.environ if base is None else base)
    env["GIT_CONFIG_GLOBAL"] = global_config(env)
    env["GIT_TERMINAL_PROMPT"] = "0"
    if extra:
        env.update(extra)
    return env


def global_config_files(env: Mapping[str, str] | None = None) -> list[str]:
    """Files git reads as the global config in ``env`` (default ``os.environ``) for git
    commands that do not go through :func:`git_env`: agent CLIs and the commands they run."""
    source = os.environ if env is None else env
    configured = str(source.get("GIT_CONFIG_GLOBAL", "") or "")
    if configured:
        return [] if configured == os.devnull else [configured]
    files: list[str] = []
    home = str(source.get("HOME", "") or "")
    xdg = str(source.get("XDG_CONFIG_HOME", "") or "")
    if not xdg and home:
        xdg = os.path.join(home, ".config")
    if xdg and os.path.isabs(xdg):
        files.append(os.path.join(xdg, "git", "config"))
    if home and os.path.isabs(home):
        files.append(os.path.join(home, ".gitconfig"))
    return files


__all__ = [
    "SAFE_CONFIG_ARGS",
    "git_cmd",
    "git_env",
    "global_config",
    "global_config_files",
    "trusted_global_config",
]
