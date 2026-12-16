"""Command-line interface for Hermes Harness Tree.

The ``accounts`` commands are safe to run while the server is up: they change
accounts.json under the same file lock the server uses, and the server reloads
the file on its next read, so nothing is reverted.
"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .accounts import AccountPool, AccountSlot, format_duration
from .config import HarnessConfig, load_config
from .server import create_server

_FOREVER_S = 10 * 365 * 86400.0
_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhdw]?)\s*$", re.IGNORECASE)
_DURATION_UNITS = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}


def _require_credentials_default() -> bool:
    """Escape hatch: HARNESS_TREE_REQUIRE_CREDENTIALS=0 selects slots even without login files."""
    raw = os.environ.get("HARNESS_TREE_REQUIRE_CREDENTIALS", "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _make_pool(cfg: HarnessConfig, *, require_credentials: bool | None = None) -> AccountPool:
    """The pool the server and the CLI share: slots without a login are never selected."""
    if require_credentials is None:
        require_credentials = _require_credentials_default()
    return AccountPool(
        state_path=cfg.accounts_state_path,
        auth_root=cfg.state_dir,
        cliproxy_url=cfg.cliproxy_url,
        cliproxy_api_key=cfg.cliproxy_api_key,
        require_credentials=require_credentials,
    )


def _resolve_account_slot(pool: AccountPool, provider: str, slot_id: str) -> AccountSlot | None:
    """Unmasked slot for interactive login (works for benched slots and slots without a login)."""
    return pool.get_slot(provider, slot_id)


def parse_duration(text: str) -> float:
    """Seconds from '3600', '90s', '15m', '6h', '2d', '1w' or 'forever'."""
    raw = str(text).strip().lower()
    if raw in ("forever", "indefinite", "indefinitely", "permanent"):
        return _FOREVER_S
    match = _DURATION_RE.match(raw)
    if not match:
        raise argparse.ArgumentTypeError(
            f"invalid duration {text!r} (use e.g. 3600, 90s, 15m, 6h, 2d, 1w, forever)"
        )
    return float(match.group(1)) * _DURATION_UNITS[match.group(2)]


def _slot_record(pool: AccountPool, provider: str, slot_id: str) -> dict[str, Any] | None:
    for rec in pool.list_slots(provider=provider):
        if rec.get("id") == slot_id.strip():
            return rec
    return None


def _status_cell(rec: dict[str, Any]) -> str:
    status = str(rec.get("status") or "?")
    if status == "benched":
        return f"benched {format_duration(float(rec.get('bench_remaining_s') or 0))}"
    return status


def _status_line(rec: dict[str, Any]) -> str:
    return f"{rec.get('provider')}/{rec.get('id')}: {_status_cell(rec)} - {rec.get('status_detail') or ''}".rstrip(" -")


def _print_pool_notes(pool: AccountPool) -> None:
    copies = pool.quarantined_copies()
    if copies:
        print(
            f"Note: {len(copies)} unreadable copy(ies) of {pool.state_path.name} kept aside: "
            + ", ".join(p.name for p in copies[-3:]),
            file=sys.stderr,
        )


def _pool_summary(records: list[dict[str, Any]]) -> str:
    by_provider: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_provider.setdefault(str(rec.get("provider", "?")), []).append(rec)
    parts = []
    for provider in sorted(by_provider):
        recs = by_provider[provider]
        ready = sum(1 for r in recs if r.get("status") == "ready" and not r.get("reserve"))
        parts.append(f"{provider} {ready}/{len(recs)} ready")
    return ", ".join(parts) if parts else "no slots (CLIs use the host login)"


# ------------------------------------------------------------------ serve


def _child_session_leaders() -> list[int]:
    """Direct children that run in their own session (the provider CLIs the runner starts)."""
    me = os.getpid()
    found: list[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return found
    for name in entries:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8", errors="replace") as handle:
                raw = handle.read()
            rest = raw.rsplit(")", 1)[1].split()
            state, ppid, pgrp, sid = rest[0], int(rest[1]), int(rest[2]), int(rest[3])
        except (OSError, IndexError, ValueError):
            continue
        pid = int(name)
        if ppid == me and pgrp == pid and sid == pid and state != "Z":
            found.append(pid)
    return found


def _terminate_child_sessions(grace_s: float = 5.0) -> int:
    """SIGTERM every CLI process group we started, then SIGKILL what is left after ``grace_s``."""
    leaders = _child_session_leaders()
    for pid in leaders:
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + max(0.0, grace_s)
    while leaders and time.monotonic() < deadline:
        alive = set(_child_session_leaders())
        leaders = [pid for pid in leaders if pid in alive]
        if leaders:
            time.sleep(0.1)
    for pid in leaders:
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
    return len(leaders)


def _make_non_dumpable() -> str:
    """prctl(PR_SET_DUMPABLE, 0): agent CLIs run as the same uid and must not read this
    process's memory or /proc/<pid>/environ. Children get a normal dumpable flag back when they
    exec. ``HARNESS_TREE_DUMPABLE=1`` skips it.

    This does not hide values the container itself was started with: under ``init: true``,
    docker-init (PID 1, same uid) holds that environment and stays readable. Hence the compose
    file passes only the API key's SHA-256, and a cliproxy key there is readable by agents."""
    if os.environ.get("HARNESS_TREE_DUMPABLE", "").strip().lower() in ("1", "true", "yes", "on"):
        return "skipped (HARNESS_TREE_DUMPABLE=1)"
    if not sys.platform.startswith("linux"):
        return "not linux"
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        pr_set_dumpable = 4
        if libc.prctl(pr_set_dumpable, 0, 0, 0, 0) != 0:
            return f"prctl failed (errno {ctypes.get_errno()})"
    except (OSError, AttributeError) as exc:
        return f"prctl unavailable ({exc})"
    return "ok"


def _cmd_serve(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    if getattr(args, "host", None):
        cfg.host = str(args.host)
    if getattr(args, "port", None) is not None:
        cfg.port = int(args.port)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    dumpable = _make_non_dumpable()
    if dumpable != "ok":
        logging.getLogger(__name__).warning("server process stays dumpable: %s", dumpable)
    pool = _make_pool(cfg)
    server = create_server(cfg, pool=pool)
    bound_host, bound_port = server.server_address[:2]
    model_ids = [m["id"] for m in server.orchestrator.list_models()]
    try:
        accounts_line = _pool_summary(pool.list_slots())
    except ValueError as exc:
        accounts_line = f"UNUSABLE - {exc}"

    if cfg.api_key:
        auth_line = "enabled (Bearer)"
    elif cfg.api_key_sha256:
        auth_line = "enabled (Bearer, key hash only)"
    else:
        auth_line = "disabled"
    isolation = (
        f"per-chat worktrees in {cfg.resolved_worktree_root}, land_mode={cfg.land_mode}"
        if cfg.worktree_isolation
        else "off (all chats share the workspace)"
    )
    print(
        f"Hermes Harness Tree listening on http://{bound_host}:{bound_port}\n"
        f"  workspace : {cfg.workspace_dir}\n"
        f"  isolation : {isolation}\n"
        f"  fan-out   : {cfg.exec_fanout} (max {cfg.exec_fanout_max} parallel Executors)\n"
        f"  state_dir : {cfg.state_dir}\n"
        f"  accounts  : {accounts_line}\n"
        f"  auth      : {auth_line}\n"
        f"  models    : {', '.join(model_ids)}",
        flush=True,
    )

    def _handle_stop(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        # Let the orchestrator cancel running turns cleanly if it knows how, then make
        # sure no provider CLI outlives the server.
        stop_turns = getattr(server.orchestrator, "shutdown", None)
        if callable(stop_turns):
            try:
                stop_turns(timeout_s=8.0)
            except Exception:  # pragma: no cover - best effort on the way out
                logging.getLogger(__name__).exception("orchestrator shutdown failed")
        killed = _terminate_child_sessions(grace_s=5.0)
        if killed:
            logging.getLogger(__name__).warning("killed %d leftover CLI process group(s)", killed)
        server.server_close()
    return 0


# ------------------------------------------------------------------ accounts


def _cmd_accounts_list(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    provider = getattr(args, "provider", None) or None
    records = pool.list_slots(provider=provider)

    if getattr(args, "as_json", False):
        print(json.dumps(records, indent=2))
        return 0

    _print_pool_notes(pool)
    if not records:
        scope = f" for provider '{provider}'" if provider else ""
        print(f"No account slots configured{scope}.")
        return 0

    header = (
        f"{'PROVIDER':<9} {'SLOT ID':<16} {'PRIO':>4} {'RES':<3} "
        f"{'TURNS':>5} {'STATUS':<16} DETAIL"
    )
    print(header)
    print("-" * len(header))
    for rec in records:
        detail = str(rec.get("status_detail") or "")
        label = str(rec.get("label") or "").strip()
        proxy = str(rec.get("proxy_url") or "").strip()
        extras = " | ".join(part for part in (label, proxy) if part)
        if extras:
            detail = f"{detail} [{extras}]" if detail else f"[{extras}]"
        print(
            f"{str(rec.get('provider', '')):<9} "
            f"{str(rec.get('id', '')):<16} "
            f"{int(rec.get('priority', 10)):>4} "
            f"{'yes' if rec.get('reserve') else 'no':<3} "
            f"{int(rec.get('turns_used', 0)):>5} "
            f"{_status_cell(rec):<16} "
            f"{detail}"
        )
    print(f"\n{_pool_summary(records)}")
    return 0


def _cmd_accounts_add(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    try:
        existed = pool.get_slot(args.provider, args.slot_id) is not None
    except ValueError as exc:
        # accounts.json is unusable; adding a slot writes a fresh valid file.
        print(f"Note: {exc}", file=sys.stderr)
        existed = False
    added = pool.add_slot(
        args.provider,
        args.slot_id,
        label=args.label,
        home_dir=args.home_dir,
        proxy_url=args.proxy,
        api_base_url=args.api_base_url,
        api_key=args.api_key,
        priority=args.priority,
        reserve=args.reserve,
    )
    verb = "Updated" if existed else "Added"
    print(f"{verb} account slot '{added.id}' for provider '{added.provider}'.")
    if added.home_dir:
        print(f"  home_dir: {added.home_dir}")
    rec = _slot_record(pool, added.provider, added.id)
    if rec is not None:
        print(f"  {_status_line(rec)}")
    return 0


def _save_setup_token(home_dir: str, token: str) -> Path:
    """Store a `claude setup-token` token as <home>/.oauth-token (0600, atomic)."""
    home = Path(home_dir)
    home.mkdir(parents=True, exist_ok=True)
    target = home / ".oauth-token"
    fd, tmp_name = tempfile.mkstemp(prefix=".oauth-token.", suffix=".tmp", dir=str(home))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(token + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return target


def _cmd_accounts_login(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    slot = _resolve_account_slot(pool, args.provider, args.slot_id)
    if slot is None:
        print(
            f"Error: account slot '{args.slot_id}' for provider '{args.provider}' not found. "
            f"Run 'accounts add {args.provider} {args.slot_id}' first.",
            file=sys.stderr,
        )
        return 1

    provider = slot.provider
    setup_token = bool(getattr(args, "setup_token", False))
    if setup_token and provider != "claude":
        print("Error: --setup-token only applies to claude slots.", file=sys.stderr)
        return 1
    cli_bin = cfg.cli_command_for(provider)
    if shutil.which(cli_bin) is None and not Path(cli_bin).is_file():
        print(
            f"Error: CLI binary '{cli_bin}' for provider '{provider}' not found in PATH.",
            file=sys.stderr,
        )
        return 1

    env = pool.build_env(slot, provider)
    headless = not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY")

    if provider == "claude":
        cmd = [cli_bin, "setup-token"] if setup_token else [cli_bin, "auth", "login"]
    elif provider == "agy":
        cmd = [cli_bin, "login", "--no-browser"] if headless else [cli_bin, "login"]
    elif provider == "codex":
        cmd = [cli_bin, "login", "--device-auth"] if headless else [cli_bin, "login"]
    else:
        print(f"Error: unsupported provider '{provider}' for interactive login.", file=sys.stderr)
        return 1

    home_dir = slot.home_dir or env.get("HOME", "")
    if home_dir:
        Path(home_dir).mkdir(parents=True, exist_ok=True)
    if not slot.home_dir:
        print("Warning: this slot has no home_dir, so the login goes to the default home.", file=sys.stderr)

    print(
        f"Starting interactive login for '{provider}' slot '{slot.id}' "
        f"(home_dir={home_dir})...",
        flush=True,
    )
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0 and provider == "codex" and "--device-auth" in cmd:
        print("Retrying codex login without --device-auth...", flush=True)
        proc = subprocess.run([cli_bin, "login"], env=env, check=False)
    if proc.returncode != 0:
        return int(proc.returncode)

    if setup_token:
        if not slot.home_dir:
            print("Error: cannot store a setup-token for a slot without home_dir.", file=sys.stderr)
            return 1
        token = getpass.getpass("Paste the token printed above (input hidden): ").strip()
        if not token or any(ch.isspace() for ch in token):
            print("Error: no token stored (empty or contains spaces).", file=sys.stderr)
            return 1
        saved = _save_setup_token(slot.home_dir, token)
        print(f"Saved the token to {saved} (mode 600).")

    rec = _slot_record(pool, provider, slot.id)
    if rec is not None and rec.get("credentials_state") == "ok":
        current = pool.get_slot(provider, slot.id)
        # A fresh login fixes a rejected login, not a quota bench.
        if current is not None and (current.auth_failed_cred or current.bench_kind == "auth"):
            pool.unbench_slot(provider, slot.id)
            rec = _slot_record(pool, provider, slot.id)
    if rec is not None:
        print(_status_line(rec))
        if rec.get("status") == "benched":
            print(f"Still benched. To use it now: accounts unbench {provider} {slot.id}")
    return 0


def _not_found(args: argparse.Namespace) -> int:
    print(
        f"Error: account slot '{args.slot_id}' for provider '{args.provider}' not found.",
        file=sys.stderr,
    )
    return 1


def _cmd_accounts_switch(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    if not pool.switch_preferred(args.provider, args.slot_id):
        return _not_found(args)
    print(f"Switched preferred '{args.provider}' account to '{args.slot_id}'.")
    rec = _slot_record(pool, args.provider, args.slot_id)
    if rec is not None and not rec.get("selectable"):
        print(f"Warning: {_status_line(rec)}", file=sys.stderr)
    return 0


def _cmd_accounts_bench(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    cooldown = float(args.cooldown)
    if not pool.bench_slot(
        args.provider,
        args.slot_id,
        args.reason or "manual bench",
        cooldown_s=cooldown,
        kind="manual",
        strict=True,
    ):
        return _not_found(args)
    print(f"Benched '{args.provider}' slot '{args.slot_id}' for {format_duration(cooldown)}.")
    return 0


def _cmd_accounts_unbench(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    if not pool.unbench_slot(args.provider, args.slot_id):
        return _not_found(args)
    print(f"Unbenched '{args.provider}' slot '{args.slot_id}'.")
    rec = _slot_record(pool, args.provider, args.slot_id)
    if rec is not None and not rec.get("selectable"):
        print(f"Warning: {_status_line(rec)}", file=sys.stderr)
    return 0


def _cmd_accounts_remove(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    slot = pool.get_slot(args.provider, args.slot_id)
    if slot is None or not pool.remove_slot(args.provider, args.slot_id):
        return _not_found(args)
    print(f"Removed '{args.provider}' slot '{args.slot_id}' from the pool.")
    if slot.home_dir:
        print(f"  Its login files were kept in {slot.home_dir}.")
    return 0


def _add_config_arg(parser: argparse.ArgumentParser, *, suppress_default: bool = False) -> None:
    kwargs: dict[str, Any] = {
        "metavar": "PATH",
        "help": "Path to YAML or JSON harness config file.",
    }
    if suppress_default:
        kwargs["default"] = argparse.SUPPRESS
    parser.add_argument("--config", **kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness-tree",
        description="Hermes Harness Tree — multi-provider Agent Tree orchestration server & CLI.",
    )
    _add_config_arg(parser, suppress_default=False)

    subparsers = parser.add_subparsers(dest="command", required=True)

    # serve
    serve_p = subparsers.add_parser("serve", help="Start the OpenAI-compatible SSE HTTP server.")
    _add_config_arg(serve_p, suppress_default=True)
    serve_p.add_argument("--host", default=None, help="Bind host override.")
    serve_p.add_argument("--port", type=int, default=None, help="Bind port override.")
    serve_p.set_defaults(handler=_cmd_serve)

    # accounts
    acc_p = subparsers.add_parser(
        "accounts",
        help="Manage isolated provider account slots (safe while the server runs).",
    )
    _add_config_arg(acc_p, suppress_default=True)
    acc_sub = acc_p.add_subparsers(dest="accounts_command", required=True)

    list_p = acc_sub.add_parser("list", help="List account slots with their real status.")
    _add_config_arg(list_p, suppress_default=True)
    list_p.add_argument("--provider", default=None, help="Filter by provider (codex, agy, claude).")
    list_p.add_argument("--json", dest="as_json", action="store_true", help="Output raw JSON.")
    list_p.set_defaults(handler=_cmd_accounts_list)

    add_p = acc_sub.add_parser(
        "add",
        help="Register a slot, or update one (options left out keep their current value).",
    )
    _add_config_arg(add_p, suppress_default=True)
    add_p.add_argument("provider", help="CLI provider name (codex, agy, claude).")
    add_p.add_argument("slot_id", help="Unique slot identifier within the provider.")
    add_p.add_argument("--label", default=None, help="Human-readable label.")
    add_p.add_argument("--proxy", default=None, help="HTTP/SOCKS proxy URL for this slot.")
    add_p.add_argument("--priority", type=int, default=None, help="Selection priority (lower runs first; new slots: 10).")
    add_p.add_argument(
        "--reserve",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reserve-only slot (used only when reserves are allowed).",
    )
    add_p.add_argument("--home-dir", default=None, help="Optional custom isolated HOME directory.")
    add_p.add_argument("--api-base-url", default=None, help="Optional custom API base URL.")
    add_p.add_argument("--api-key", default=None, help="Optional API key for this slot.")
    add_p.set_defaults(handler=_cmd_accounts_add)

    login_p = acc_sub.add_parser("login", help="Run interactive CLI login inside a slot's isolated home.")
    _add_config_arg(login_p, suppress_default=True)
    login_p.add_argument("provider", help="CLI provider name (codex, agy, claude).")
    login_p.add_argument("slot_id", help="Slot identifier.")
    login_p.add_argument(
        "--setup-token",
        action="store_true",
        help="claude only: run 'claude setup-token' and store the long-lived token in the slot.",
    )
    login_p.set_defaults(handler=_cmd_accounts_login)

    switch_p = acc_sub.add_parser("switch", help="Make a slot the provider's first choice.")
    _add_config_arg(switch_p, suppress_default=True)
    switch_p.add_argument("provider", help="CLI provider name.")
    switch_p.add_argument("slot_id", help="Slot identifier.")
    switch_p.set_defaults(handler=_cmd_accounts_switch)

    bench_p = acc_sub.add_parser("bench", help="Take a slot out of rotation for a while.")
    _add_config_arg(bench_p, suppress_default=True)
    bench_p.add_argument("provider", help="CLI provider name.")
    bench_p.add_argument("slot_id", help="Slot identifier.")
    bench_p.add_argument(
        "--cooldown",
        type=parse_duration,
        default=3600.0,
        help="How long: seconds or 90s, 15m, 6h, 2d, 1w, forever (default 1h).",
    )
    bench_p.add_argument("--reason", default="manual bench", help="Bench reason.")
    bench_p.set_defaults(handler=_cmd_accounts_bench)

    unbench_p = acc_sub.add_parser("unbench", help="Return a slot to rotation now.")
    _add_config_arg(unbench_p, suppress_default=True)
    unbench_p.add_argument("provider", help="CLI provider name.")
    unbench_p.add_argument("slot_id", help="Slot identifier.")
    unbench_p.set_defaults(handler=_cmd_accounts_unbench)

    remove_p = acc_sub.add_parser("remove", help="Drop a slot from the pool (keeps its login files).")
    _add_config_arg(remove_p, suppress_default=True)
    remove_p.add_argument("provider", help="CLI provider name.")
    remove_p.add_argument("slot_id", help="Slot identifier.")
    remove_p.set_defaults(handler=_cmd_accounts_remove)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path = getattr(args, "config", None)
    try:
        cfg = load_config(Path(config_path) if config_path else None)
    except Exception as exc:
        print(f"Error loading config: {exc}", file=sys.stderr)
        return 1

    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    if handler is not _cmd_serve:
        # CLI runs print their own results; only surface real problems from the pool.
        logging.basicConfig(level=logging.ERROR, format="%(levelname)s: %(message)s")
    try:
        return int(handler(args, cfg))
    except (KeyError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
