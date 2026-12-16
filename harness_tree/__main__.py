"""Command-line interface for Hermes Harness Tree."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .accounts import AccountPool, AccountSlot
from .config import HarnessConfig, load_config
from .server import add_slot_compat, create_server, slot_to_dict


def _make_pool(cfg: HarnessConfig) -> AccountPool:
    return AccountPool(
        state_path=cfg.accounts_state_path,
        auth_root=cfg.state_dir,
        cliproxy_url=cfg.cliproxy_url,
        cliproxy_api_key=cfg.cliproxy_api_key,
    )


def _resolve_account_slot(pool: AccountPool, provider: str, slot_id: str) -> AccountSlot | None:
    """Resolve an unmasked AccountSlot instance for interactive CLI login."""
    provider_norm = provider.strip().lower()
    slot_id_norm = slot_id.strip()

    get_fn = getattr(pool, "get_slot", None)
    if callable(get_fn):
        found = get_fn(provider_norm, slot_id_norm)
        if isinstance(found, AccountSlot):
            return found

    listed = pool.list_slots(provider=provider_norm)
    matching_dict: dict[str, Any] | None = None
    other_ids: set[str] = set()
    for item in listed:
        sid = str(item.get("id", "") if isinstance(item, dict) else getattr(item, "id", ""))
        if sid == slot_id_norm:
            matching_dict = (
                dict(item) if isinstance(item, dict) else slot_to_dict(item, redact_secrets=False)
            )
        elif sid:
            other_ids.add(sid)

    if matching_dict is None:
        return None

    selected = pool.select_slot(provider_norm, allow_reserve=True, exclude_ids=other_ids)
    if selected is not None and getattr(selected, "id", "") == slot_id_norm:
        return selected

    # Fallback for benched slots: read unmasked record from state_path.
    state_path = getattr(pool, "state_path", None)
    if state_path and Path(state_path).is_file():
        try:
            raw = json.loads(Path(state_path).read_text(encoding="utf-8"))
            entries = (
                raw.get("slots", [])
                if isinstance(raw, dict)
                else (raw if isinstance(raw, list) else [])
            )
            for item in entries:
                if (
                    isinstance(item, dict)
                    and str(item.get("provider", "")).strip().lower() == provider_norm
                    and str(item.get("id", "")).strip() == slot_id_norm
                ):
                    return AccountSlot(
                        id=slot_id_norm,
                        provider=provider_norm,
                        label=str(item.get("label", "")),
                        home_dir=str(item.get("home_dir", "")),
                        proxy_url=str(item.get("proxy_url", "")),
                        api_base_url=str(item.get("api_base_url", "")),
                        api_key=str(item.get("api_key", "")),
                        priority=int(item.get("priority", 10)),
                        reserve=bool(item.get("reserve", False)),
                        benched_until=float(item.get("benched_until", 0.0)),
                        last_error=str(item.get("last_error", "")),
                        turns_used=int(item.get("turns_used", 0)),
                    )
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    return AccountSlot(
        id=slot_id_norm,
        provider=provider_norm,
        label=str(matching_dict.get("label", "")),
        home_dir=str(matching_dict.get("home_dir", "")),
        proxy_url=str(matching_dict.get("proxy_url", "")),
        api_base_url=str(matching_dict.get("api_base_url", "")),
        api_key="",
        priority=int(matching_dict.get("priority", 10)),
        reserve=bool(matching_dict.get("reserve", False)),
        benched_until=float(matching_dict.get("benched_until", 0.0)),
        last_error=str(matching_dict.get("last_error", "")),
        turns_used=int(matching_dict.get("turns_used", 0)),
    )


def _cmd_serve(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    if getattr(args, "host", None):
        cfg.host = str(args.host)
    if getattr(args, "port", None) is not None:
        cfg.port = int(args.port)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    server = create_server(cfg)
    bound_host, bound_port = server.server_address[:2]
    model_ids = [m["id"] for m in server.orchestrator.list_models()]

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
        f"  auth      : {'enabled (Bearer)' if cfg.api_key else 'disabled'}\n"
        f"  models    : {', '.join(model_ids)}",
        flush=True,
    )

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        server.server_close()
    return 0


def _cmd_accounts_list(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    provider = getattr(args, "provider", None) or None
    slots = pool.list_slots(provider=provider)
    records = [slot_to_dict(slot, redact_secrets=True) for slot in slots]

    if getattr(args, "as_json", False):
        print(json.dumps(records, indent=2))
        return 0

    if not records:
        scope = f" for provider '{provider}'" if provider else ""
        print(f"No account slots configured{scope}.")
        return 0

    now = time.time()
    header = (
        f"{'PROVIDER':<10} {'SLOT ID':<18} {'PRIO':>4} {'RESERVE':<7} "
        f"{'TURNS':>5} {'STATUS':<14} {'LABEL / PROXY'}"
    )
    print(header)
    print("-" * len(header))
    for rec in records:
        benched_until = float(rec.get("benched_until", 0.0) or 0.0)
        if benched_until > now:
            remaining = int(benched_until - now)
            status = f"benched({remaining}s)"
        else:
            status = "ready"
        detail_parts = [
            str(rec.get("label") or "").strip(),
            str(rec.get("proxy_url") or "").strip(),
        ]
        detail = " | ".join(part for part in detail_parts if part)
        print(
            f"{str(rec.get('provider', '')):<10} "
            f"{str(rec.get('id', '')):<18} "
            f"{int(rec.get('priority', 10)):>4} "
            f"{'yes' if rec.get('reserve') else 'no':<7} "
            f"{int(rec.get('turns_used', 0)):>5} "
            f"{status:<14} "
            f"{detail}"
        )
    return 0


def _cmd_accounts_add(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    added = add_slot_compat(
        pool,
        provider=args.provider,
        slot_id=args.slot_id,
        label=args.label or "",
        home_dir=args.home_dir or "",
        proxy_url=args.proxy or "",
        api_base_url=args.api_base_url or "",
        api_key=args.api_key or "",
        priority=args.priority,
        reserve=bool(args.reserve),
    )
    rec = slot_to_dict(added, redact_secrets=True) if added is not None else {
        "provider": args.provider,
        "id": args.slot_id,
    }
    print(f"Added account slot '{rec.get('id', args.slot_id)}' for provider '{args.provider}'.")
    if rec.get("home_dir"):
        print(f"  home_dir: {rec['home_dir']}")
    return 0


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

    provider = args.provider.strip().lower()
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
        cmd = [cli_bin, "auth", "login"]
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

    print(
        f"Starting interactive login for '{provider}' slot '{args.slot_id}' "
        f"(home_dir={home_dir})...",
        flush=True,
    )
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0 and provider == "codex" and "--device-auth" in cmd:
        print("Retrying codex login without --device-auth...", flush=True)
        proc = subprocess.run([cli_bin, "login"], env=env, check=False)
    return int(proc.returncode)


def _cmd_accounts_switch(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    result = pool.switch_preferred(args.provider, args.slot_id)
    if result is False:
        print(
            f"Error: account slot '{args.slot_id}' for provider '{args.provider}' not found.",
            file=sys.stderr,
        )
        return 1
    print(f"Switched preferred '{args.provider}' account to '{args.slot_id}'.")
    return 0


def _cmd_accounts_bench(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    result = pool.bench_slot(
        args.provider,
        args.slot_id,
        args.reason or "manual bench",
        cooldown_s=float(args.cooldown),
    )
    if result is False:
        print(
            f"Error: account slot '{args.slot_id}' for provider '{args.provider}' not found.",
            file=sys.stderr,
        )
        return 1
    print(
        f"Benched '{args.provider}' slot '{args.slot_id}' for {float(args.cooldown):.0f}s."
    )
    return 0


def _cmd_accounts_unbench(args: argparse.Namespace, cfg: HarnessConfig) -> int:
    pool = _make_pool(cfg)
    result = pool.unbench_slot(args.provider, args.slot_id)
    if result is False:
        print(
            f"Error: account slot '{args.slot_id}' for provider '{args.provider}' not found.",
            file=sys.stderr,
        )
        return 1
    print(f"Unbenched '{args.provider}' slot '{args.slot_id}'.")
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
    acc_p = subparsers.add_parser("accounts", help="Manage isolated provider account slots.")
    _add_config_arg(acc_p, suppress_default=True)
    acc_sub = acc_p.add_subparsers(dest="accounts_command", required=True)

    list_p = acc_sub.add_parser("list", help="List configured account slots.")
    _add_config_arg(list_p, suppress_default=True)
    list_p.add_argument("--provider", default=None, help="Filter by provider (codex, agy, claude).")
    list_p.add_argument("--json", dest="as_json", action="store_true", help="Output raw JSON.")
    list_p.set_defaults(handler=_cmd_accounts_list)

    add_p = acc_sub.add_parser("add", help="Register a new isolated account slot.")
    _add_config_arg(add_p, suppress_default=True)
    add_p.add_argument("provider", help="CLI provider name (codex, agy, claude).")
    add_p.add_argument("slot_id", help="Unique slot identifier within the provider.")
    add_p.add_argument("--label", default="", help="Human-readable label.")
    add_p.add_argument("--proxy", default="", help="HTTP/SOCKS proxy URL for this slot.")
    add_p.add_argument("--priority", type=int, default=10, help="Selection priority (lower runs first).")
    add_p.add_argument("--reserve", action="store_true", help="Mark slot as reserve-only.")
    add_p.add_argument("--home-dir", default="", help="Optional custom isolated HOME directory.")
    add_p.add_argument("--api-base-url", default="", help="Optional custom API base URL.")
    add_p.add_argument("--api-key", default="", help="Optional API key for this slot.")
    add_p.set_defaults(handler=_cmd_accounts_add)

    login_p = acc_sub.add_parser("login", help="Run interactive CLI login inside a slot's isolated home.")
    _add_config_arg(login_p, suppress_default=True)
    login_p.add_argument("provider", help="CLI provider name (codex, agy, claude).")
    login_p.add_argument("slot_id", help="Slot identifier.")
    login_p.set_defaults(handler=_cmd_accounts_login)

    switch_p = acc_sub.add_parser("switch", help="Promote a slot to preferred priority for a provider.")
    _add_config_arg(switch_p, suppress_default=True)
    switch_p.add_argument("provider", help="CLI provider name.")
    switch_p.add_argument("slot_id", help="Slot identifier.")
    switch_p.set_defaults(handler=_cmd_accounts_switch)

    bench_p = acc_sub.add_parser("bench", help="Temporarily bench an account slot.")
    _add_config_arg(bench_p, suppress_default=True)
    bench_p.add_argument("provider", help="CLI provider name.")
    bench_p.add_argument("slot_id", help="Slot identifier.")
    bench_p.add_argument("--cooldown", type=float, default=3600.0, help="Cooldown duration in seconds.")
    bench_p.add_argument("--reason", default="manual bench", help="Bench reason.")
    bench_p.set_defaults(handler=_cmd_accounts_bench)

    unbench_p = acc_sub.add_parser("unbench", help="Clear bench status for an account slot.")
    _add_config_arg(unbench_p, suppress_default=True)
    unbench_p.add_argument("provider", help="CLI provider name.")
    unbench_p.add_argument("slot_id", help="Slot identifier.")
    unbench_p.set_defaults(handler=_cmd_accounts_unbench)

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
    try:
        return int(handler(args, cfg))
    except (KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
