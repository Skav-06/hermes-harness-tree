"""Configuration dataclasses and loader for Hermes Harness Tree."""

from __future__ import annotations

import errno
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _default_cli_commands() -> dict[str, str]:
    return {
        "codex": "codex",
        "agy": "agy",
        "claude": "claude",
    }


def _default_pipelines() -> dict[str, list[StageConfig]]:
    return {
        "harness-tree": [
            StageConfig(
                name="Planner",
                provider="codex",
                model="gpt-6.3-astra",
                effort="xhigh",
                mode="plan",
                sandbox="read-only",
                fallback_providers=[
                    {
                        "provider": "agy",
                        "model": "gemini-pro-orchestrator",
                        "effort": "high",
                    },
                    {
                        "provider": "claude",
                        "model": "opus",
                        "effort": "high",
                    },
                ],
            ),
            StageConfig(
                name="Executor",
                provider="agy",
                model="gemini-4-neon-xhigh",
                effort="xhigh",
                mode="exec",
                sandbox="workspace-write",
                extra_settings={"useG1Credits": False},
            ),
            StageConfig(
                name="Reviewer & Tester",
                provider="claude",
                model="opus",
                effort="max",
                mode="review",
                sandbox="workspace-write",
                fallback_providers=[
                    {
                        "provider": "agy",
                        "model": "gemini-pro-orchestrator",
                        "effort": "high",
                    },
                ],
            ),
        ],
    }


def _default_single_models() -> dict[str, StageConfig]:
    return {
        "codex-plan": StageConfig(
            name="Codex Plan",
            provider="codex",
            model="gpt-6.3-astra",
            effort="xhigh",
            mode="plan",
            sandbox="read-only",
        ),
        "codex-exec": StageConfig(
            name="Codex Exec",
            provider="codex",
            model="gpt-6.3-astra",
            effort="high",
            mode="exec",
            sandbox="workspace-write",
        ),
        "agy-neon-xhigh": StageConfig(
            name="Antigravity Neon XHigh",
            provider="agy",
            model="gemini-4-neon-xhigh",
            effort="xhigh",
            mode="exec",
            sandbox="workspace-write",
            extra_settings={"useG1Credits": False},
        ),
        "agy-carbon-medium": StageConfig(
            name="Antigravity Carbon Medium (Q&A)",
            provider="agy",
            model="gemini-4-carbon-medium",
            effort="medium",
            mode="plan",
            sandbox="read-only",
            extra_settings={"useG1Credits": False},
        ),
        "agy-carbon-high": StageConfig(
            name="Antigravity Carbon High",
            provider="agy",
            model="gemini-pro-orchestrator",
            effort="high",
            mode="exec",
            sandbox="workspace-write",
            extra_settings={"useG1Credits": False},
        ),
        "claude-opus": StageConfig(
            name="Claude Opus Max",
            provider="claude",
            model="opus",
            effort="max",
            mode="exec",
            sandbox="workspace-write",
        ),
    }


def _default_stage_timeouts() -> dict[str, float]:
    """Per-stage CLI wall-clock limits (s). Reviews and executors run long; a gate never should."""
    return {"gate": 900.0, "plan": 3600.0, "exec": 5400.0, "review": 5400.0}


STAGE_MODES: tuple[str, ...] = ("gate", "plan", "exec", "review")
DETACH_POLICIES: tuple[str, ...] = ("cancel", "finish")


@dataclass
class StageConfig:
    """Configuration for a single CLI execution stage (or a parallel fan-out group)."""

    name: str
    provider: str
    model: str
    effort: str = "high"
    mode: str = "exec"  # "gate" | "plan" | "exec" | "review"
    sandbox: str = "workspace-write"
    extra_settings: dict[str, Any] = field(default_factory=dict)
    fallback_providers: list[dict[str, str]] = field(default_factory=list)
    branches: list[StageConfig] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_name: str = "Stage") -> StageConfig:
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping for stage config, got {type(data).__name__}")

        stage_name = str(data.get("name") or default_name)

        raw_branches = data.get("branches") or []
        if not isinstance(raw_branches, list):
            raise ValueError("'branches' must be a list of stage mappings")
        branches: list[StageConfig] = [
            cls.from_dict(entry, default_name=f"{stage_name} #{idx + 1}")
            for idx, entry in enumerate(raw_branches)
        ]

        provider = str(data.get("provider", "")).strip()
        model = str(data.get("model", "")).strip()
        if branches:
            if not provider:
                provider = branches[0].provider
            if not model:
                model = branches[0].model
        if not provider or not model:
            raise ValueError("StageConfig requires non-empty 'provider' and 'model' fields")

        extra_settings = data.get("extra_settings") or {}
        if not isinstance(extra_settings, dict):
            raise ValueError("'extra_settings' must be a mapping")

        raw_fallbacks = data.get("fallback_providers") or []
        if not isinstance(raw_fallbacks, list):
            raise ValueError("'fallback_providers' must be a list of mappings")
        fallbacks: list[dict[str, str]] = []
        for entry in raw_fallbacks:
            if not isinstance(entry, dict):
                raise ValueError("Each item in 'fallback_providers' must be a mapping")
            fallbacks.append({str(k): str(v) for k, v in entry.items() if v is not None})

        default_mode = branches[0].mode if branches else "exec"
        effective_mode = str(data.get("mode") or default_mode)
        if branches:
            default_sandbox = branches[0].sandbox
        elif effective_mode in {"plan", "gate"}:
            default_sandbox = "read-only"
        else:
            default_sandbox = "workspace-write"
        default_effort = branches[0].effort if branches else "high"

        return cls(
            name=stage_name,
            provider=provider,
            model=model,
            effort=str(data.get("effort") or default_effort),
            mode=effective_mode,
            sandbox=str(data.get("sandbox") or default_sandbox),
            extra_settings=dict(extra_settings),
            fallback_providers=fallbacks,
            branches=branches,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "provider": self.provider,
            "model": self.model,
            "effort": self.effort,
            "mode": self.mode,
            "sandbox": self.sandbox,
        }
        if self.extra_settings:
            out["extra_settings"] = dict(self.extra_settings)
        if self.fallback_providers:
            out["fallback_providers"] = [dict(fb) for fb in self.fallback_providers]
        if self.branches:
            out["branches"] = [branch.to_dict() for branch in self.branches]
        return out


@dataclass
class HarnessConfig:
    """Top-level configuration for the Hermes Harness Tree server and CLI."""

    host: str = "127.0.0.1"
    port: int = 8320
    api_key: str = ""
    # Hex SHA-256 of the API key: lets the container hold only the hash (agent CLIs run as the
    # same uid and could read a plain key from the server's environment).
    api_key_sha256: str = ""
    workspace_dir: Path = field(default_factory=lambda: Path("/workspace"))
    state_dir: Path = field(default_factory=lambda: Path("/srv/harness-auth"))
    worktree_isolation: bool = False
    # Per-chat worktrees live at <worktree_root>/<slug>; None = <workspace_dir parent>/.hermes-worktrees
    # (= /workspace/.hermes-worktrees for workspace_dir /workspace/v3), always outside the main checkout.
    worktree_root: Path | None = None
    base_branch: str = ""  # "" = branch checked out in workspace_dir
    land_mode: str = "off"  # "auto" | "branch" | "off"
    land_wait_s: float = 240.0
    git_author_name: str = "Hermes Javy Dev"
    git_author_email: str = "hermes-javy-dev@users.noreply.github.com"
    # Planner-driven Executor fan-out: "auto" lets the Planner split a task into 2..exec_fanout_max
    # disjoint work packages that run as parallel Executors; "off" keeps one Executor.
    exec_fanout: str = "off"
    exec_fanout_max: int = 4
    stall_timeout_s: float = 300.0
    # Default CLI wall-clock limit; ``stage_timeouts`` overrides it per stage mode.
    turn_timeout_s: float = 1800.0
    stage_timeouts: dict[str, float] = field(default_factory=_default_stage_timeouts)
    # Extra attempts of the same stage candidate (another account when the runner supports it)
    # after a crash, stall, timeout or empty output, before its fallback providers run.
    stage_retries: int = 1
    # The harness runs ``test_commands`` itself after the Reviewer (in the chat's worktree);
    # failures go back to the Reviewer up to ``test_fix_rounds`` times, then fail the verdict.
    test_timeout_s: float = 1200.0
    test_env: dict[str, str] = field(default_factory=dict)
    test_fix_rounds: int = 1
    # A chat whose landing the lander answers with a content conflict (reason "merge") is rebuilt
    # on exactly the base commit the lander compared against (one commit on top of it, conflicts
    # marked), an Executor resolves the conflicts and the Reviewer checks the result, then it is
    # landed again: up to ``refork_rounds`` times per turn (0 = off: the branch is only pushed).
    refork_rounds: int = 2
    # A client that disconnects mid-turn (Stop, or a cut stream Hermes will retry): after
    # ``detach_grace_s`` without a reconnect the turn is cancelled ("cancel") or left to finish
    # in the background ("finish"); a retry of the same turn attaches and replays its output.
    detach_policy: str = "cancel"
    detach_grace_s: float = 45.0
    replay_keep_s: float = 900.0
    heartbeat_s: float = 10.0
    # Advertised in /v1/models so Hermes sizes its own history against it.
    context_length: int = 1_000_000
    # Main chat (harness_chat_role=main) answers through this read-only model when the
    # pipeline has no gate stage.
    main_gate_model: str = "agy-carbon-medium"
    allow_reserve_accounts: bool = False
    quota_cooldown_s: float = 3600.0
    # Shorter benches for throttling (HTTP 429) and provider overload (529); a rejected login
    # is benched for ``auth_cooldown_s`` (0 = same as quota_cooldown_s).
    rate_limit_cooldown_s: float = 300.0
    overload_cooldown_s: float = 60.0
    auth_cooldown_s: float = 0.0
    # Server-wide cap on agent CLIs running at once (0 = no cap; also HARNESS_TREE_MAX_CONCURRENT_CLI).
    max_concurrent_cli: int = 0
    # Read-only check of gate/plan stages: "auto" (chat worktrees, and the main checkout when
    # worktree_isolation is on), "always", or "off".
    readonly_guard: str = "auto"
    # codex runs with --dangerously-bypass-approvals-and-sandbox (the container is the sandbox;
    # bubblewrap cannot start in it). True brings codex's own --sandbox back.
    codex_native_sandbox: bool = False
    # Kernel-enforced (Landlock) read-only filesystem for read-only stages, so a gate/plan CLI
    # cannot write the workspace, other chats' worktrees, the shared .git, the land queue or the
    # config, whatever its tools run: "auto" (codex stages, whose own sandbox is bypassed; used
    # when the kernel supports it), "on" (every read-only stage; the stage fails when Landlock
    # is unavailable), or "off".
    readonly_sandbox: str = "auto"
    cliproxy_url: str = ""
    cliproxy_api_key: str = ""
    forbidden_prefixes: list[str] = field(default_factory=list)
    test_commands: list[str] = field(default_factory=list)
    cli_commands: dict[str, str] = field(default_factory=_default_cli_commands)
    pipelines: dict[str, list[StageConfig]] = field(default_factory=_default_pipelines)
    single_models: dict[str, StageConfig] = field(default_factory=_default_single_models)
    config_path: Path | None = None

    @property
    def accounts_state_path(self) -> Path:
        return self.state_dir / "accounts.json"

    @property
    def sessions_state_path(self) -> Path:
        return self.state_dir / "sessions.json"

    @property
    def resolved_worktree_root(self) -> Path:
        if self.worktree_root is not None and str(self.worktree_root).strip():
            return self.worktree_root
        return self.workspace_dir.parent / ".hermes-worktrees"

    @property
    def land_queue_dir(self) -> Path:
        return self.state_dir / "land-queue"

    @property
    def turns_state_dir(self) -> Path:
        """Per-chat turn records (stage progress, failures, interrupted turns)."""
        return self.state_dir / "turns"

    def cli_command_for(self, provider: str) -> str:
        return self.cli_commands.get(provider, provider)

    def stage_timeout_for(self, mode: str) -> float:
        """CLI wall-clock limit for a stage of ``mode`` (``turn_timeout_s`` when not configured)."""
        value = self.stage_timeouts.get((mode or "exec").strip().lower()) if self.stage_timeouts else None
        try:
            number = float(value) if value is not None else float(self.turn_timeout_s)
        except (TypeError, ValueError):
            number = float(self.turn_timeout_s)
        return max(0.0, number)

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize non-secret configuration for REST APIs and the Flowchart Studio UI."""
        return {
            "workspace_dir": str(self.workspace_dir),
            "worktree_isolation": self.worktree_isolation,
            "worktree_root": str(self.resolved_worktree_root),
            "base_branch": self.base_branch,
            "land_mode": self.land_mode,
            "land_wait_s": self.land_wait_s,
            "git_author_name": self.git_author_name,
            "git_author_email": self.git_author_email,
            "exec_fanout": self.exec_fanout,
            "exec_fanout_max": self.exec_fanout_max,
            "stall_timeout_s": self.stall_timeout_s,
            "turn_timeout_s": self.turn_timeout_s,
            "stage_timeouts": dict(self.stage_timeouts),
            "stage_retries": self.stage_retries,
            "test_timeout_s": self.test_timeout_s,
            "test_env": dict(self.test_env),
            "test_fix_rounds": self.test_fix_rounds,
            "refork_rounds": self.refork_rounds,
            "detach_policy": self.detach_policy,
            "detach_grace_s": self.detach_grace_s,
            "replay_keep_s": self.replay_keep_s,
            "context_length": self.context_length,
            "main_gate_model": self.main_gate_model,
            "allow_reserve_accounts": self.allow_reserve_accounts,
            "quota_cooldown_s": self.quota_cooldown_s,
            "rate_limit_cooldown_s": self.rate_limit_cooldown_s,
            "overload_cooldown_s": self.overload_cooldown_s,
            "auth_cooldown_s": self.auth_cooldown_s,
            "max_concurrent_cli": self.max_concurrent_cli,
            "readonly_guard": self.readonly_guard,
            "codex_native_sandbox": self.codex_native_sandbox,
            "readonly_sandbox": self.readonly_sandbox,
            "forbidden_prefixes": list(self.forbidden_prefixes),
            "test_commands": list(self.test_commands),
            "pipelines": {
                name: [stage.to_dict() for stage in stages]
                for name, stages in self.pipelines.items()
            },
            "single_models": {
                model_id: stage.to_dict()
                for model_id, stage in self.single_models.items()
            },
        }


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"Cannot parse boolean value from {value!r}")


def _parse_land_mode(value: Any) -> str:
    # Unquoted YAML `off` / `no` load as boolean False.
    if value is False:
        return "off"
    text = str(value).strip().lower()
    if text in {"auto", "branch", "off"}:
        return text
    raise ValueError(f"'land_mode' must be 'auto', 'branch' or 'off', got {value!r}")


def _parse_exec_fanout(value: Any) -> str:
    # Unquoted YAML `off` / `on` load as booleans.
    if value is False:
        return "off"
    if value is True:
        return "auto"
    text = str(value).strip().lower()
    if text in {"auto", "on"}:
        return "auto"
    if text == "off":
        return "off"
    raise ValueError(f"'exec_fanout' must be 'auto' or 'off', got {value!r}")


def _parse_exec_fanout_max(value: Any) -> int:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(f"'exec_fanout_max' must be an integer, got {value!r}") from None
    if not 2 <= number <= 16:
        raise ValueError(f"'exec_fanout_max' must be between 2 and 16, got {number}")
    return number


def _parse_stage_timeouts(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ValueError("'stage_timeouts' must be a mapping of stage mode -> seconds")
    out = _default_stage_timeouts()
    for raw_mode, raw_secs in value.items():
        mode = str(raw_mode).strip().lower()
        if mode not in STAGE_MODES:
            raise ValueError(f"'stage_timeouts' has unknown stage mode {raw_mode!r} (use {', '.join(STAGE_MODES)})")
        try:
            secs = float(raw_secs)
        except (TypeError, ValueError):
            raise ValueError(f"'stage_timeouts.{mode}' must be a number of seconds, got {raw_secs!r}") from None
        if secs < 0:
            raise ValueError(f"'stage_timeouts.{mode}' must be >= 0")
        out[mode] = secs
    return out


def _parse_detach_policy(value: Any) -> str:
    text = str(value).strip().lower()
    if text not in DETACH_POLICIES:
        raise ValueError(f"'detach_policy' must be one of {', '.join(DETACH_POLICIES)}, got {value!r}")
    return text


def _parse_non_negative_int(name: str, value: Any, maximum: int) -> int:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' must be an integer, got {value!r}") from None
    if not 0 <= number <= maximum:
        raise ValueError(f"'{name}' must be between 0 and {maximum}, got {number}")
    return number


def _parse_readonly_guard(value: Any) -> str:
    # Unquoted YAML `off` / `on` load as booleans.
    if value is False:
        return "off"
    if value is True:
        return "always"
    text = str(value).strip().lower()
    if text in {"auto", "always", "off"}:
        return text
    raise ValueError(f"'readonly_guard' must be 'auto', 'always' or 'off', got {value!r}")


def _parse_readonly_sandbox(value: Any) -> str:
    if value is False:
        return "off"
    if value is True:
        return "on"
    text = str(value).strip().lower()
    aliases = {"auto": "auto", "on": "on", "all": "on", "always": "on", "true": "on", "off": "off", "false": "off"}
    if text in aliases:
        return aliases[text]
    raise ValueError(f"'readonly_sandbox' must be 'auto', 'on' or 'off', got {value!r}")


def _parse_sha256_hex(value: Any) -> str:
    text = str(value).strip().lower()
    if text and not re.fullmatch(r"[0-9a-f]{64}", text):
        raise ValueError("'api_key_sha256' must be 64 hex characters (sha256 of the API key)")
    return text


def _parse_optional_path(value: Any) -> Path | None:
    text = str(value).strip() if value is not None else ""
    return Path(text).expanduser() if text else None


def _parse_config_file(path: Path) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    if not raw_text.strip():
        return {}

    suffix = path.suffix.lower()
    if suffix == ".json":
        parsed = json.loads(raw_text)
    else:
        parsed = None
        yaml_errors: list[str] = []

        try:
            from ruamel.yaml import YAML  # type: ignore[import-not-found]

            yaml_loader = YAML(typ="safe")
            parsed = yaml_loader.load(raw_text)
        except ImportError:
            pass
        except Exception as exc:
            yaml_errors.append(f"ruamel.yaml: {exc}")

        if parsed is None and not yaml_errors:
            try:
                import yaml  # type: ignore[import-not-found]

                parsed = yaml.safe_load(raw_text)
            except ImportError:
                pass
            except Exception as exc:
                yaml_errors.append(f"yaml: {exc}")

        if parsed is None:
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError as json_exc:
                if yaml_errors:
                    raise ValueError(
                        f"Failed to parse config file {path}: {'; '.join(yaml_errors)}"
                    ) from json_exc
                raise RuntimeError(
                    f"Config file {path} is not valid JSON and no YAML parser "
                    "(PyYAML or ruamel.yaml) is installed."
                ) from json_exc

    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError(f"Config root in {path} must be a mapping, got {type(parsed).__name__}")
    return parsed


def _apply_dict_config(cfg: HarnessConfig, data: dict[str, Any]) -> None:
    if "host" in data and data["host"] is not None:
        cfg.host = str(data["host"])
    if "port" in data and data["port"] is not None:
        cfg.port = int(data["port"])
    if "api_key" in data and data["api_key"] is not None:
        cfg.api_key = str(data["api_key"])
    if "api_key_sha256" in data and data["api_key_sha256"] is not None:
        cfg.api_key_sha256 = _parse_sha256_hex(data["api_key_sha256"])
    if "workspace_dir" in data and data["workspace_dir"] is not None:
        cfg.workspace_dir = Path(str(data["workspace_dir"])).expanduser()
    if "state_dir" in data and data["state_dir"] is not None:
        cfg.state_dir = Path(str(data["state_dir"])).expanduser()
    if "worktree_isolation" in data and data["worktree_isolation"] is not None:
        cfg.worktree_isolation = _parse_bool(data["worktree_isolation"])
    if "worktree_root" in data:
        cfg.worktree_root = _parse_optional_path(data["worktree_root"])
    if "base_branch" in data and data["base_branch"] is not None:
        cfg.base_branch = str(data["base_branch"]).strip()
    if "land_mode" in data and data["land_mode"] is not None:
        cfg.land_mode = _parse_land_mode(data["land_mode"])
    if "land_wait_s" in data and data["land_wait_s"] is not None:
        cfg.land_wait_s = max(0.0, float(data["land_wait_s"]))
    if "git_author_name" in data and data["git_author_name"] is not None and str(data["git_author_name"]).strip():
        cfg.git_author_name = str(data["git_author_name"]).strip()
    if "git_author_email" in data and data["git_author_email"] is not None and str(data["git_author_email"]).strip():
        cfg.git_author_email = str(data["git_author_email"]).strip()
    if "exec_fanout" in data and data["exec_fanout"] is not None:
        cfg.exec_fanout = _parse_exec_fanout(data["exec_fanout"])
    if "exec_fanout_max" in data and data["exec_fanout_max"] is not None:
        cfg.exec_fanout_max = _parse_exec_fanout_max(data["exec_fanout_max"])
    if "stall_timeout_s" in data and data["stall_timeout_s"] is not None:
        cfg.stall_timeout_s = float(data["stall_timeout_s"])
    if "turn_timeout_s" in data and data["turn_timeout_s"] is not None:
        cfg.turn_timeout_s = float(data["turn_timeout_s"])
    if "stage_timeouts" in data and data["stage_timeouts"] is not None:
        cfg.stage_timeouts = _parse_stage_timeouts(data["stage_timeouts"])
    if "stage_retries" in data and data["stage_retries"] is not None:
        cfg.stage_retries = _parse_non_negative_int("stage_retries", data["stage_retries"], 5)
    if "test_timeout_s" in data and data["test_timeout_s"] is not None:
        cfg.test_timeout_s = max(1.0, float(data["test_timeout_s"]))
    if "test_env" in data and data["test_env"] is not None:
        if not isinstance(data["test_env"], dict):
            raise ValueError("'test_env' must be a mapping of NAME -> value")
        cfg.test_env = {str(k): str(v) for k, v in data["test_env"].items() if str(k).strip()}
    if "test_fix_rounds" in data and data["test_fix_rounds"] is not None:
        cfg.test_fix_rounds = _parse_non_negative_int("test_fix_rounds", data["test_fix_rounds"], 3)
    if "refork_rounds" in data and data["refork_rounds"] is not None:
        cfg.refork_rounds = _parse_non_negative_int("refork_rounds", data["refork_rounds"], 3)
    if "detach_policy" in data and data["detach_policy"] is not None:
        cfg.detach_policy = _parse_detach_policy(data["detach_policy"])
    if "detach_grace_s" in data and data["detach_grace_s"] is not None:
        cfg.detach_grace_s = max(0.0, float(data["detach_grace_s"]))
    if "replay_keep_s" in data and data["replay_keep_s"] is not None:
        cfg.replay_keep_s = max(0.0, float(data["replay_keep_s"]))
    if "heartbeat_s" in data and data["heartbeat_s"] is not None:
        cfg.heartbeat_s = max(1.0, float(data["heartbeat_s"]))
    if "context_length" in data and data["context_length"] is not None:
        cfg.context_length = max(0, int(data["context_length"]))
    if "main_gate_model" in data and data["main_gate_model"] is not None:
        cfg.main_gate_model = str(data["main_gate_model"]).strip()
    if "allow_reserve_accounts" in data and data["allow_reserve_accounts"] is not None:
        cfg.allow_reserve_accounts = _parse_bool(data["allow_reserve_accounts"])
    if "quota_cooldown_s" in data and data["quota_cooldown_s"] is not None:
        cfg.quota_cooldown_s = float(data["quota_cooldown_s"])
    for key in ("rate_limit_cooldown_s", "overload_cooldown_s", "auth_cooldown_s"):
        if key in data and data[key] is not None:
            setattr(cfg, key, max(0.0, float(data[key])))
    if "max_concurrent_cli" in data and data["max_concurrent_cli"] is not None:
        cfg.max_concurrent_cli = _parse_non_negative_int("max_concurrent_cli", data["max_concurrent_cli"], 64)
    if "readonly_guard" in data and data["readonly_guard"] is not None:
        cfg.readonly_guard = _parse_readonly_guard(data["readonly_guard"])
    if "codex_native_sandbox" in data and data["codex_native_sandbox"] is not None:
        cfg.codex_native_sandbox = _parse_bool(data["codex_native_sandbox"])
    if "readonly_sandbox" in data and data["readonly_sandbox"] is not None:
        cfg.readonly_sandbox = _parse_readonly_sandbox(data["readonly_sandbox"])
    if "cliproxy_url" in data and data["cliproxy_url"] is not None:
        cfg.cliproxy_url = str(data["cliproxy_url"])
    if "cliproxy_api_key" in data and data["cliproxy_api_key"] is not None:
        cfg.cliproxy_api_key = str(data["cliproxy_api_key"])

    if "forbidden_prefixes" in data and data["forbidden_prefixes"] is not None:
        if not isinstance(data["forbidden_prefixes"], list):
            raise ValueError("'forbidden_prefixes' must be a list of strings")
        cfg.forbidden_prefixes = [str(item) for item in data["forbidden_prefixes"] if str(item)]

    if "test_commands" in data and data["test_commands"] is not None:
        if not isinstance(data["test_commands"], list):
            raise ValueError("'test_commands' must be a list of strings")
        cfg.test_commands = [str(item) for item in data["test_commands"] if str(item).strip()]

    if "cli_commands" in data and data["cli_commands"] is not None:
        if not isinstance(data["cli_commands"], dict):
            raise ValueError("'cli_commands' must be a mapping")
        for provider, command in data["cli_commands"].items():
            if command is not None and str(command).strip():
                cfg.cli_commands[str(provider)] = str(command).strip()

    # A config file that lists pipelines / single models replaces the built-in presets, so a
    # preset deleted from the file (or in Studio) never comes back on the next start.
    if "pipelines" in data and data["pipelines"] is not None:
        if not isinstance(data["pipelines"], dict):
            raise ValueError("'pipelines' must be a mapping of pipeline_name -> stage list")
        pipelines: dict[str, list[StageConfig]] = {}
        for pipeline_name, raw_stages in data["pipelines"].items():
            if not isinstance(raw_stages, list):
                raise ValueError(f"Pipeline {pipeline_name!r} must define a list of stages")
            pipelines[str(pipeline_name)] = [
                StageConfig.from_dict(stage_dict, default_name=f"Stage {idx + 1}")
                for idx, stage_dict in enumerate(raw_stages)
            ]
        if pipelines:
            cfg.pipelines = pipelines

    if "single_models" in data and data["single_models"] is not None:
        if not isinstance(data["single_models"], dict):
            raise ValueError("'single_models' must be a mapping of model_id -> stage config")
        cfg.single_models = {
            str(model_id): StageConfig.from_dict(raw_stage, default_name=str(model_id))
            for model_id, raw_stage in data["single_models"].items()
        }


def _apply_env_overrides(cfg: HarnessConfig) -> None:
    if (api_key := os.environ.get("HARNESS_TREE_API_KEY")) is not None:
        cfg.api_key = api_key
    if (api_key_hash := os.environ.get("HARNESS_TREE_API_KEY_SHA256")) is not None and api_key_hash.strip():
        cfg.api_key_sha256 = _parse_sha256_hex(api_key_hash)
    if (host := os.environ.get("HARNESS_TREE_HOST")) is not None and host.strip():
        cfg.host = host.strip()
    if (port := os.environ.get("HARNESS_TREE_PORT")) is not None and port.strip():
        cfg.port = int(port.strip())
    if (workspace := os.environ.get("HARNESS_TREE_WORKSPACE")) is not None and workspace.strip():
        cfg.workspace_dir = Path(workspace.strip()).expanduser()
    if (state_dir := os.environ.get("HARNESS_TREE_STATE_DIR")) is not None and state_dir.strip():
        cfg.state_dir = Path(state_dir.strip()).expanduser()
    if (cliproxy_url := os.environ.get("HARNESS_TREE_CLIPROXY_URL")) is not None:
        cfg.cliproxy_url = cliproxy_url.strip()
    if (cliproxy_key := os.environ.get("HARNESS_TREE_CLIPROXY_API_KEY")) is not None:
        cfg.cliproxy_api_key = cliproxy_key
    if (allow_reserve := os.environ.get("HARNESS_TREE_ALLOW_RESERVE")) is not None and allow_reserve.strip():
        cfg.allow_reserve_accounts = _parse_bool(allow_reserve)
    if (worktree := os.environ.get("HARNESS_TREE_WORKTREE_ISOLATION")) is not None and worktree.strip():
        cfg.worktree_isolation = _parse_bool(worktree)
    if (wt_root := os.environ.get("HARNESS_TREE_WORKTREE_ROOT")) is not None and wt_root.strip():
        cfg.worktree_root = _parse_optional_path(wt_root)
    if (base_branch := os.environ.get("HARNESS_TREE_BASE_BRANCH")) is not None and base_branch.strip():
        cfg.base_branch = base_branch.strip()
    if (land_mode := os.environ.get("HARNESS_TREE_LAND_MODE")) is not None and land_mode.strip():
        cfg.land_mode = _parse_land_mode(land_mode)
    if (land_wait := os.environ.get("HARNESS_TREE_LAND_WAIT_S")) is not None and land_wait.strip():
        cfg.land_wait_s = max(0.0, float(land_wait.strip()))
    if (fanout := os.environ.get("HARNESS_TREE_EXEC_FANOUT")) is not None and fanout.strip():
        cfg.exec_fanout = _parse_exec_fanout(fanout)
    if (fanout_max := os.environ.get("HARNESS_TREE_EXEC_FANOUT_MAX")) is not None and fanout_max.strip():
        cfg.exec_fanout_max = _parse_exec_fanout_max(fanout_max)


def load_config(path: Path | str | None = None) -> HarnessConfig:
    """Load HarnessConfig from YAML/JSON (optional) and apply environment overrides."""
    cfg = HarnessConfig()

    resolved_path: Path | None = None
    if path is not None:
        resolved_path = Path(path).expanduser()
    else:
        env_path = os.environ.get("HARNESS_TREE_CONFIG", "").strip()
        if env_path:
            resolved_path = Path(env_path).expanduser()

    if resolved_path is not None:
        cfg.config_path = resolved_path
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Config file not found: {resolved_path}")
        raw_data = _parse_config_file(resolved_path)
        _apply_dict_config(cfg, raw_data)

    _apply_env_overrides(cfg)
    return cfg


def save_config(cfg: HarnessConfig, path: Path | None = None) -> Path | None:
    """Persist pipeline/model edits cleanly to YAML or JSON, handling Docker bind-mount EBUSY."""
    target = Path(path).expanduser() if path is not None else cfg.config_path
    if target is None:
        return None

    doc: dict[str, Any] = {}
    if target.is_file():
        try:
            doc = _parse_config_file(target)
        except Exception:
            doc = {}

    if not doc:
        doc = {
            "host": cfg.host,
            "port": cfg.port,
            "workspace_dir": str(cfg.workspace_dir),
            "state_dir": str(cfg.state_dir),
            "worktree_isolation": cfg.worktree_isolation,
            "base_branch": cfg.base_branch,
            "land_mode": cfg.land_mode,
            "land_wait_s": cfg.land_wait_s,
            "git_author_name": cfg.git_author_name,
            "git_author_email": cfg.git_author_email,
            "exec_fanout": cfg.exec_fanout,
            "exec_fanout_max": cfg.exec_fanout_max,
            "stall_timeout_s": cfg.stall_timeout_s,
            "turn_timeout_s": cfg.turn_timeout_s,
            "allow_reserve_accounts": cfg.allow_reserve_accounts,
            "quota_cooldown_s": cfg.quota_cooldown_s,
            "cli_commands": dict(cfg.cli_commands),
        }
        if cfg.worktree_root is not None:
            doc["worktree_root"] = str(cfg.worktree_root)

    doc["forbidden_prefixes"] = list(cfg.forbidden_prefixes)
    doc["test_commands"] = list(cfg.test_commands)
    doc["pipelines"] = {
        name: [stage.to_dict() for stage in stages]
        for name, stages in cfg.pipelines.items()
    }
    doc["single_models"] = {
        model_id: stage.to_dict()
        for model_id, stage in cfg.single_models.items()
    }

    if target.suffix.lower() == ".json":
        serialized = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    else:
        serialized = ""
        try:
            import yaml  # type: ignore[import-not-found]

            serialized = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
        except ImportError:
            serialized = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = ""
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=str(target.parent),
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
        os.replace(tmp_name, target)
    except OSError as exc:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        if exc.errno in (errno.EBUSY, errno.EXDEV, errno.EPERM, errno.EACCES):
            # Single-file Docker bind mounts raise EBUSY on os.replace; update in-place.
            target.write_text(serialized, encoding="utf-8")
        else:
            raise
    except Exception:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise

    return target
