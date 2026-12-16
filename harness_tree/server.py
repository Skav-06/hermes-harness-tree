"""OpenAI-compatible SSE HTTP server for Hermes Harness Tree."""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import inspect
import json
import logging
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import __version__
from .accounts import AccountPool, AccountSlot, AccountStateError
from .config import HarnessConfig, StageConfig, save_config
from .formatting import MarkdownStreamSanitizer
from .pipeline import HarnessOrchestrator, report_usage
from .turns import TurnManager
from .studio import render_studio_html

logger = logging.getLogger(__name__)

_MAX_BODY_BYTES = 16 * 1024 * 1024


def slot_to_dict(slot: Any, *, redact_secrets: bool = True) -> dict[str, Any]:
    """Serialize an AccountSlot or mapping into a plain JSON-friendly dict."""
    if isinstance(slot, dict):
        data = dict(slot)
    elif hasattr(slot, "to_dict") and callable(slot.to_dict):
        data = dict(slot.to_dict())
    elif dataclasses.is_dataclass(slot):
        data = dataclasses.asdict(slot)
    else:
        data = dict(vars(slot))

    if redact_secrets and data.get("api_key"):
        data["api_key"] = "***"
    return data


def add_slot_compat(
    pool: AccountPool,
    *,
    provider: str,
    slot_id: str,
    label: str | None = None,
    home_dir: str | None = None,
    proxy_url: str | None = None,
    api_base_url: str | None = None,
    api_key: str | None = None,
    priority: int | None = None,
    reserve: bool | None = None,
) -> Any:
    """Invoke AccountPool.add_slot compatibly whether it accepts an AccountSlot or kwargs.

    ``None`` means "not given": re-adding an existing slot keeps that field's current value
    (so a re-add without ``api_key`` never wipes the key).
    """
    sig = inspect.signature(pool.add_slot)
    params = list(sig.parameters.values())

    if len(params) == 1 and params[0].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        slot = AccountSlot(
            id=slot_id,
            provider=provider,
            label=label or "",
            home_dir=home_dir or "",
            proxy_url=proxy_url or "",
            api_base_url=api_base_url or "",
            api_key=api_key or "",
            priority=10 if priority is None else priority,
            reserve=bool(reserve),
        )
        return pool.add_slot(slot)

    param_names = set(sig.parameters.keys())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

    kwargs: dict[str, Any] = {}
    if "provider" in param_names or has_var_kw:
        kwargs["provider"] = provider
    if "slot_id" in param_names:
        kwargs["slot_id"] = slot_id
    elif "id" in param_names or has_var_kw:
        kwargs["id"] = slot_id

    optional_fields = {
        "label": label,
        "home_dir": home_dir,
        "proxy_url": proxy_url,
        "api_base_url": api_base_url,
        "api_key": api_key,
        "priority": priority,
        "reserve": reserve,
    }
    for key, value in optional_fields.items():
        if value is not None and (key in param_names or has_var_kw):
            kwargs[key] = value

    return pool.add_slot(**kwargs)


def api_key_matches(cfg: HarnessConfig, supplied: str) -> bool:
    """Bearer check against ``api_key`` or, without it, ``api_key_sha256`` (hex SHA-256).

    The container can be given only the hash (HARNESS_TREE_API_KEY_SHA256), so agent CLIs
    that run under the same uid and can read the server's environment never see the key.
    """
    ok = False
    if cfg.api_key:
        ok = hmac.compare_digest(supplied.encode("utf-8"), cfg.api_key.encode("utf-8"))
    expected_hash = (getattr(cfg, "api_key_sha256", "") or "").strip().lower()
    if expected_hash:
        digest = hashlib.sha256(supplied.encode("utf-8")).hexdigest()
        ok = hmac.compare_digest(digest, expected_hash) or ok
    return ok


def auth_required(cfg: HarnessConfig) -> bool:
    return bool(cfg.api_key or (getattr(cfg, "api_key_sha256", "") or "").strip())


def _make_sanitizer(cfg: HarnessConfig) -> MarkdownStreamSanitizer:
    """Markdown sanitizer that also inlines images saved inside per-chat worktrees."""
    extra = (cfg.resolved_worktree_root,) if cfg.worktree_isolation else ()
    return MarkdownStreamSanitizer(cfg.workspace_dir, extra_roots=extra)


class HarnessHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server carrying harness config, account pool, and orchestrator."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        cfg: HarnessConfig,
        pool: AccountPool,
        orchestrator: HarnessOrchestrator,
    ) -> None:
        self.cfg = cfg
        self.pool = pool
        self.orchestrator = orchestrator
        self.turns = TurnManager(orchestrator, cfg)
        self._config_lock = threading.RLock()
        self._turns_stopped = False
        super().__init__(server_address, handler_cls)

    def stop_turns(self, timeout: float = 8.0) -> None:
        """Stop every running chat turn (recorded as interrupted, resumable); idempotent."""
        if self._turns_stopped:
            return
        self._turns_stopped = True
        try:
            self.turns.shutdown(timeout=timeout)
        except Exception:  # noqa: BLE001 - shutting down must never raise
            logger.exception("stopping running turns failed")

    def shutdown(self) -> None:
        self.stop_turns()
        super().shutdown()

    def server_close(self) -> None:
        self.stop_turns()
        super().server_close()


def forbidden_prefix_warnings(cfg: HarnessConfig) -> list[str]:
    """Configured forbidden prefixes that protect nothing (plain paths missing from the repo)."""
    warnings: list[str] = []
    root = cfg.workspace_dir
    if not root.is_dir():
        return warnings
    for prefix in cfg.forbidden_prefixes or []:
        text = str(prefix).strip().strip("/")
        if not text or any(ch in text for ch in "*?["):
            continue
        if not (root / text).exists():
            warnings.append(f"forbidden prefix {text!r} does not exist in {root} (it protects nothing)")
    return warnings


class HarnessRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler implementing OpenAI chat completions (SSE/JSON) and account management."""

    server: HarnessHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, status: int, raw: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_error_json(
        self,
        status: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: str | None = None,
    ) -> None:
        err_obj: dict[str, Any] = {
            "message": message,
            "type": error_type,
        }
        if code is not None:
            err_obj["code"] = code
        self._send_json(status, {"error": err_obj})

    def _check_auth(self) -> bool:
        if not auth_required(self.server.cfg):
            return True
        auth_header = self.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            self._send_error_json(
                HTTPStatus.UNAUTHORIZED,
                "Missing or invalid Authorization Bearer token.",
                error_type="authentication_error",
                code="invalid_api_key",
            )
            return False
        supplied = auth_header[len("Bearer ") :].strip()
        if not api_key_matches(self.server.cfg, supplied):
            self._send_error_json(
                HTTPStatus.UNAUTHORIZED,
                "Invalid API key.",
                error_type="authentication_error",
                code="invalid_api_key",
            )
            return False
        return True

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length", "").strip()
        if not raw_len:
            length = 0
        else:
            try:
                length = int(raw_len)
            except ValueError:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length header.")
                return None

        if length < 0:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Negative Content-Length header.")
            return None
        if length > _MAX_BODY_BYTES:
            self._send_error_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"Request body exceeds limit of {_MAX_BODY_BYTES} bytes.",
            )
            return None

        raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
        if not raw_bytes.strip():
            return {}
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Malformed JSON body: {exc}")
            return None

        if not isinstance(parsed, dict):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "JSON request body must be an object.")
            return None
        return parsed

    def _send_accounts_unusable(self, exc: Exception) -> None:
        self._send_error_json(
            HTTPStatus.SERVICE_UNAVAILABLE,
            f"Account pool unusable: {exc}",
            error_type="server_error",
            code="accounts_unusable",
        )

    def do_GET(self) -> None:
        try:
            self._do_get()
        except AccountStateError as exc:
            self._send_accounts_unusable(exc)

    def _do_get(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path in {"/", "/studio"}:
            self._send_html(HTTPStatus.OK, render_studio_html())
            return

        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "version": __version__,
                    "workspace": str(self.server.cfg.workspace_dir),
                },
            )
            return

        if not self._check_auth():
            return

        if path == "/v1/tree":
            with self.server._config_lock:
                payload = self.server.cfg.to_public_dict()
                models = self.server.orchestrator.list_models()
            slots = self.server.pool.list_slots()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    **payload,
                    "accounts": [slot_to_dict(s, redact_secrets=True) for s in slots],
                    "models": models,
                    "turns": self.server.turns.active(),
                    "warnings": forbidden_prefix_warnings(self.server.cfg),
                },
            )
            return

        if path == "/v1/models":
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": self.server.orchestrator.list_models(),
                },
            )
            return

        if path == "/v1/accounts":
            query = parse_qs(parsed.query)
            provider_list = query.get("provider")
            provider = provider_list[0].strip() if provider_list and provider_list[0].strip() else None
            slots = self.server.pool.list_slots(provider=provider)
            self._send_json(
                HTTPStatus.OK,
                {
                    "accounts": [slot_to_dict(s, redact_secrets=True) for s in slots],
                },
            )
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", code="not_found")

    def do_POST(self) -> None:
        try:
            self._do_post()
        except AccountStateError as exc:
            self._send_accounts_unusable(exc)

    def _do_post(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if not self._check_auth():
            return

        if path == "/v1/tree":
            self._handle_tree_update()
            return

        if path == "/v1/chat/completions":
            self._handle_chat_completions()
            return

        if path == "/v1/accounts/switch":
            self._handle_accounts_switch()
            return

        if path == "/v1/accounts/add":
            self._handle_accounts_add()
            return

        if path == "/v1/accounts/bench":
            self._handle_accounts_bench()
            return

        if path == "/v1/accounts/unbench":
            self._handle_accounts_unbench()
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", code="not_found")

    def _handle_tree_update(self) -> None:
        body = self._read_json_body()
        if body is None:
            return

        action = str(body.get("action") or "").strip().lower()

        try:
            with self.server._config_lock:
                new_pipelines: dict[str, list[StageConfig]] = {
                    k: list(v) for k, v in self.server.cfg.pipelines.items()
                }
                new_singles: dict[str, StageConfig] = dict(self.server.cfg.single_models)

                if action == "upsert_pipeline":
                    pid = str(body.get("pipeline_id") or "").strip()
                    raw_stages = body.get("stages")
                    if not pid:
                        raise ValueError("Field 'pipeline_id' is required for action='upsert_pipeline'.")
                    if not isinstance(raw_stages, list) or not raw_stages:
                        raise ValueError("Field 'stages' must be a non-empty list of stage objects.")
                    new_pipelines[pid] = [
                        StageConfig.from_dict(st, default_name=f"Stage {idx + 1}")
                        for idx, st in enumerate(raw_stages)
                    ]
                elif action == "delete_pipeline":
                    pid = str(body.get("pipeline_id") or "").strip()
                    if not pid or pid not in new_pipelines:
                        raise ValueError(f"Pipeline '{pid}' not found.")
                    if len(new_pipelines) <= 1:
                        raise ValueError("Cannot delete the last remaining pipeline.")
                    del new_pipelines[pid]
                else:
                    if "pipelines" not in body and "single_models" not in body:
                        raise ValueError(
                            "Expected 'pipelines', 'single_models', or 'action' ('upsert_pipeline'/'delete_pipeline')."
                        )
                    if "pipelines" in body:
                        raw_pipes = body["pipelines"]
                        if not isinstance(raw_pipes, dict) or not raw_pipes:
                            raise ValueError("'pipelines' must be a non-empty mapping of pipeline_id -> stages.")
                        parsed_pipes: dict[str, list[StageConfig]] = {}
                        for pid, raw_stages in raw_pipes.items():
                            pid_str = str(pid).strip()
                            if not pid_str:
                                raise ValueError("Pipeline ID cannot be empty.")
                            if not isinstance(raw_stages, list) or not raw_stages:
                                raise ValueError(f"Pipeline '{pid_str}' must have at least one stage.")
                            parsed_pipes[pid_str] = [
                                StageConfig.from_dict(st, default_name=f"Stage {idx + 1}")
                                for idx, st in enumerate(raw_stages)
                            ]
                        new_pipelines = parsed_pipes

                    if "single_models" in body and body["single_models"] is not None:
                        raw_singles = body["single_models"]
                        if not isinstance(raw_singles, dict):
                            raise ValueError("'single_models' must be a mapping of model_id -> stage.")
                        parsed_singles: dict[str, StageConfig] = {}
                        for mid, raw_st in raw_singles.items():
                            mid_str = str(mid).strip()
                            if not mid_str:
                                raise ValueError("Model ID cannot be empty.")
                            parsed_singles[mid_str] = StageConfig.from_dict(raw_st, default_name=mid_str)
                        new_singles = parsed_singles

                new_tests = list(self.server.cfg.test_commands)
                new_forbidden = list(self.server.cfg.forbidden_prefixes)
                if "test_commands" in body and body["test_commands"] is not None:
                    if not isinstance(body["test_commands"], list):
                        raise ValueError("'test_commands' must be a list of strings.")
                    new_tests = [str(c) for c in body["test_commands"] if str(c).strip()]
                if "forbidden_prefixes" in body and body["forbidden_prefixes"] is not None:
                    if not isinstance(body["forbidden_prefixes"], list):
                        raise ValueError("'forbidden_prefixes' must be a list of strings.")
                    new_forbidden = [str(p) for p in body["forbidden_prefixes"] if str(p).strip()]

                # Save first: a config that cannot be written (read-only mount) leaves the
                # running tree exactly as it was.
                candidate = dataclasses.replace(
                    self.server.cfg,
                    pipelines=new_pipelines,
                    single_models=new_singles,
                    test_commands=new_tests,
                    forbidden_prefixes=new_forbidden,
                )
                saved_path = save_config(candidate)
                self.server.cfg.test_commands = new_tests
                self.server.cfg.forbidden_prefixes = new_forbidden
                self.server.cfg.pipelines = new_pipelines
                self.server.cfg.single_models = new_singles
                payload = self.server.cfg.to_public_dict()
                models = self.server.orchestrator.list_models()
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except OSError as exc:
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                f"Failed to persist config (nothing changed): {exc}",
                error_type="server_error",
            )
            return

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "saved_to": str(saved_path) if saved_path else None,
                **payload,
                "models": models,
            },
        )

    def _handle_accounts_switch(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        provider = str(body.get("provider", "")).strip()
        slot_id = str(body.get("slot_id") or body.get("id") or "").strip()
        if not provider or not slot_id:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Fields 'provider' and 'slot_id' are required.",
            )
            return
        try:
            result = self.server.pool.switch_preferred(provider, slot_id)
        except AccountStateError:
            raise
        except (KeyError, ValueError) as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
            return

        if result is False:
            self._send_error_json(
                HTTPStatus.NOT_FOUND,
                f"Account slot '{slot_id}' not found for provider '{provider}'.",
            )
            return

        payload: dict[str, Any] = {
            "ok": True,
            "provider": provider,
            "slot_id": slot_id,
        }
        if result is not None and not isinstance(result, bool):
            payload["account"] = slot_to_dict(result, redact_secrets=True)
        self._send_json(HTTPStatus.OK, payload)

    def _handle_accounts_add(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        provider = str(body.get("provider", "")).strip()
        slot_id = str(body.get("slot_id") or body.get("id") or "").strip()
        if not provider or not slot_id:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Fields 'provider' and 'slot_id' (or 'id') are required.",
            )
            return
        priority: int | None = None
        if body.get("priority") is not None:
            try:
                priority = int(body["priority"])
            except (TypeError, ValueError):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Field 'priority' must be an integer.")
                return

        def _field(name: str) -> str | None:
            # A field left out of the body keeps the slot's current value on a re-add.
            return None if body.get(name) is None else str(body[name])

        try:
            added = add_slot_compat(
                self.server.pool,
                provider=provider,
                slot_id=slot_id,
                label=_field("label"),
                home_dir=_field("home_dir"),
                proxy_url=_field("proxy_url"),
                api_base_url=_field("api_base_url"),
                api_key=_field("api_key"),
                priority=priority,
                reserve=None if body.get("reserve") is None else bool(body["reserve"]),
            )
        except AccountStateError:
            raise
        except (TypeError, ValueError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return

        payload: dict[str, Any] = {"ok": True, "provider": provider, "slot_id": slot_id}
        if added is not None:
            payload["account"] = slot_to_dict(added, redact_secrets=True)
        self._send_json(HTTPStatus.OK, payload)

    def _handle_accounts_bench(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        provider = str(body.get("provider", "")).strip()
        slot_id = str(body.get("slot_id") or body.get("id") or "").strip()
        if not provider or not slot_id:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Fields 'provider' and 'slot_id' are required.",
            )
            return
        reason = str(body.get("reason") or "manual bench")
        raw_cooldown = body.get("cooldown_s", body.get("cooldown", self.server.cfg.quota_cooldown_s))
        try:
            cooldown_s = float(raw_cooldown)
        except (TypeError, ValueError):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Field 'cooldown_s' must be numeric.")
            return

        try:
            result = self.server.pool.bench_slot(provider, slot_id, reason, cooldown_s=cooldown_s, kind="manual")
        except AccountStateError:
            raise
        except (KeyError, ValueError) as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
            return

        if result is False:
            self._send_error_json(
                HTTPStatus.NOT_FOUND,
                f"Account slot '{slot_id}' not found for provider '{provider}'.",
            )
            return

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "provider": provider,
                "slot_id": slot_id,
                "cooldown_s": cooldown_s,
            },
        )

    def _handle_accounts_unbench(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        provider = str(body.get("provider", "")).strip()
        slot_id = str(body.get("slot_id") or body.get("id") or "").strip()
        if not provider or not slot_id:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Fields 'provider' and 'slot_id' are required.",
            )
            return

        try:
            result = self.server.pool.unbench_slot(provider, slot_id)
        except AccountStateError:
            raise
        except (KeyError, ValueError) as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
            return

        if result is False:
            self._send_error_json(
                HTTPStatus.NOT_FOUND,
                f"Account slot '{slot_id}' not found for provider '{provider}'.",
            )
            return

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "provider": provider,
                "slot_id": slot_id,
            },
        )

    def _write_sse_chunk(self, payload: dict[str, Any]) -> bool:
        try:
            line = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return False

    def _chunk(self, completion_id: str, created: int, model: str, delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    def _write_sse_comment(self, text: str = "keepalive") -> bool:
        """SSE comment line (ignored by OpenAI clients); keeps proxies awake, detects disconnects."""
        try:
            self.wfile.write(f": {text}\n\n".encode("utf-8"))
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return False

    def _handle_chat_completions(self) -> None:
        body = self._read_json_body()
        if body is None:
            return

        # Outer OpenAI/Hermes reasoning_effort & reasoning fields from the desktop chat-bar pill
        # are intentionally accepted (no 400) and ignored so per-stage Agent Tree efforts
        # (e.g. Carbon medium -> Astra xhigh -> Neon xhigh -> Opus max) and single-model presets
        # are never downgraded or bloated by the outer UI dropdown.
        model = str(body.get("model", "")).strip()
        messages = body.get("messages")
        stream = bool(body.get("stream", False))
        session_id = str(
            body.get("harness_session_id")
            or self.headers.get("X-Harness-Session-Id")
            or body.get("user")
            or ""
        ).strip()
        conversation_id = str(
            body.get("harness_conversation_id") or self.headers.get("X-Harness-Conversation-Id") or ""
        ).strip()
        chat_role = str(body.get("harness_chat_role") or self.headers.get("X-Harness-Chat-Role") or "").strip().lower()
        if chat_role not in {"main", "task"}:
            chat_role = ""

        if not model:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Field 'model' is required.")
            return
        if not isinstance(messages, list) or not messages:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "Field 'messages' must be a non-empty list.",
            )
            return

        known_models = set(self.server.cfg.pipelines.keys()) | set(self.server.cfg.single_models.keys())
        if model not in known_models:
            self._send_error_json(
                HTTPStatus.NOT_FOUND,
                f"Model {model!r} not found. Available: {', '.join(sorted(known_models))}",
                code="model_not_found",
            )
            return

        # Sessions, worktrees and branches are keyed on the logical conversation id (stable
        # across Hermes compression); a chat that was keyed on the physical id keeps its state.
        chat_key = conversation_id or session_id
        if conversation_id and session_id and conversation_id != session_id:
            adopted = self.server.orchestrator.sessions.adopt(conversation_id, [session_id])
            if adopted:
                logger.info("chat %s adopted the session record of %s", conversation_id, adopted)

        # A request whose role is missing (the plugin could not read Hermes' session store) on a
        # chat known to be the main chat stays the main chat: never run the tree there unasked.
        chat_role = self.server.orchestrator.resolve_chat_role(chat_key, chat_role)

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        run, direct_reply = self.server.turns.open(chat_key, model, messages, chat_role)

        if stream:
            self._stream_turn(run, direct_reply, model, messages, completion_id, created)
        else:
            self._complete_turn(run, direct_reply, model, messages, completion_id, created)

    def _stream_turn(
        self,
        run: Any,
        direct_reply: str,
        model: str,
        messages: list[dict[str, Any]],
        completion_id: str,
        created: int,
    ) -> None:
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
        except OSError:
            if run is not None:
                self.server.turns.release(run)
            return

        sent_role = False
        content_text: list[str] = []
        cli_usage: dict[str, Any] | None = None
        md_sanitizer = _make_sanitizer(self.server.cfg)
        finished = False

        def _emit(delta_payload: dict[str, Any]) -> bool:
            nonlocal sent_role
            if not sent_role:
                delta_payload = {"role": "assistant", **delta_payload}
                sent_role = True
            return self._write_sse_chunk(self._chunk(completion_id, created, model, delta_payload))

        try:
            if run is None:
                content_text.append(direct_reply)
                clean = md_sanitizer.feed(direct_reply) + md_sanitizer.flush()
                if not _emit({"content": clean}):
                    return
            else:
                for delta in self.server.turns.stream(run):
                    if delta is None:
                        if not self._write_sse_comment():
                            return
                        continue
                    if delta.usage:
                        cli_usage = delta.usage
                    clean_content = md_sanitizer.feed(delta.content) if delta.content else ""
                    payload: dict[str, Any] = {}
                    if delta.reasoning:
                        payload["reasoning_content"] = delta.reasoning
                    if clean_content:
                        payload["content"] = clean_content
                        content_text.append(delta.content)
                    if delta.is_error:
                        err_msg = delta.error_text or "Execution failed."
                        payload["content"] = f"{payload.get('content', '')}\n[Harness Error] {err_msg}\n"
                        content_text.append(err_msg)
                    if payload and not _emit(payload):
                        return
                tail_content = md_sanitizer.flush()
                if tail_content and not _emit({"content": tail_content}):
                    return
            if not sent_role and not _emit({"content": ""}):
                return
            finished = True
        except Exception as exc:  # noqa: BLE001 - the stream must still end with a finish chunk
            logger.exception("chat stream failed")
            _emit({"content": f"\n\n✗ Harness error while streaming ({type(exc).__name__}: {exc})."})
            finished = True
        finally:
            if run is not None:
                self.server.turns.release(run)
        if not finished:
            return
        final_chunk = self._chunk(completion_id, created, model, {}, "stop")
        final_chunk["usage"] = report_usage(messages, "".join(content_text), cli_usage)
        if self._write_sse_chunk(final_chunk):
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass

    def _complete_turn(
        self,
        run: Any,
        direct_reply: str,
        model: str,
        messages: list[dict[str, Any]],
        completion_id: str,
        created: int,
    ) -> None:
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        errors: list[str] = []
        cli_usage: dict[str, Any] | None = None
        if run is None:
            content_parts.append(direct_reply)
        else:
            try:
                for delta in self.server.turns.stream(run):
                    if delta is None:
                        continue
                    if delta.reasoning:
                        reasoning_parts.append(delta.reasoning)
                    if delta.content:
                        content_parts.append(delta.content)
                    if delta.usage:
                        cli_usage = delta.usage
                    if delta.is_error:
                        errors.append(delta.error_text or "Execution failed.")
            except Exception as exc:  # noqa: BLE001
                logger.exception("chat completion failed")
                errors.append(f"harness error ({type(exc).__name__}: {exc})")
            finally:
                self.server.turns.release(run)

        full_reasoning = "".join(reasoning_parts)
        md_sanitizer = _make_sanitizer(self.server.cfg)
        full_content = md_sanitizer.feed("".join(content_parts)) + md_sanitizer.flush()

        if errors and not full_content.strip():
            self._send_error_json(
                HTTPStatus.BAD_GATEWAY,
                "; ".join(errors),
                error_type="server_error",
            )
            return

        if errors:
            full_content = f"{full_content}\n\n[Harness Error] {'; '.join(errors)}"

        message_obj: dict[str, Any] = {
            "role": "assistant",
            "content": full_content,
        }
        if full_reasoning:
            message_obj["reasoning_content"] = full_reasoning

        response_payload: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message_obj,
                    "finish_reason": "stop",
                }
            ],
            "usage": report_usage(messages, "".join(content_parts), cli_usage),
        }
        self._send_json(HTTPStatus.OK, response_payload)


def create_server(
    cfg: HarnessConfig,
    pool: AccountPool | None = None,
) -> ThreadingHTTPServer:
    """Create and return a configured ThreadingHTTPServer for Hermes Harness Tree."""
    active_pool = pool or AccountPool(
        state_path=cfg.accounts_state_path,
        auth_root=cfg.state_dir,
        cliproxy_url=cfg.cliproxy_url,
        cliproxy_api_key=cfg.cliproxy_api_key,
        require_credentials=True,
    )
    orchestrator = HarnessOrchestrator(cfg, active_pool)
    for warning in forbidden_prefix_warnings(cfg):
        logger.warning("%s", warning)
    return HarnessHTTPServer(
        (cfg.host, cfg.port),
        HarnessRequestHandler,
        cfg=cfg,
        pool=active_pool,
        orchestrator=orchestrator,
    )
