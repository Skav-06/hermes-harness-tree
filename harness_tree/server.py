"""OpenAI-compatible SSE HTTP server for Hermes Harness Tree."""

from __future__ import annotations

import dataclasses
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
from .accounts import AccountPool, AccountSlot
from .config import HarnessConfig, StageConfig, save_config
from .formatting import MarkdownStreamSanitizer
from .pipeline import HarnessOrchestrator, _normalize_usage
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
    label: str = "",
    home_dir: str = "",
    proxy_url: str = "",
    api_base_url: str = "",
    api_key: str = "",
    priority: int = 10,
    reserve: bool = False,
) -> Any:
    """Invoke AccountPool.add_slot compatibly whether it accepts an AccountSlot or kwargs."""
    sig = inspect.signature(pool.add_slot)
    params = list(sig.parameters.values())

    if len(params) == 1 and params[0].kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        slot = AccountSlot(
            id=slot_id,
            provider=provider,
            label=label,
            home_dir=home_dir,
            proxy_url=proxy_url,
            api_base_url=api_base_url,
            api_key=api_key,
            priority=priority,
            reserve=reserve,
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
        if key in param_names or has_var_kw:
            kwargs[key] = value

    return pool.add_slot(**kwargs)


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
        self._config_lock = threading.RLock()
        super().__init__(server_address, handler_cls)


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
        expected = self.server.cfg.api_key
        if not expected:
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
        if not hmac.compare_digest(supplied, expected):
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

    def do_GET(self) -> None:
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

                if "test_commands" in body and body["test_commands"] is not None:
                    if not isinstance(body["test_commands"], list):
                        raise ValueError("'test_commands' must be a list of strings.")
                    self.server.cfg.test_commands = [
                        str(c) for c in body["test_commands"] if str(c).strip()
                    ]
                if "forbidden_prefixes" in body and body["forbidden_prefixes"] is not None:
                    if not isinstance(body["forbidden_prefixes"], list):
                        raise ValueError("'forbidden_prefixes' must be a list of strings.")
                    self.server.cfg.forbidden_prefixes = [
                        str(p) for p in body["forbidden_prefixes"] if str(p).strip()
                    ]

                self.server.cfg.pipelines = new_pipelines
                self.server.cfg.single_models = new_singles
                saved_path = save_config(self.server.cfg)
                payload = self.server.cfg.to_public_dict()
                models = self.server.orchestrator.list_models()
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except OSError as exc:
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                f"Failed to persist config: {exc}",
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
        try:
            priority = int(body.get("priority", 10))
        except (TypeError, ValueError):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Field 'priority' must be an integer.")
            return

        try:
            added = add_slot_compat(
                self.server.pool,
                provider=provider,
                slot_id=slot_id,
                label=str(body.get("label", "")),
                home_dir=str(body.get("home_dir", "")),
                proxy_url=str(body.get("proxy_url", "")),
                api_base_url=str(body.get("api_base_url", "")),
                api_key=str(body.get("api_key", "")),
                priority=priority,
                reserve=bool(body.get("reserve", False)),
            )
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
            result = self.server.pool.bench_slot(provider, slot_id, reason, cooldown_s=cooldown_s)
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

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        cancel_event = threading.Event()

        if stream:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            sent_role = False
            latest_usage: dict[str, int] | None = None
            md_sanitizer = _make_sanitizer(self.server.cfg)
            stream_gen = self.server.orchestrator.run_stream(
                model,
                messages,
                session_id=session_id,
                cancel_event=cancel_event,
            )

            try:
                for delta in stream_gen:
                    if delta.usage:
                        norm = _normalize_usage(delta.usage)
                        if norm:
                            latest_usage = norm

                    clean_content = md_sanitizer.feed(delta.content) if delta.content else ""

                    delta_payload: dict[str, Any] = {}
                    if not sent_role and (delta.reasoning or clean_content or delta.is_error):
                        delta_payload["role"] = "assistant"
                        sent_role = True

                    if delta.reasoning:
                        delta_payload["reasoning_content"] = delta.reasoning
                    if clean_content:
                        delta_payload["content"] = clean_content
                    if delta.is_error:
                        err_msg = delta.error_text or "Execution failed."
                        existing = delta_payload.get("content", "")
                        delta_payload["content"] = f"{existing}\n[Harness Error] {err_msg}\n"

                    if not delta_payload:
                        continue

                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta_payload,
                                "finish_reason": None,
                            }
                        ],
                    }
                    if not self._write_sse_chunk(chunk):
                        cancel_event.set()
                        return

                tail_content = md_sanitizer.flush()
                if tail_content:
                    tail_delta: dict[str, Any] = {"content": tail_content}
                    if not sent_role:
                        tail_delta["role"] = "assistant"
                        sent_role = True
                    tail_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": tail_delta,
                                "finish_reason": None,
                            }
                        ],
                    }
                    if not self._write_sse_chunk(tail_chunk):
                        cancel_event.set()
                        return

                if not sent_role:
                    role_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": ""},
                                "finish_reason": None,
                            }
                        ],
                    }
                    if not self._write_sse_chunk(role_chunk):
                        cancel_event.set()
                        return

                final_chunk: dict[str, Any] = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop",
                        }
                    ],
                }
                if latest_usage:
                    final_chunk["usage"] = latest_usage

                if self._write_sse_chunk(final_chunk):
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
            finally:
                cancel_event.set()
                close_fn = getattr(stream_gen, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            return

        # Non-streaming aggregation
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        errors: list[str] = []
        latest_usage = None

        stream_gen = self.server.orchestrator.run_stream(
            model,
            messages,
            session_id=session_id,
            cancel_event=cancel_event,
        )
        try:
            for delta in stream_gen:
                if delta.reasoning:
                    reasoning_parts.append(delta.reasoning)
                if delta.content:
                    content_parts.append(delta.content)
                if delta.usage:
                    norm = _normalize_usage(delta.usage)
                    if norm:
                        latest_usage = norm
                if delta.is_error:
                    errors.append(delta.error_text or "Execution failed.")
        finally:
            cancel_event.set()
            close_fn = getattr(stream_gen, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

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
            "usage": latest_usage
            or {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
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
    )
    orchestrator = HarnessOrchestrator(cfg, active_pool)
    return HarnessHTTPServer(
        (cfg.host, cfg.port),
        HarnessRequestHandler,
        cfg=cfg,
        pool=active_pool,
        orchestrator=orchestrator,
    )
