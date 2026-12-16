#!/usr/bin/env python3
"""Offline tests for the Hermes-side plugins of hermes-harness-tree.

- the model-provider plugin (repo root ``__init__.py``): ``harness_conversation_id`` and
  ``harness_chat_role`` in ``build_extra_body``;
- the general plugin ``hermes_plugins/javy-task-router`` (``pre_llm_call``: ``new`` → new chat);
- the Desktop plugin ``hermes_plugins/javy-route/plugin.js`` (node, when installed);
- ``deploy/install_hermes_plugins.sh`` (into temporary homes; nothing outside them).

Hermes itself is not imported: its modules are replaced by small fakes in ``sys.modules``.
Run: ``python3 tests/test_hermes_plugins.py`` (or pytest).
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
ROUTER_PATH = ROOT / "hermes_plugins" / "javy-task-router" / "__init__.py"
DESKTOP_PATH = ROOT / "hermes_plugins" / "javy-route" / "plugin.js"
INSTALL_SCRIPT = ROOT / "deploy" / "install_hermes_plugins.sh"


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


provider = _load("harness_tree_provider_under_test", ROOT / "__init__.py")
router = _load("javy_task_router_under_test", ROUTER_PATH)


# =================================================================================================
# Fake Hermes surfaces
# =================================================================================================

class Row:
    def __init__(self, session_id: str, title: Optional[str] = None, hidden: bool = False,
                 chat_id: Optional[str] = None) -> None:
        self.session_id = session_id
        self.title = title
        self.hidden = hidden
        self.chat_id = chat_id if chat_id is not None else session_id


class FakeStore:
    """Just the repositories the plugins read: sessions, bindings, lineage."""

    def __init__(self, rows: list[Row], conversations: Optional[dict[str, list[str]]] = None,
                 lineages: Optional[dict[str, tuple[str, ...]]] = None,
                 chains: Optional[dict[str, tuple[str, ...]]] = None) -> None:
        self.rows = {r.session_id: r for r in rows}
        self.conversations = conversations or {}
        self.lineages = lineages or {}
        self.chains = chains or {}
        self.sessions = SimpleNamespace(get=self._get, get_by_title=self._get_by_title)
        self.bindings = SimpleNamespace(conversation_ids=self._conversation_ids)
        self.lineage = SimpleNamespace(lineage=self._lineage, chain=self._chain)

    def _get(self, session_id: str) -> Optional[Row]:
        return self.rows.get(session_id)

    def _get_by_title(self, title: str) -> Optional[Row]:
        return next((r for r in self.rows.values() if r.title == title), None)

    def _conversation_ids(self, session_id: str) -> list[str]:
        return list(self.conversations.get(session_id, [session_id]))

    def _lineage(self, session_id: str) -> tuple[str, ...]:
        return self.lineages.get(session_id, (session_id,) if session_id in self.rows else ())

    def _chain(self, session_id: str) -> tuple[str, ...]:
        return self.chains.get(session_id, (session_id,))


def standard_store(*, bot_hidden: bool = True) -> FakeStore:
    """Main chat ``local-main`` (+ compression child ``phys-main-2``), task chat ``local-task``."""
    return FakeStore(
        rows=[
            Row("local-main", title="Bot Chat", hidden=bot_hidden),
            Row("phys-main-2", chat_id="local-main", hidden=bot_hidden),
            Row("local-task", title="Fix login · 0a1b2c3d"),
            Row("phys-task-2", chat_id="local-task"),
        ],
        conversations={
            "local-main": ["local-main", "phys-main-2"],
            "phys-main-2": ["local-main", "phys-main-2"],
            "local-task": ["local-task", "phys-task-2"],
            "phys-task-2": ["local-task", "phys-task-2"],
        },
    )


class FakeHermes:
    """Installs fake ``gateway.session_context``, ``persistence_assembly``, ``hermes_cli.chat_launch``,
    ``hermes_constants`` and ``hermes_yaml`` modules for the duration of a test."""

    def __init__(self, store: Optional[FakeStore] = None, *, home: Optional[Path] = None) -> None:
        self.store = store
        self.env: dict[str, str] = {}
        self.opens = 0
        self.fail_store: Optional[BaseException] = None
        self.home = home or Path(tempfile.gettempdir())
        self._saved: dict[str, Any] = {}

    def __enter__(self) -> "FakeHermes":
        fake = self

        session_context = types.ModuleType("gateway.session_context")
        session_context.get_session_env = lambda name, default="": fake.env.get(name, default)
        gateway = types.ModuleType("gateway")
        gateway.__path__ = []  # a package
        gateway.session_context = session_context

        persistence_assembly = types.ModuleType("persistence_assembly")

        def profile_scope(profile: Optional[str] = None, *, home: Optional[Path] = None):
            return SimpleNamespace(profile_dir=fake.home if not profile else fake.home / "profiles" / profile,
                                   name=profile or "default")

        @contextlib.contextmanager
        def open_persistence_reader(target, *, patience_s=None, check_drift=False, record_init_error=True):
            fake.opens += 1
            if fake.fail_store is not None:
                raise fake.fail_store
            if fake.store is None:
                raise FileNotFoundError("no state.db")
            yield fake.store

        persistence_assembly.profile_scope = profile_scope
        persistence_assembly.open_persistence_reader = open_persistence_reader

        chat_launch = types.ModuleType("hermes_cli.chat_launch")
        chat_launch.hermes_command = lambda args=(): ["/opt/hermes/bin/hermes", *args]
        hermes_cli = types.ModuleType("hermes_cli")
        hermes_cli.__path__ = []
        hermes_cli.chat_launch = chat_launch

        hermes_constants = types.ModuleType("hermes_constants")
        hermes_constants.get_hermes_home = lambda: fake.home
        hermes_yaml = types.ModuleType("hermes_yaml")
        hermes_yaml.safe_load = lambda text: json.loads(text) if text.strip() else None

        for name, module in {
            "gateway": gateway, "gateway.session_context": session_context,
            "persistence_assembly": persistence_assembly,
            "hermes_cli": hermes_cli, "hermes_cli.chat_launch": chat_launch,
            "hermes_constants": hermes_constants, "hermes_yaml": hermes_yaml,
        }.items():
            self._saved[name] = sys.modules.get(name)
            sys.modules[name] = module
        provider._clear_identity_cache()
        router._clear_identity_cache()
        return self

    def __exit__(self, *exc: object) -> None:
        for name, module in self._saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        provider._clear_identity_cache()
        router._clear_identity_cache()


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeWebSocket:
    """A ``hermes-gateway-v1`` peer: answers ``session.create`` / ``prompt.submit``, with an unrelated
    event frame first (the client must skip frames for other ids)."""

    def __init__(self, *, subprotocol: str = "hermes-gateway-v1", create_error: Optional[dict] = None,
                 submit_error: Optional[dict] = None, submit_silent: bool = False,
                 session_id: str = "local-newchat", on_create=None) -> None:
        self.subprotocol = subprotocol
        self.create_error = create_error
        self.submit_error = submit_error
        self.submit_silent = submit_silent
        self.session_id = session_id
        self.on_create = on_create
        self.sent: list[dict] = []
        self.queue: list[str] = []
        self.closed = False

    def send(self, raw: str) -> None:
        frame = json.loads(raw)
        self.sent.append(frame)
        self.queue.append(json.dumps({"jsonrpc": "2.0", "method": "sessions.changed", "params": {}}))
        method, rid = frame["method"], frame["id"]
        if method == "session.create":
            if self.on_create:
                self.on_create()
            if self.create_error:
                self.queue.append(json.dumps({"jsonrpc": "2.0", "id": rid, "error": self.create_error}))
            else:
                self.queue.append(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {
                    "session_id": self.session_id, "stored_session_id": self.session_id,
                    "subscription_id": "sub-1", "messages": []}}))
        elif method == "prompt.submit":
            if self.submit_silent:
                return
            if self.submit_error:
                self.queue.append(json.dumps({"jsonrpc": "2.0", "id": rid, "error": self.submit_error}))
            else:
                self.queue.append(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {
                    "admission_id": "adm-1", "status": "queued", "sequence": 1}}))

    def recv(self, timeout: Optional[float] = None) -> str:
        if not self.queue:
            raise TimeoutError("no frame")
        return self.queue.pop(0)

    def close(self) -> None:
        self.closed = True

    def methods(self) -> list[str]:
        return [f["method"] for f in self.sent]


ATTACH_OK = {"state": "ready", "url": "ws://127.0.0.1:47123/api/ws", "protocol": "hermes-gateway-v1",
             "protocols": ["hermes-gateway-v1", "hermes-gateway-ticket.SECRET-TICKET"],
             "ticket": "SECRET-TICKET", "endpoint": {"profile_id": "p", "instance_id": "i"}}


def fake_run(stdout: str = json.dumps(ATTACH_OK), returncode: int = 0, stderr: str = "",
             raises: Optional[BaseException] = None, calls: Optional[list] = None):
    def run(argv, **kwargs):
        if calls is not None:
            calls.append((argv, kwargs))
        if raises is not None:
            raise raises
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)
    return run


def socket_fn_for(ws: FakeWebSocket):
    def socket_fn(attach, deadline):
        return router.gateway_socket(attach, deadline, connect=lambda url, **kw: ws)
    return socket_fn


def attach_fn_ok(deadline):
    return router.gateway_attach(deadline, run=fake_run(), command=["hermes", "gateway", "attach", "--json"],
                                 env={})


# How Hermes keeps a vetoed ``new`` (agent/turn_context.py:920-947).
WITHHELD_NEW = {"role": "user", "content": "[Message withheld: a pre_llm_call policy hook blocked it.]",
                "display_metadata": {"withheld_prompt": "new"}}

ROUTE_REPLY = ('Dev task → run it in a `new` chat or `here`?\n\n'
               '::javy-route{title="Add dark mode toggle to settings"}')


def main_history(answer: str = "new") -> list[dict]:
    return [
        {"role": "user", "content": "what does the export button do?", "_row_id": 1},
        {"role": "assistant", "content": "It renders the timeline.", "_row_id": 2},
        {"role": "user", "content": "Add a dark mode toggle to the settings page", "_row_id": 3},
        {"role": "assistant", "content": ROUTE_REPLY, "_row_id": 4},
        {"role": "user", "content": answer},
    ]


# =================================================================================================
# Provider plugin: build_extra_body
# =================================================================================================

class ProviderExtraBodyTests(unittest.TestCase):
    def setUp(self) -> None:
        provider._clear_identity_cache()
        self.profile = provider.build_profile()

    def test_outside_hermes_keeps_legacy_body(self) -> None:
        self.assertEqual(self.profile.build_extra_body(session_id="abc"), {"harness_session_id": "abc"})
        self.assertEqual(self.profile.build_extra_body(session_id=None), {})
        self.assertEqual(self.profile.build_extra_body(), {})

    def test_main_chat_root_and_compressed_segment(self) -> None:
        with FakeHermes(standard_store()):
            self.assertEqual(self.profile.build_extra_body(session_id="local-main"), {
                "harness_session_id": "local-main", "harness_conversation_id": "local-main",
                "harness_chat_role": "main"})
            self.assertEqual(self.profile.build_extra_body(session_id="phys-main-2"), {
                "harness_session_id": "phys-main-2", "harness_conversation_id": "local-main",
                "harness_chat_role": "main"})

    def test_task_chat(self) -> None:
        with FakeHermes(standard_store()):
            body = self.profile.build_extra_body(session_id="phys-task-2", model="harness-tree")
        self.assertEqual(body, {"harness_session_id": "phys-task-2", "harness_conversation_id": "local-task",
                                "harness_chat_role": "task"})

    def test_visible_bot_chat_is_not_main(self) -> None:
        with FakeHermes(standard_store(bot_hidden=False)):
            body = self.profile.build_extra_body(session_id="local-main")
        self.assertEqual(body["harness_chat_role"], "task")

    def test_no_bot_chat_at_all(self) -> None:
        store = FakeStore(rows=[Row("local-x")])
        with FakeHermes(store):
            body = self.profile.build_extra_body(session_id="local-x")
        self.assertEqual(body, {"harness_session_id": "local-x", "harness_conversation_id": "local-x",
                                "harness_chat_role": "task"})

    def test_store_error_omits_role_and_uses_bound_chat_id(self) -> None:
        with FakeHermes(standard_store()) as hermes:
            hermes.fail_store = RuntimeError("database is locked")
            hermes.env["HERMES_SESSION_CHAT_ID"] = "local-main"
            body = self.profile.build_extra_body(session_id="phys-main-2")
            self.assertEqual(body, {"harness_session_id": "phys-main-2", "harness_conversation_id": "local-main"})
            hermes.env["HERMES_SESSION_CHAT_ID"] = "telegram-12345"  # not a local logical id: ignored
            body = self.profile.build_extra_body(session_id="phys-main-2")
            self.assertEqual(body, {"harness_session_id": "phys-main-2"})

    def test_lookup_is_cached(self) -> None:
        with FakeHermes(standard_store()) as hermes:
            for _ in range(5):
                self.profile.build_extra_body(session_id="phys-task-2")
            self.assertEqual(hermes.opens, 1)
            provider._clear_identity_cache()
            self.profile.build_extra_body(session_id="phys-task-2")
            self.assertEqual(hermes.opens, 2)

    def test_role_cache_expires(self) -> None:
        with FakeHermes(standard_store()) as hermes:
            self.profile.build_extra_body(session_id="local-main")
            with provider._identity_lock:
                provider._role_cache["local-main"] = (0.0, "main")  # expired entry
            self.profile.build_extra_body(session_id="local-main")
            self.assertEqual(hermes.opens, 2)

    def test_receiptless_compression_child_uses_row_chat_id(self) -> None:
        store = FakeStore(rows=[Row("local-main", title="Bot Chat", hidden=True),
                                Row("phys-old", chat_id="local-main", hidden=True)])
        with FakeHermes(store):
            body = self.profile.build_extra_body(session_id="phys-old")
        self.assertEqual(body["harness_conversation_id"], "local-main")
        self.assertEqual(body["harness_chat_role"], "main")

    def test_pre_upgrade_chain_reaches_main(self) -> None:
        store = FakeStore(rows=[Row("root", title="Bot Chat", hidden=True), Row("tip", chat_id="")],
                          lineages={"tip": ("root", "tip")}, chains={"root": ("root", "tip")})
        with FakeHermes(store):
            body = self.profile.build_extra_body(session_id="tip")
        self.assertEqual(body["harness_conversation_id"], "root")
        self.assertEqual(body["harness_chat_role"], "main")

    def test_store_error_keeps_last_known_role(self) -> None:
        """Finding 18: a store read failing after the cache expired must not drop the role."""
        for module in (provider, router):
            module._clear_identity_cache()
            with FakeHermes(standard_store()) as hermes:
                self.assertEqual(module.resolve_chat_identity("phys-main-2"), ("local-main", "main"))
                with module._identity_lock:
                    module._role_cache["local-main"] = (0.0, "main")  # expired
                hermes.fail_store = RuntimeError("database is locked")
                self.assertEqual(module.resolve_chat_identity("phys-main-2"), ("local-main", "main"), module)
            module._clear_identity_cache()
        with FakeHermes(standard_store()) as hermes:
            self.profile.build_extra_body(session_id="phys-main-2")
            with provider._identity_lock:
                provider._role_cache["local-main"] = (0.0, "main")
            hermes.fail_store = RuntimeError("schema drift")
            body = self.profile.build_extra_body(session_id="phys-main-2")
        self.assertEqual(body.get("harness_chat_role"), "main")

    def test_identity_errors_never_break_the_call(self) -> None:
        original = provider.resolve_chat_identity
        provider.resolve_chat_identity = lambda sid: (_ for _ in ()).throw(ValueError("boom"))
        try:
            self.assertEqual(self.profile.build_extra_body(session_id="abc"), {"harness_session_id": "abc"})
        finally:
            provider.resolve_chat_identity = original

    def test_router_and_provider_agree(self) -> None:
        for hidden in (True, False):
            store = standard_store(bot_hidden=hidden)
            for sid in ("local-main", "phys-main-2", "local-task", "phys-task-2", "unknown-id"):
                with FakeHermes(store):
                    self.assertEqual(provider.resolve_chat_identity(sid), router.resolve_chat_identity(sid), sid)


# =================================================================================================
# Router: parsing, titles, ids, budget
# =================================================================================================

class RouterParsingTests(unittest.TestCase):
    def test_answer_sets_match_the_harness(self) -> None:
        """Finding 19: the router and the harness accept exactly the same here/new answers."""
        sys.path.insert(0, str(ROOT))
        try:
            from harness_tree import pipeline as harness_pipeline
        finally:
            sys.path.remove(str(ROOT))
        self.assertEqual(router.NEW_ANSWERS, harness_pipeline.NEW_ANSWERS)
        self.assertEqual(router.HERE_ANSWERS, harness_pipeline.HERE_ANSWERS)
        self.assertEqual(router.classify_message("in a new chat"), ("new", ""))
        self.assertFalse(router._is_task_text("here please"))
        self.assertFalse(router._is_task_text("run it here"))

    def test_short_follow_up_carries_main_chat_context(self) -> None:
        """Finding 17: `ok fix it` reaches the new chat together with the discussion it follows."""
        history = [
            {"role": "user", "content": "the export button crashes on 4k files", "_row_id": 1},
            {"role": "assistant", "content": "The encoder buffer is sized for 1080p.", "_row_id": 2},
            {"role": "user", "content": "ok fix it", "_row_id": 3},
            {"role": "assistant", "content": ROUTE_REPLY, "_row_id": 4},
            {"role": "user", "content": "new"},
        ]
        request = router.find_route_request(history, "new")
        self.assertEqual(request.task, "ok fix it")
        self.assertEqual(request.task_key, "_row_id=3")
        self.assertEqual(request.context, "User: the export button crashes on 4k files\n\n"
                                          "Assistant: The encoder buffer is sized for 1080p.")
        text = router.task_with_context(request.task, request.context)
        self.assertTrue(text.startswith("ok fix it\n\n---\n" + router.CONTEXT_HEADER))
        self.assertIn("4k files", text)
        self.assertIn("1080p", text)
        # Routing rows never become context, and the context is bounded.
        noisy = [
            {"role": "user", "content": "x" * 5000, "_row_id": 1},
            {"role": "user", "content": "!new something else", "_row_id": 2},
            {"role": "assistant", "content": ROUTE_REPLY, "_row_id": 3},
            {"role": "user", "content": "here", "_row_id": 4},
            {"role": "assistant", "content": "Couldn't open a new chat automatically. Click + …", "_row_id": 5},
        ]
        context = router.main_chat_context(noisy, len(noisy))
        self.assertNotIn("javy-route", context)
        self.assertNotIn("!new", context)
        self.assertNotIn("Couldn't", context)
        self.assertLessEqual(len(context), router.CONTEXT_ROW_CHARS + 10)

    def test_new_after_failed_bang_new_retries_it(self) -> None:
        """Finding 21: `new` after the fallback to a failed `!new <task>` retries that task, same key."""
        fallback = "Couldn't open a new chat automatically. Click + next to Javy Editing and paste:\n\nadd dark mode"
        history = [
            {"role": "user", "content": "!new add dark mode", "_row_id": 7},
            {"role": "assistant", "content": fallback, "_row_id": 8},
            {"role": "user", "content": "new"},
        ]
        request = router.find_route_request(history, "new")
        self.assertIsInstance(request, router.RouteRequest)
        self.assertEqual(request.task, "add dark mode")
        first = router.find_route_request(history[:1], "bang", "add dark mode")
        self.assertEqual(request.task_key, first.task_key)  # same title and ids as the first attempt
        # ... and again after a second fallback
        history += [{"role": "assistant", "content": fallback, "_row_id": 9}, {"role": "user", "content": "new"}]
        again = router.find_route_request(history, "new")
        self.assertEqual((again.task, again.task_key), ("add dark mode", first.task_key))
        # a withheld `!new` row keeps its typed text in display_metadata
        withheld = [
            {"role": "user", "content": "[Message withheld by a plugin]", "_row_id": 7,
             "display_metadata": {"withheld_prompt": "!new add dark mode"}},
            {"role": "assistant", "content": fallback, "_row_id": 8},
            {"role": "user", "content": "n"},
        ]
        self.assertEqual(router.find_route_request(withheld, "new").task, "add dark mode")
        # `new` after a route question → fallback → `new` → fallback still finds the route question
        chain = main_history() + [
            {"role": "assistant", "content": fallback, "_row_id": 6}, {"role": "user", "content": "new"},
            {"role": "assistant", "content": fallback, "_row_id": 8}, {"role": "user", "content": "new"},
        ]
        self.assertEqual(router.find_route_request(chain, "new").task, "Add a dark mode toggle to the settings page")

    def test_force_tree_prefix_is_dropped_from_the_task(self) -> None:
        history = [
            {"role": "user", "content": "!code rewrite app.py", "_row_id": 1},
            {"role": "assistant", "content": ROUTE_REPLY, "_row_id": 2},
            {"role": "user", "content": "new"},
        ]
        self.assertEqual(router.find_route_request(history, "new").task, "rewrite app.py")

    def test_classify(self) -> None:
        for text in ("new", "New", " NEW. ", "`new`", "n", "2", "new chat", "New chat!", "!new"):
            self.assertEqual(router.classify_message(text), ("new", ""), text)
        self.assertEqual(router.classify_message("!new  Fix the login bug\nwith details"),
                         ("bang", "Fix the login bug\nwith details"))
        self.assertEqual(router.classify_message("!NEW fix it"), ("bang", "fix it"))
        self.assertEqual(router.classify_message([{"type": "text", "text": "new"}]), ("new", ""))
        for text in ("here", "h", "1", "do it here", "newer stuff", "new feature: add a button", "!newer",
                     "", None, "nn", "a new chat please make the header blue"):
            self.assertEqual(router.classify_message(text), (None, ""), repr(text))

    def test_route_request_from_route_question(self) -> None:
        request = router.find_route_request(main_history(), "new")
        self.assertIsInstance(request, router.RouteRequest)
        self.assertEqual(request.task, "Add a dark mode toggle to the settings page")
        self.assertEqual(request.gist, "Add dark mode toggle to settings")
        self.assertEqual(request.task_key, "_row_id=3")
        self.assertEqual(request.title, "")

    def test_task_key_survives_a_reload(self) -> None:
        live = main_history()
        live[2] = {"role": "user", "content": live[2]["content"], "timestamp": 1765000000.25}
        reloaded = main_history()
        reloaded[2] = dict(live[2], _row_id=3, message_uid="uid-3")
        self.assertEqual(router.find_route_request(live, "new").task_key, "ts=1765000000.25")
        self.assertEqual(router.find_route_request(reloaded, "new").task_key, "ts=1765000000.25")
        no_stamp = main_history()
        no_stamp[2] = dict(no_stamp[2], message_uid="uid-3")
        self.assertEqual(router.find_route_request(no_stamp, "new").task_key, "message_uid=uid-3")

    def test_route_request_without_current_message_in_history(self) -> None:
        request = router.find_route_request(main_history()[:-1], "new")
        self.assertEqual(request.task, "Add a dark mode toggle to the settings page")

    def test_task_lookup_skips_answers_and_placeholders(self) -> None:
        history = [
            {"role": "user", "content": "Rename the export preset", "_row_id": 10},
            {"role": "user", "content": "[Message withheld: a pre_llm_call policy hook blocked it.]",
             "display_metadata": {"withheld_prompt": "new"}},
            {"role": "user", "content": "here"},
            {"role": "assistant", "content": ROUTE_REPLY},
            {"role": "user", "content": "2"},
        ]
        request = router.find_route_request(history, "new")
        self.assertEqual(request.task, "Rename the export preset")

    def test_no_route_question_means_no_request(self) -> None:
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello."},
                   {"role": "user", "content": "new"}]
        self.assertIsNone(router.find_route_request(history, "new"))
        self.assertIsNone(router.find_route_request([{"role": "user", "content": "new"}], "new"))
        only_answers = [{"role": "user", "content": "new"}, {"role": "assistant", "content": ROUTE_REPLY},
                        {"role": "user", "content": "new"}]
        self.assertIsNone(router.find_route_request(only_answers, "new"))

    def test_pending_reply_reuses_its_title(self) -> None:
        title = "Add dark mode toggle to settings · 1234abcd"
        history = main_history()[:-1] + [
            WITHHELD_NEW,
            {"role": "assistant", "content": router.pending_message(title)},
            {"role": "user", "content": "new"},
        ]
        request = router.find_route_request(history, "new")
        self.assertEqual(request.title, title)
        self.assertEqual(request.task, "Add a dark mode toggle to the settings page")
        self.assertEqual(request.task_key, "_row_id=3")

    def test_pending_after_bang_new_reads_the_withheld_task(self) -> None:
        withheld = "[Message withheld: a pre_llm_call policy hook blocked it.]"
        title = "Fix the crash on export · 1234abcd"
        history = [
            {"role": "user", "content": "unrelated older request"},
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": withheld,
             "display_metadata": {"withheld_prompt": "!new Fix the crash on export"}},
            {"role": "assistant", "content": router.pending_message(title)},
            {"role": "user", "content": "new"},
        ]
        request = router.find_route_request(history, "new")
        self.assertEqual((request.task, request.title), ("Fix the crash on export", title))
        first = router.derive_ids("local-main", title, "Fix the crash on export")
        self.assertEqual(router.derive_ids("local-main", request.title, request.task), first)
        history[2] = {"role": "user", "content": withheld}  # no metadata: never fall back to an older ask
        self.assertIsNone(router.find_route_request(history, "new"))

    def test_new_after_harness_fallback_retries_the_same_chat(self) -> None:
        first = router.find_route_request(main_history(), "new")
        fallback = ("Couldn't open a new chat automatically. Click + next to Javy Editing and paste:\n\n"
                    "Add a dark mode toggle to the settings page")
        history = main_history() + [{"role": "assistant", "content": fallback}, {"role": "user", "content": "new"}]
        again = router.find_route_request(history, "new")
        self.assertEqual(again, first)
        lone = [{"role": "user", "content": "x"}, {"role": "assistant", "content": fallback},
                {"role": "user", "content": "new"}]
        self.assertIsNone(router.find_route_request(lone, "new"))

    def test_confirmation_is_echoed(self) -> None:
        confirmation = router.confirmation_message("Task · 1234abcd", "local-abc")
        history = main_history()[:-1] + [
            WITHHELD_NEW,
            {"role": "assistant", "content": confirmation},
            {"role": "user", "content": "new"},
        ]
        result = router.find_route_request(history, "new")
        self.assertIsInstance(result, router.Echo)
        self.assertEqual(result.message, confirmation)

    def test_bang_request(self) -> None:
        history = [{"role": "assistant", "content": "Hello."},
                   {"role": "user", "content": "!new Fix the crash", "_row_id": 77}]
        request = router.find_route_request(history, "bang", "Fix the crash")
        self.assertEqual((request.task, request.task_key), ("Fix the crash", "_row_id=77"))
        request = router.find_route_request([], "bang", "Fix the crash", turn_id="t-9")
        self.assertEqual(request.task_key, "turn=t-9")

    def test_titles(self) -> None:
        title = router.build_title("Add dark mode toggle to settings", "seed-1")
        self.assertRegex(title, r"^Add dark mode toggle to settings · [0-9a-f]{8}$")
        self.assertEqual(title, router.build_title("Add dark mode toggle to settings", "seed-1"))
        self.assertNotEqual(title, router.build_title("Add dark mode toggle to settings", "seed-2"))
        long_title = router.build_title("word " * 80, "seed")
        self.assertLessEqual(len(long_title), 100)
        self.assertLessEqual(len(long_title.split(" · ")[0]), 60)
        self.assertTrue(long_title.split(" · ")[0].endswith("…"))
        self.assertNotEqual(router.build_title("Bot Chat", "seed"), "Bot Chat")
        self.assertTrue(router.build_title("", "seed").startswith("Dev task · "))
        dirty = router.build_title('\n  "Fix {this}" `now` **bold**\nsecond line', "seed")
        self.assertNotRegex(dirty, r"[\"'{}`*\n]")
        self.assertTrue(dirty.startswith("Fix this now bold · "), dirty)

    def test_ids_are_stable(self) -> None:
        a = router.derive_ids("local-main", "T · 1", "task")
        self.assertEqual(a, router.derive_ids("local-main", "T · 1", "task"))
        self.assertNotEqual(a, router.derive_ids("local-main", "T · 1", "task 2"))
        self.assertNotEqual(a, router.derive_ids("local-other", "T · 1", "task"))
        self.assertTrue(a.request_id.startswith("javy-task-"))
        self.assertEqual(a.submission_id, a.request_id + "-1")

    def test_hook_budget_stays_under_hermes_timeout(self) -> None:
        self.assertEqual(router.hook_budget(30), 20)
        self.assertEqual(router.hook_budget(None), 20)
        self.assertEqual(router.hook_budget(0), 20)  # <= 0: Hermes runs hooks inline, no cap
        for timeout in (1, 3, 5, 10, 15, 25, 30, 60, 600):
            self.assertLess(router.hook_budget(timeout), timeout, timeout)
            self.assertLessEqual(router.hook_budget(timeout), 20)

    def test_configured_hook_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with FakeHermes(home=home):
                self.assertEqual(router.configured_hook_timeout(), 30.0)  # no config.yaml
                (home / "config.yaml").write_text(json.dumps({"plugins": {"hook_callback_timeout": 12}}))
                self.assertEqual(router.configured_hook_timeout(), 12.0)
                (home / "config.yaml").write_text(json.dumps({"plugins": {"enabled": []}}))
                self.assertEqual(router.configured_hook_timeout(), 30.0)

    def test_child_env_drops_turn_routing(self) -> None:
        env = router.child_env({"PATH": "/bin", "HERMES_HOME": "/h", "HERMES_SESSION_ID": "x",
                                "HERMES_SESSION_CHAT_ID": "y", "HERMES_UI_SESSION_ID": "z",
                                "HERMES_CRON_SESSION": "1"})
        self.assertEqual(env, {"PATH": "/bin", "HERMES_HOME": "/h"})
        self.assertEqual(router.child_env({"PATH": "/bin"}, hermes_home="/p")["HERMES_HOME"], "/p")


# =================================================================================================
# Router: gateway client
# =================================================================================================

class GatewayClientTests(unittest.TestCase):
    def test_attach_ok(self) -> None:
        calls: list = []
        attach = router.gateway_attach(router.Deadline(20), run=fake_run(calls=calls),
                                       command=["hermes", "gateway", "attach", "--json"], env={"A": "1"})
        self.assertEqual(attach["url"], ATTACH_OK["url"])
        self.assertEqual(attach["protocol"], "hermes-gateway-v1")
        argv, kwargs = calls[0]
        self.assertEqual(argv, ["hermes", "gateway", "attach", "--json"])
        self.assertNotIn("--start", argv)
        self.assertLessEqual(kwargs["timeout"], router.ATTACH_TIMEOUT_S)
        self.assertEqual(kwargs["env"], {"A": "1"})

    def test_attach_uses_hermes_command(self) -> None:
        calls: list = []
        with FakeHermes():
            router.gateway_attach(router.Deadline(20), run=fake_run(calls=calls), env={})
        self.assertEqual(calls[0][0], ["/opt/hermes/bin/hermes", "gateway", "attach", "--json"])

    def test_attach_failures_never_leak_the_ticket(self) -> None:
        cases = [
            fake_run(stdout="gateway absent: no_owner\n", returncode=3),
            fake_run(raises=subprocess.TimeoutExpired(cmd="hermes", timeout=5)),
            fake_run(raises=FileNotFoundError(2, "No such file or directory")),
            fake_run(stdout="ticket SECRET-TICKET but not json"),
            fake_run(stdout=json.dumps({**ATTACH_OK, "url": "ws://10.0.0.5:47123/api/ws"})),
            fake_run(stdout=json.dumps({**ATTACH_OK, "protocols": []})),
        ]
        for run in cases:
            with self.assertRaises(router.RouterError) as caught:
                router.gateway_attach(router.Deadline(20), run=run, command=["hermes"], env={})
            self.assertNotIn("SECRET-TICKET", str(caught.exception))
        with self.assertRaises(router.RouterError) as caught:
            router.gateway_attach(router.Deadline(20), run=cases[0], command=["hermes"], env={})
        self.assertIn("gateway absent: no_owner", str(caught.exception))

    def test_attach_refuses_without_time(self) -> None:
        calls: list = []
        with self.assertRaises(router.RouterError):
            router.gateway_attach(router.Deadline(3), run=fake_run(calls=calls), command=["hermes"], env={})
        self.assertEqual(calls, [])

    def test_socket_checks_protocol_and_closes(self) -> None:
        ws = FakeWebSocket(subprotocol="something-else")
        attach = {"url": ATTACH_OK["url"], "protocols": ATTACH_OK["protocols"], "protocol": "hermes-gateway-v1"}
        with self.assertRaises(router.RouterError):
            with router.gateway_socket(attach, router.Deadline(20), connect=lambda url, **kw: ws):
                pass
        self.assertTrue(ws.closed)

    def test_socket_connect_options_and_proxy_fallback(self) -> None:
        seen: list[dict] = []
        ws = FakeWebSocket()

        def old_connect(url, **kwargs):
            seen.append(dict(kwargs))
            if "proxy" in kwargs:
                raise TypeError("unexpected keyword argument 'proxy'")
            return ws

        attach = {"url": ATTACH_OK["url"], "protocols": ATTACH_OK["protocols"], "protocol": "hermes-gateway-v1"}
        with router.gateway_socket(attach, router.Deadline(20), connect=old_connect) as sock:
            self.assertIs(sock, ws)
        self.assertEqual(seen[0]["proxy"], None)
        self.assertEqual(seen[0]["subprotocols"], ATTACH_OK["protocols"])
        self.assertNotIn("origin", seen[0])
        self.assertNotIn("proxy", seen[1])
        self.assertTrue(ws.closed)

    def test_socket_connect_error_is_router_error(self) -> None:
        def broken(url, **kwargs):
            raise ConnectionRefusedError(111, "Connection refused")
        attach = {"url": ATTACH_OK["url"], "protocols": ATTACH_OK["protocols"], "protocol": "hermes-gateway-v1"}
        with self.assertRaises(router.RouterError):
            with router.gateway_socket(attach, router.Deadline(20), connect=broken):
                pass

    def _open(self, ws: FakeWebSocket, deadline=None):
        ids = router.derive_ids("local-main", "Add dark mode · 1234abcd", "Add a dark mode toggle")
        return ids, router.open_task_chat(task="Add a dark mode toggle", title="Add dark mode · 1234abcd",
                                          ids=ids, profile="", deadline=deadline or router.Deadline(20),
                                          attach_fn=attach_fn_ok, socket_fn=socket_fn_for(ws))

    def test_open_task_chat_frames(self) -> None:
        ws = FakeWebSocket()
        ids, result = self._open(ws)
        self.assertEqual(result, ("local-newchat", "admitted"))
        create, submit = ws.sent
        self.assertEqual(create["jsonrpc"], "2.0")
        self.assertEqual(create["method"], "session.create")
        self.assertEqual(create["params"], {"request_id": ids.request_id, "source": "gui",
                                            "title": "Add dark mode · 1234abcd"})
        self.assertNotIn("hidden", create["params"])
        self.assertEqual(submit["method"], "prompt.submit")
        self.assertEqual(submit["params"], {"session_id": "local-newchat", "text": "Add a dark mode toggle",
                                            "submission_id": ids.submission_id})
        self.assertTrue(ws.closed)

    def test_open_task_chat_profile_param(self) -> None:
        ws = FakeWebSocket()
        ids = router.derive_ids("m", "t", "x")
        router.open_task_chat(task="x", title="t", ids=ids, profile="work", deadline=router.Deadline(20),
                              attach_fn=attach_fn_ok, socket_fn=socket_fn_for(ws))
        self.assertEqual(ws.sent[0]["params"]["profile"], "work")

    def test_create_refused_submits_nothing(self) -> None:
        ws = FakeWebSocket(create_error={"code": 4000, "message": "invalid params",
                                         "data": {"reason": "invalid_params"}})
        with self.assertRaises(router.RouterError) as caught:
            self._open(ws)
        self.assertIn("invalid_params", str(caught.exception))
        self.assertEqual(ws.methods(), ["session.create"])

    def test_submit_refused_is_failure(self) -> None:
        ws = FakeWebSocket(submit_error={"code": 4003, "message": "refused", "data": {"reason": "queue_full"}})
        with self.assertRaises(router.RouterError):
            self._open(ws)

    def test_submit_without_answer_is_unknown(self) -> None:
        ws = FakeWebSocket(submit_silent=True)
        _ids, result = self._open(ws)
        self.assertEqual(result, ("local-newchat", "unknown"))

    def test_no_submit_after_the_deadline(self) -> None:
        clock = FakeClock()
        ws = FakeWebSocket(on_create=lambda: setattr(clock, "now", clock.now + 18.9))
        with self.assertRaises(router.RouterError) as caught:
            self._open(ws, deadline=router.Deadline(20, clock=clock))
        self.assertIn("prompt.submit", str(caught.exception))
        self.assertEqual(ws.methods(), ["session.create"])


# =================================================================================================
# Router: the hook
# =================================================================================================

class RecordingOpener:
    def __init__(self, result=("local-newchat", "admitted"), error: Optional[Exception] = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result


def main_identity(sid):
    return ("local-main", "main")


def task_identity(sid):
    return ("local-task", "task")


class HookTests(unittest.TestCase):
    def setUp(self) -> None:
        router._CTX = None

    def test_ordinary_turn_touches_nothing(self) -> None:
        def identity(sid):
            raise AssertionError("identity must not be read for an ordinary turn")
        opener = RecordingOpener()
        for text in ("Add a dark mode toggle", "here", "what's new?"):
            self.assertIsNone(router.route_turn("local-main", text, main_history(text), identity=identity,
                                                opener=opener, budget=5))
        self.assertEqual(opener.calls, [])

    def test_new_in_task_chat_passes_through(self) -> None:
        opener = RecordingOpener()
        self.assertIsNone(router.route_turn("local-task", "new", main_history(), identity=task_identity,
                                            opener=opener, budget=5))
        self.assertIsNone(router.route_turn("local-x", "new", main_history(),
                                            identity=lambda sid: ("local-x", None), opener=opener, budget=5))
        self.assertEqual(opener.calls, [])

    def test_new_opens_chat_and_blocks(self) -> None:
        opener = RecordingOpener()
        result = router.route_turn("phys-main-2", "new", main_history(), identity=main_identity,
                                   opener=opener, budget=5)
        self.assertEqual(result["action"], "block")
        call = opener.calls[0]
        task = "Add a dark mode toggle to the settings page"
        # The task, then the main-chat discussion it came from (ids depend on the task only).
        self.assertEqual(call["task"], router.task_with_context(
            task, "User: what does the export button do?\n\nAssistant: It renders the timeline."))
        self.assertRegex(call["title"], r"^Add dark mode toggle to settings · [0-9a-f]{8}$")
        self.assertEqual(call["ids"], router.derive_ids("local-main", call["title"], task))
        self.assertEqual(result["message"], router.confirmation_message(call["title"], "local-newchat"))
        self.assertIn("@session:local-newchat", result["message"])
        self.assertLess(call["deadline"].remaining(), 5.01)

    def test_retry_of_the_same_turn_uses_the_same_ids(self) -> None:
        first, second = RecordingOpener(), RecordingOpener()
        router.route_turn("local-main", "new", main_history(), identity=main_identity, opener=first, budget=5)
        router.route_turn("local-main", "2", main_history("2"), identity=main_identity, opener=second, budget=5)
        self.assertEqual(first.calls[0]["ids"], second.calls[0]["ids"])
        self.assertEqual(first.calls[0]["title"], second.calls[0]["title"])

    def test_same_task_text_later_gets_its_own_chat(self) -> None:
        later = main_history()
        later[2] = dict(later[2], _row_id=99)
        first, second = RecordingOpener(), RecordingOpener()
        router.route_turn("local-main", "new", main_history(), identity=main_identity, opener=first, budget=5)
        router.route_turn("local-main", "new", later, identity=main_identity, opener=second, budget=5)
        self.assertNotEqual(first.calls[0]["title"], second.calls[0]["title"])
        self.assertNotEqual(first.calls[0]["ids"], second.calls[0]["ids"])

    def test_failure_falls_through_to_the_harness(self) -> None:
        opener = RecordingOpener(error=router.RouterError("gateway attach exit 3: gateway absent"))
        self.assertIsNone(router.route_turn("local-main", "new", main_history(), identity=main_identity,
                                            opener=opener, budget=5))

    def test_unknown_outcome_then_retry_reuses_the_chat(self) -> None:
        opener = RecordingOpener(result=("local-newchat", "unknown"))
        result = router.route_turn("local-main", "new", main_history(), identity=main_identity,
                                   opener=opener, budget=5)
        first = opener.calls[0]
        self.assertEqual(result, {"action": "block", "message": router.pending_message(first["title"])})
        history = main_history()[:-1] + [
            WITHHELD_NEW,
            {"role": "assistant", "content": result["message"]},
            {"role": "user", "content": "new"},
        ]
        retry = RecordingOpener()
        again = router.route_turn("local-main", "new", history, identity=main_identity, opener=retry, budget=5)
        self.assertEqual(retry.calls[0]["title"], first["title"])
        self.assertEqual(retry.calls[0]["ids"], first["ids"])
        self.assertEqual(again["message"], router.confirmation_message(first["title"], "local-newchat"))

    def test_repeat_after_confirmation_is_echoed(self) -> None:
        confirmation = router.confirmation_message("Add dark mode · 1234abcd", "local-newchat")
        history = main_history()[:-1] + [
            WITHHELD_NEW,
            {"role": "assistant", "content": confirmation},
            {"role": "user", "content": "new"},
        ]
        opener = RecordingOpener()
        result = router.route_turn("local-main", "new", history, identity=main_identity, opener=opener, budget=5)
        self.assertEqual(result, {"action": "block", "message": confirmation})
        self.assertEqual(opener.calls, [])
        # ... but only in the main chat
        self.assertIsNone(router.route_turn("local-task", "new", history, identity=task_identity,
                                            opener=opener, budget=5))

    def test_bang_new(self) -> None:
        opener = RecordingOpener()
        history = [{"role": "assistant", "content": "Hello."},
                   {"role": "user", "content": "!new Fix the crash on export", "_row_id": 5}]
        result = router.route_turn("local-main", "!new Fix the crash on export", history,
                                   identity=main_identity, opener=opener, budget=5)
        self.assertEqual(opener.calls[0]["task"], router.task_with_context("Fix the crash on export", "Assistant: Hello."))
        self.assertTrue(opener.calls[0]["title"].startswith("Fix the crash on export · "))
        self.assertEqual(result["action"], "block")
        self.assertIsNone(router.route_turn("local-task", "!new Fix it", history, identity=task_identity,
                                            opener=opener, budget=5))

    def test_attempt_in_flight_is_not_doubled(self) -> None:
        opener = RecordingOpener()
        request = router.find_route_request(main_history(), "new")
        title = router.build_title(request.gist, f"local-main\n{request.task_key}\n{request.task}")
        ids = router.derive_ids("local-main", title, request.task)
        with router._claim(ids.request_id) as mine:
            self.assertTrue(mine)
            result = router.route_turn("local-main", "new", main_history(), identity=main_identity,
                                       opener=opener, budget=5)
        self.assertEqual(result, {"action": "block", "message": router.pending_message(title)})
        self.assertEqual(opener.calls, [])
        router.route_turn("local-main", "new", main_history(), identity=main_identity, opener=opener, budget=5)
        self.assertEqual(len(opener.calls), 1)  # released afterwards

    def test_concurrent_turns_open_once(self) -> None:
        started, release = threading.Event(), threading.Event()
        calls: list = []

        def slow_opener(**kwargs):
            calls.append(kwargs)
            started.set()
            release.wait(5)
            return ("local-newchat", "admitted")

        results: list = []
        worker = threading.Thread(target=lambda: results.append(router.route_turn(
            "local-main", "new", main_history(), identity=main_identity, opener=slow_opener, budget=5)))
        worker.start()
        self.assertTrue(started.wait(5))
        second = router.route_turn("local-main", "new", main_history(), identity=main_identity,
                                   opener=slow_opener, budget=5)
        release.set()
        worker.join(5)
        self.assertEqual(len(calls), 1)
        self.assertTrue(second["message"].startswith(router.PENDING_PREFIX))
        self.assertTrue(results[0]["message"].startswith(router.CONFIRM_PREFIX))

    def test_forks_and_children_never_route(self) -> None:
        opener = RecordingOpener()
        router._CTX = SimpleNamespace(fork_origin=lambda: "side_question", in_delegated_child=lambda: False)
        self.assertIsNone(router.route_turn("local-main", "new", main_history(), identity=main_identity,
                                            opener=opener, budget=5))
        router._CTX = SimpleNamespace(fork_origin=lambda: "", in_delegated_child=lambda: True)
        self.assertIsNone(router.route_turn("local-main", "new", main_history(), identity=main_identity,
                                            opener=opener, budget=5))
        self.assertEqual(opener.calls, [])

    def test_hook_fails_open(self) -> None:
        with FakeHermes(standard_store()) as hermes:
            hermes.fail_store = RuntimeError("locked")
            self.assertIsNone(router.on_pre_llm_call(session_id="local-main", user_message="new",
                                                     conversation_history=main_history(), turn_id="t1"))
        original = router.route_turn
        router.route_turn = lambda *a, **k: (_ for _ in ()).throw(KeyError("boom"))
        try:
            self.assertIsNone(router.on_pre_llm_call(session_id="local-main", user_message="new",
                                                     conversation_history=main_history()))
        finally:
            router.route_turn = original

    def test_register(self) -> None:
        hooks: list = []
        ctx = SimpleNamespace(register_hook=lambda name, cb, **kw: hooks.append((name, cb)))
        router.register(ctx)
        self.assertEqual(hooks, [("pre_llm_call", router.on_pre_llm_call)])
        self.assertIs(router._CTX, ctx)
        router._CTX = None

    def test_full_stack_with_fake_gateway(self) -> None:
        """Hook → identity from the store → attach → socket → create + submit → confirmation."""
        ws = FakeWebSocket(session_id="local-created")
        calls: list = []

        def opener(**kwargs):
            return router.open_task_chat(
                **kwargs,
                attach_fn=lambda deadline: router.gateway_attach(deadline, run=fake_run(calls=calls)),
                socket_fn=socket_fn_for(ws))

        with FakeHermes(standard_store()) as hermes:
            hermes.env["HERMES_SESSION_ID"] = "phys-main-2"  # must not reach the attach child
            os.environ["HERMES_SESSION_CHAT_ID"] = "stale-from-another-turn"
            try:
                result = router.route_turn("phys-main-2", "new", main_history(), "turn-1",
                                           opener=opener, budget=10)
            finally:
                os.environ.pop("HERMES_SESSION_CHAT_ID", None)
        self.assertEqual(result["action"], "block")
        self.assertIn("@session:local-created", result["message"])
        self.assertEqual(ws.methods(), ["session.create", "prompt.submit"])
        self.assertTrue(ws.sent[1]["params"]["text"].startswith(
            "Add a dark mode toggle to the settings page\n\n---\n" + router.CONTEXT_HEADER))
        self.assertNotIn("HERMES_SESSION_CHAT_ID", calls[0][1]["env"])
        self.assertEqual(calls[0][0], ["/opt/hermes/bin/hermes", "gateway", "attach", "--json"])


# =================================================================================================
# Desktop plugin
# =================================================================================================

NODE = shutil.which("node")

_NODE_HOOKS = r"""
import { pathToFileURL } from 'node:url'
import * as mod from 'node:module'
const dir = process.env.STUB_DIR
const map = {
  '@hermes/plugin-sdk': `${dir}/sdk.mjs`,
  'react': `${dir}/react.mjs`,
  'react/jsx-runtime': `${dir}/jsx.mjs`
}
const hooks = {
  resolve(specifier, context, next) {
    if (map[specifier]) return { url: pathToFileURL(map[specifier]).href, shortCircuit: true }
    return next(specifier, context)
  }
}
if (typeof mod.registerHooks === 'function') {
  mod.registerHooks(hooks)
} else {
  const src = `export async function resolve(s, c, n) { const m = ${JSON.stringify(Object.fromEntries(
    Object.entries(map).map(([k, v]) => [k, pathToFileURL(v).href])))}; if (m[s]) return { url: m[s], shortCircuit: true }; return n(s, c) }`
  mod.register('data:text/javascript,' + encodeURIComponent(src))
}
"""

_NODE_STUBS = {
    "sdk.mjs": """
export const TRANSCRIPT_DIRECTIVE_AREA = 'transcript.directives'
export const Button = 'Button'
globalThis.__sent = []
globalThis.__notes = []
globalThis.__submitResult = true
export const host = {
  composer: { submit: (sessionId, text) => { globalThis.__sent.push([sessionId, text]); return globalThis.__submitResult } },
  notify: note => { globalThis.__notes.push(note) }
}
""",
    "react.mjs": """
export function useState(initial) { return [globalThis.__state ?? initial, v => { globalThis.__state = v }] }
""",
    "jsx.mjs": """
export const jsx = (type, props) => ({ type, props })
export const jsxs = jsx
""",
}

_NODE_TEST = r"""
const plugin = (await import(process.env.PLUGIN_URL))
const out = {}
const regs = []
plugin.default.register({ register: c => { regs.push(c); return () => {} } })
out.id = plugin.default.id
out.area = regs[0].area
out.name = regs[0].data.name
const press = (tree, label) => tree.props.children.find(b => b.props.children === label).props.onClick()
let tree = plugin.RouteButtons({ attrs: { title: 'Add "dark" {mode}\n now' }, sessionId: 'local-main', streaming: false })
out.title = tree.props.title
out.labels = tree.props.children.map(b => b.props.children)
out.disabledOpen = tree.props.children.map(b => b.props.disabled)
out.variants = tree.props.children.map(b => b.props.variant ?? 'default')
out.tips = tree.props.children.map(b => b.props.title)
press(tree, 'New chat')
out.sentAfterNew = globalThis.__sent.slice()
out.state = globalThis.__state
tree = plugin.RouteButtons({ attrs: {}, sessionId: 'local-main', streaming: false })
out.disabledAfterClick = tree.props.children.map(b => b.props.disabled)
out.labelsAfterNew = tree.props.children.map(b => b.props.children)
press(tree, 'Here')
out.sentAfterDisabledClick = globalThis.__sent.length
globalThis.__state = undefined
tree = plugin.RouteButtons({ attrs: {}, sessionId: undefined, streaming: true })
out.disabledStreaming = tree.props.children.map(b => b.props.disabled)
globalThis.__submitResult = false
tree = plugin.RouteButtons({ attrs: { title: 42 }, sessionId: undefined, streaming: false })
out.garbageTitle = tree.props.title ?? null
press(tree, 'Here')
out.lastSent = globalThis.__sent[globalThis.__sent.length - 1]
out.notes = globalThis.__notes.length
out.stateAfterFailed = globalThis.__state ?? null
out.rejectsOther = plugin.sendAnswer('local-main', 'rm -rf')
out.longTitle = plugin.cleanTitle('x'.repeat(200)).length
console.log(JSON.stringify(out))
"""


@unittest.skipUnless(NODE, "node not installed")
class DesktopPluginTests(unittest.TestCase):
    def test_syntax(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "plugin.mjs"
            shutil.copy(DESKTOP_PATH, copy)
            proc = subprocess.run([NODE, "--check", str(copy)], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_buttons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for name, text in _NODE_STUBS.items():
                (tmp_path / name).write_text(text)
            (tmp_path / "hooks.mjs").write_text(_NODE_HOOKS)
            (tmp_path / "test.mjs").write_text(_NODE_TEST)
            shutil.copy(DESKTOP_PATH, tmp_path / "plugin.mjs")
            env = {**os.environ, "STUB_DIR": str(tmp_path),
                   "PLUGIN_URL": (tmp_path / "plugin.mjs").as_uri()}
            proc = subprocess.run([NODE, "--no-warnings", "--import", (tmp_path / "hooks.mjs").as_uri(),
                                   str(tmp_path / "test.mjs")], capture_output=True, text=True, env=env,
                                  timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(out["id"], "javy-route")
        self.assertEqual(out["area"], "transcript.directives")
        self.assertEqual(out["name"], "javy-route")
        self.assertEqual(out["labels"], ["New chat", "Here"])
        self.assertEqual(out["variants"], ["default", "outline"])
        self.assertTrue(all(out["tips"]))
        self.assertEqual(out["labelsAfterNew"], ["✓ New chat", "Here"])
        self.assertEqual(out["title"], "Add dark mode now")
        self.assertEqual(out["disabledOpen"], [False, False])
        self.assertEqual(out["sentAfterNew"], [["local-main", "new"]])
        self.assertEqual(out["state"], "new")
        self.assertEqual(out["disabledAfterClick"], [True, True])
        self.assertEqual(out["sentAfterDisabledClick"], 1)
        self.assertEqual(out["disabledStreaming"], [True, True])
        self.assertIsNone(out["garbageTitle"])
        self.assertEqual(out["lastSent"], [None, "here"])
        self.assertEqual(out["notes"], 1)
        self.assertIsNone(out["stateAfterFailed"])
        self.assertFalse(out["rejectsOther"])
        self.assertEqual(out["longTitle"], 60)


# =================================================================================================
# Install script
# =================================================================================================

@unittest.skipIf(os.name == "nt", "bash script")
class InstallScriptTests(unittest.TestCase):
    def run_script(self, *args: str) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if k != "HERMES_HOME"}
        return subprocess.run(["bash", str(INSTALL_SCRIPT), *args], capture_output=True, text=True,
                              timeout=120, env=env)

    def test_syntax(self) -> None:
        proc = subprocess.run(["bash", "-n", str(INSTALL_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_bad_usage(self) -> None:
        self.assertNotEqual(self.run_script().returncode, 0)
        self.assertNotEqual(self.run_script("moon").returncode, 0)
        self.assertNotEqual(self.run_script("vps", "--bogus").returncode, 0)

    def test_laptop_install_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / ".hermes"
            first = self.run_script("laptop", "--hermes-home", str(home))
            self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
            target = home / "desktop-plugins" / "javy-route" / "plugin.js"
            self.assertEqual(target.read_bytes(), DESKTOP_PATH.read_bytes())
            second = self.run_script("laptop", "--hermes-home", str(home))
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertIn("unchanged", second.stdout)
            self.assertIn("Nothing changed.", second.stdout)

    def test_vps_install_copies_backs_up_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "javydev" / ".hermes"
            home.mkdir(parents=True)
            dry = self.run_script("vps", "--hermes-home", str(home), "--no-enable", "--dry-run")
            self.assertEqual(dry.returncode, 0, dry.stderr + dry.stdout)
            self.assertFalse((home / "plugins").exists())
            first = self.run_script("vps", "--hermes-home", str(home), "--no-enable")
            self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
            router_dir = home / "plugins" / "javy-task-router"
            provider_dir = home / "plugins" / "model-providers" / "harness-tree"
            self.assertEqual((router_dir / "__init__.py").read_bytes(), ROUTER_PATH.read_bytes())
            self.assertEqual((router_dir / "plugin.yaml").read_bytes(),
                             (ROUTER_PATH.parent / "plugin.yaml").read_bytes())
            self.assertEqual((provider_dir / "__init__.py").read_bytes(), (ROOT / "__init__.py").read_bytes())
            self.assertEqual(sorted(p.name for p in router_dir.iterdir()), ["__init__.py", "plugin.yaml"])
            self.assertEqual((home / "desktop-plugins" / "javy-route" / "plugin.js").read_bytes(),
                             DESKTOP_PATH.read_bytes())
            self.assertIn("hermes gateway restart", first.stdout)
            second = self.run_script("vps", "--hermes-home", str(home), "--no-enable")
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertIn("Nothing changed.", second.stdout)
            (provider_dir / "__init__.py").write_text("# old provider\n")
            third = self.run_script("vps", "--hermes-home", str(home), "--no-enable")
            self.assertEqual(third.returncode, 0, third.stderr)
            backups = list((home / "backups" / "javy-plugins").rglob("__init__.py"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(), "# old provider\n")
            self.assertEqual((provider_dir / "__init__.py").read_bytes(), (ROOT / "__init__.py").read_bytes())
            no_provider = Path(tmp) / "other" / ".hermes"
            no_provider.mkdir(parents=True)
            fourth = self.run_script("vps", "--hermes-home", str(no_provider), "--no-enable", "--no-provider")
            self.assertEqual(fourth.returncode, 0, fourth.stderr)
            self.assertFalse((no_provider / "plugins" / "model-providers").exists())

    def test_vps_as_root_writes_as_the_profile_owner(self) -> None:
        # Fake `id` (root) and `runuser` (records its arguments and drops `-u USER --`): the
        # script must stage its sources and re-run itself as the profile owner, never copying
        # into the owner's home as root.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            bins = tmp_p / "bin"
            bins.mkdir()
            log = tmp_p / "runuser.log"
            (bins / "id").write_text(
                "#!/bin/sh\n"
                "if [ -n \"$JAVY_PLUGINS_AS_TARGET\" ]; then\n"
                "  case \"$1\" in -u) echo 1000;; -un) echo javydev;; *) exit 0;; esac; exit 0\n"
                "fi\n"
                "case \"$1\" in -u) echo 0;; -un) echo root;; *) exit 0;; esac\n"
            )
            (bins / "runuser").write_text(
                "#!/bin/sh\n"
                f"echo \"$@\" >> {log}\n"
                "[ \"$1\" = -u ] && shift 2\n"
                "[ \"$1\" = -- ] && shift\n"
                "exec \"$@\"\n"
            )
            for name in ("id", "runuser"):
                (bins / name).chmod(0o755)
            home = tmp_p / "javydev" / ".hermes"
            home.mkdir(parents=True)
            env = {k: v for k, v in os.environ.items() if k not in {"HERMES_HOME", "JAVY_PLUGINS_AS_TARGET"}}
            env["PATH"] = f"{bins}:{env.get('PATH', '')}"
            proc = subprocess.run(
                ["bash", str(INSTALL_SCRIPT), "vps", "--hermes-home", str(home), "--no-enable"],
                capture_output=True, text=True, timeout=120, env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertIn("running as javydev", proc.stdout)
            calls = log.read_text().splitlines()
            self.assertEqual(len(calls), 1, calls)
            self.assertTrue(calls[0].startswith("-u javydev -- env JAVY_PLUGINS_AS_TARGET=1"), calls[0])
            self.assertIn("--no-enable", calls[0])
            self.assertNotIn(str(ROOT), calls[0])  # runs the staged copy, not the repo checkout
            router_dir = home / "plugins" / "javy-task-router"
            self.assertEqual((router_dir / "__init__.py").read_bytes(), ROUTER_PATH.read_bytes())
            self.assertEqual(
                (home / "plugins" / "model-providers" / "harness-tree" / "__init__.py").read_bytes(),
                (ROOT / "__init__.py").read_bytes(),
            )
            staged = calls[0].split(" bash ", 1)[1].split(" ", 1)[0]
            self.assertFalse(Path(staged).exists(), "staging dir must be removed")

    def test_vps_requires_an_existing_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = self.run_script("vps", "--hermes-home", str(Path(tmp) / "missing"), "--no-enable")
        self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    import logging

    logging.disable(logging.CRITICAL)  # expected warnings from failure-path tests
    unittest.main(verbosity=1)
