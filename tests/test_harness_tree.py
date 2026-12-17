#!/usr/bin/env python3
"""Comprehensive offline + local-HTTP SSE test suite for hermes-harness-tree."""
from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness_tree.accounts import AccountPool  # noqa: E402
from harness_tree import landing  # noqa: E402
from harness_tree.config import HarnessConfig, StageConfig, _parse_land_mode, load_config  # noqa: E402
from harness_tree.formatting import MarkdownStreamSanitizer, sanitize_markdown_text  # noqa: E402
from harness_tree.projectors import (  # noqa: E402
    AgyStreamProjector,
    ClaudeStreamProjector,
    CodexStreamProjector,
    is_quota_or_rate_error,
    make_projector,
)
from harness_tree.runner import (  # noqa: E402
    build_cli_command,
    enforce_forbidden_paths,
    normalize_effort_for_cli,
)
from harness_tree.server import create_server  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))


def _load_root_plugin():
    spec = importlib.util.spec_from_file_location("harness_tree_plugin_root", str(ROOT / "__init__.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 1. Projectors

check("quota detector catches 429 & quota phrases",
      is_quota_or_rate_error("HTTP 429 Too Many Requests")
      and is_quota_or_rate_error("RESOURCE_EXHAUSTED: quota exceeded")
      and is_quota_or_rate_error("You hit your weekly usage limit")
      and not is_quota_or_rate_error("edited line 4290 cleanly"))

# 1a. Codex projector
cp = make_projector("codex")
assert isinstance(cp, CodexStreamProjector)
codex_lines = [
    json.dumps({"type": "thread.started", "thread_id": "thr_abc123"}),
    json.dumps({"type": "item.updated", "item": {"id": "r1", "type": "reasoning", "text": "Checking "}}),
    json.dumps({"type": "item.completed", "item": {"id": "r1", "type": "reasoning", "text": "Checking files."}}),
    json.dumps({"type": "item.started", "item": {"id": "c1", "type": "command_execution", "command": "git status"}}),
    json.dumps({"type": "item.completed", "item": {"id": "c1", "type": "command_execution", "command": "git status", "exit_code": 0}}),
    json.dumps({"type": "item.completed", "item": {"id": "f1", "type": "file_change", "changes": [{"path": "app/main.py"}]}}),
    json.dumps({"type": "item.updated", "item": {"id": "m1", "type": "agent_message", "text": "Plan: "}}),
    json.dumps({"type": "item.completed", "item": {"id": "m1", "type": "agent_message", "text": "Plan: edit app/main.py"}}),
    json.dumps({"type": "turn.completed", "usage": {"input_tokens": 120, "output_tokens": 45}}),
]
c_reason, c_content = "", ""
for ln in codex_lines:
    for d in cp.feed_line(ln):
        c_reason += d.reasoning
        c_content += d.content
check("CodexStreamProjector dedupes reasoning/content and captures thread_id + usage",
      cp.session_id == "thr_abc123"
      and "Checking files." in c_reason
      and "git status" in c_reason
      and "app/main.py" in c_reason
      and c_content == "Plan: edit app/main.py"
      and cp.usage["prompt_tokens"] == 120
      and cp.usage["completion_tokens"] == 45,
      f"sid={cp.session_id} r={c_reason!r} c={c_content!r} u={cp.usage}")

# 1b. AGY projector
ap = make_projector("agy")
assert isinstance(ap, AgyStreamProjector)
agy_lines = [
    json.dumps({"event": "init", "init": {"conversation_id": "conv-agy-99"}}),
    json.dumps({"event": "step_update", "step_update": {"step_type": "thought", "thought_delta": "Planning edits..."}}),
    json.dumps({"event": "step_update", "step_update": {"step_index": 2, "step_type": "tool", "tool_name": "invoke_subagent", "tool_info": {"Role": "Backend Fixer"}}}),
    json.dumps({"event": "step_update", "step_update": {"step_index": 2, "step_type": "tool", "tool_name": "invoke_subagent", "tool_info": {"Role": "Backend Fixer"}}}),
    json.dumps({"event": "step_update", "step_update": {"step_index": 3, "step_type": "tool", "tool_name": "edit_file", "tool_info": {"Path": "/workspace/app/main.py"}}}),
    json.dumps({"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "Applied edit."}}),
    json.dumps({"event": "result", "result": {"status": "SUCCESS", "conversation_id": "conv-agy-99", "usage": {"input_tokens": 200, "output_tokens": 50}}}),
]
a_reason, a_content = "", ""
for ln in agy_lines:
    for d in ap.feed_line(ln):
        a_reason += d.reasoning
        a_content += d.content
check("AgyStreamProjector streams thinking, deduped native tools/subagents, content, and usage",
      ap.session_id == "conv-agy-99"
      and "Planning edits..." in a_reason
      and a_reason.count("invoke_subagent") == 1
      and "/workspace/app/main.py" in a_reason
      and a_content == "Applied edit."
      and ap.usage["prompt_tokens"] == 200,
      f"sid={ap.session_id} r={a_reason!r} c={a_content!r} u={ap.usage}")

# 1c. Claude projector (partial stream + subagent forwarding + no double emit on assistant summary)
clp = make_projector("claude")
assert isinstance(clp, ClaudeStreamProjector)
claude_lines = [
    json.dumps({"type": "system", "subtype": "init", "session_id": "cl-sess-77"}),
    json.dumps({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "Auditing diff..."}}}),
    json.dumps({"type": "stream_event", "parent_tool_use_id": "toolu_sub1", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "subagent check ok"}}}),
    json.dumps({"type": "stream_event", "event": {"type": "content_block_start", "content_block": {"type": "tool_use", "name": "Bash"}}}),
    json.dumps({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "All gates passed."}}}),
    json.dumps({"type": "assistant", "message": {"content": [
        {"type": "thinking", "thinking": "Auditing diff..."},
        {"type": "tool_use", "name": "Bash", "input": {"command": "pytest -q"}},
        {"type": "text", "text": "All gates passed."},
    ]}}),
    json.dumps({"type": "result", "session_id": "cl-sess-77", "is_error": False, "result": "All gates passed.", "usage": {"input_tokens": 300, "output_tokens": 60}}),
]
cl_reason, cl_content = "", ""
for ln in claude_lines:
    for d in clp.feed_line(ln):
        cl_reason += d.reasoning
        cl_content += d.content
check("ClaudeStreamProjector routes subagent chatter to reasoning and prevents duplicate assistant text",
      clp.session_id == "cl-sess-77"
      and "Auditing diff..." in cl_reason
      and "subagent check ok" in cl_reason
      and "pytest -q" in cl_reason
      and cl_content == "All gates passed."
      and clp.usage["prompt_tokens"] == 300,
      f"sid={clp.session_id} r={cl_reason!r} c={cl_content!r} u={clp.usage}")


# ---------------------------------------------------------------- 2. AccountPool

with tempfile.TemporaryDirectory(prefix="htree_acct_") as td:
    td_p = Path(td)
    pool = AccountPool(td_p / "accounts.json", auth_root=td_p / "auth", cliproxy_url="http://127.0.0.1:8317", cliproxy_api_key="cpa-secret-key")
    s1 = pool.add_slot("claude", "claude-1", label="Dev 1", proxy_url="http://user:pass@10.0.0.1:8080", priority=10)
    s2 = pool.add_slot("claude", "claude-2", label="Dev 2", proxy_url="http://user:pass@10.0.0.2:8080", priority=20)
    s_res = pool.add_slot("claude", "claude-prod", label="Reserve", priority=30, reserve=True)

    mode_bits = stat.S_IMODE((td_p / "accounts.json").stat().st_mode)
    check("accounts.json persisted with 0600 permissions", mode_bits == 0o600, oct(mode_bits))

    listed = pool.list_slots("claude")
    check("list_slots masks proxy password and api_key",
          all("pass" not in json.dumps(x) and "cpa-secret-key" not in json.dumps(x) for x in listed),
          str(listed))

    sel1 = pool.select_slot("claude")
    check("select_slot picks lowest priority primary slot", sel1 is not None and sel1.id == "claude-1", str(sel1))

    pool.bench_slot("claude", "claude-1", "429 rate limit", cooldown_s=300)
    sel2 = pool.select_slot("claude")
    check("bench_slot rolls selection to claude-2", sel2 is not None and sel2.id == "claude-2", str(sel2))

    pool.bench_slot("claude", "claude-2", "429 rate limit", cooldown_s=300)
    sel_none = pool.select_slot("claude", allow_reserve=False)
    sel_res = pool.select_slot("claude", allow_reserve=True)
    check("reserve slot fenced off unless allow_reserve=True",
          sel_none is None and sel_res is not None and sel_res.id == "claude-prod",
          f"none={sel_none} res={sel_res}")

    pool.switch_preferred("claude", "claude-1")
    sel_sw = pool.select_slot("claude")
    check("switch_preferred unbenches and promotes selected slot", sel_sw is not None and sel_sw.id == "claude-1", str(sel_sw))

    env = pool.build_env(s1, "claude", base_env={"PATH": "/usr/bin", "HERMES_SECRET": "nope", "OPENAI_API_KEY": "sk-leak"})
    check("build_env scrubs HERMES_* & unrelated keys and injects CLAUDE_CONFIG_DIR + proxy + cliproxy",
          "HERMES_SECRET" not in env
          and "OPENAI_API_KEY" not in env
          and env.get("CLAUDE_CONFIG_DIR") == s1.home_dir
          and env.get("HTTPS_PROXY") == "http://user:pass@10.0.0.1:8080"
          and env.get("ANTHROPIC_BASE_URL") == "http://127.0.0.1:8317",
          str(env))


# ---------------------------------------------------------------- 3. Forbidden paths & config

with tempfile.TemporaryDirectory(prefix="htree_git_") as td:
    repo = Path(td) / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    (repo / "protected").mkdir()
    (repo / "protected" / "guard.py").write_text("SAFE = True\n", encoding="utf-8")
    (repo / "ok.py").write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    (repo / "protected" / "guard.py").write_text("SAFE = False\n", encoding="utf-8")
    (repo / "protected" / "rogue.py").write_text("evil = 1\n", encoding="utf-8")
    (repo / "ok.py").write_text("X = 2\n", encoding="utf-8")

    reverted = enforce_forbidden_paths(repo, ["protected/"])
    check("enforce_forbidden_paths reverts protected files and preserves allowed edits",
          len(reverted) == 2
          and (repo / "protected" / "guard.py").read_text(encoding="utf-8") == "SAFE = True\n"
          and not (repo / "protected" / "rogue.py").exists()
          and (repo / "ok.py").read_text(encoding="utf-8") == "X = 2\n",
          f"reverted={reverted}")

ex_cfg = load_config(ROOT / "config.example.yaml")
check("config.example.yaml loads cleanly with 3-stage harness-tree and its 5 single models (file replaces presets)",
      "harness-tree" in ex_cfg.pipelines
      and len(ex_cfg.pipelines["harness-tree"]) == 3
      and len(ex_cfg.single_models) == 5
      and "claude-fable" not in ex_cfg.single_models
      and ex_cfg.stage_timeouts["review"] == 5400.0
      and ex_cfg.detach_policy == "cancel"
      and ex_cfg.context_length == 1_000_000,
      f"pipelines={list(ex_cfg.pipelines)} singles={list(ex_cfg.single_models)}")


# ---------------------------------------------------------------- 4. End-to-End HTTP SSE Server (3-stage pipeline + 429 rollover + resume + question stop)

with tempfile.TemporaryDirectory(prefix="htree_e2e_") as td:
    td_p = Path(td)
    ws = td_p / "workspace"
    ws.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=ws, check=True, capture_output=True)
    (ws / "app.py").write_text("print('v1')\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=ws, check=True, capture_output=True)

    bins = td_p / "bin"
    bins.mkdir()

    # Fake codex CLI (supports normal plan AND [QUESTION_FOR_USER] mode)
    fake_codex = bins / "codex"
    fake_codex.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "prompt = sys.argv[-1]\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'codex-t1'}), flush=True)\n"
        "reason = 'Inspecting app.py' + (' [HAS_QA_CONTEXT]' if 'Carbon Q&A:' in prompt else '')\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'id': 'r1', 'type': 'reasoning', 'text': reason}}), flush=True)\n"
        "if 'ASK_ME' in prompt:\n"
        "    msg = '[QUESTION_FOR_USER] Which output format do you prefer?'\n"
        "else:\n"
        "    msg = 'Step 1: update app.py to print v2.'\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': msg}}), flush=True)\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 50, 'output_tokens': 20}}), flush=True)\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o755)

    # Fake agy CLI (slot agy-1 returns 429 quota error; slot agy-2 succeeds and edits app.py!)
    fake_agy = bins / "agy"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "home = os.environ.get('HOME', '')\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1] if '-p' in sys.argv else ''\n"
        "if 'AUTH_FAIL_ALL' in prompt or home.endswith('agy-auth-fail'):\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'ERROR', 'error': 'authentication failed or timed out'}}), flush=True)\n"
        "    sys.exit(1)\n"
        "if home.endswith('agy-1'):\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'ERROR', 'error': '429 RESOURCE_EXHAUSTED quota limit'}}), flush=True)\n"
        "    sys.exit(1)\n"
        "is_plan_mode = ('--mode' in sys.argv and 'plan' in sys.argv)\n"
        "if is_plan_mode:\n"
        "    if ('Upgrade app.py' in prompt) and ('NEVER output' not in prompt):\n"
        "        out_txt = '[FORWARD_TO_TREE]'\n"
        "    else:\n"
        "        out_txt = 'Carbon Q&A: app.py currently prints v2.'\n"
        "    print(json.dumps({'event': 'init', 'init': {'conversation_id': 'agy-gate-1'}}), flush=True)\n"
        "    print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'thought', 'thought_delta': 'Carbon gate check'}}), flush=True)\n"
        "    print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'text_delta': out_txt}}), flush=True)\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'conversation_id': 'agy-gate-1', 'usage': {'input_tokens': 30, 'output_tokens': 12}}}), flush=True)\n"
        "    sys.exit(0)\n"
        "Path('app.py').write_text(\"print('v2')\\n\", encoding='utf-8')\n"
        "print(json.dumps({'event': 'init', 'init': {'conversation_id': 'agy-c2'}}), flush=True)\n"
        "print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'thought', 'thought_delta': 'Spawning Neon worker'}}), flush=True)\n"
        "print(json.dumps({'event': 'step_update', 'step_update': {'step_index': 1, 'step_type': 'tool', 'tool_name': 'edit_file', 'tool_info': {'Path': 'app.py'}}}), flush=True)\n"
        "print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'text_delta': 'Updated app.py to v2.'}}), flush=True)\n"
        "print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'conversation_id': 'agy-c2', 'usage': {'input_tokens': 80, 'output_tokens': 25}}}), flush=True)\n",
        encoding="utf-8",
    )
    fake_agy.chmod(0o755)

    # Fake claude CLI (echoes --resume if passed, verifies diff)
    fake_claude = bins / "claude"
    fake_claude.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "resumed = sys.argv[sys.argv.index('--resume') + 1] if '--resume' in sys.argv else ''\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': resumed or 'cl-s1'}), flush=True)\n"
        "print(json.dumps({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'delta': {'type': 'thinking_delta', 'thinking': 'Reviewing app.py diff'}}}), flush=True)\n"
        "out = f'Verified v2 cleanly (resumed={resumed}).'\n"
        "print(json.dumps({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': out}}}), flush=True)\n"
        "print(json.dumps({'type': 'result', 'session_id': resumed or 'cl-s1', 'is_error': False, 'result': out, 'usage': {'input_tokens': 90, 'output_tokens': 30}}), flush=True)\n",
        encoding="utf-8",
    )
    fake_claude.chmod(0o755)

    cfg = HarnessConfig(
        readonly_sandbox="off",  # fake CLIs log into the test dir; sandbox tested in test_fix_findings
        host="127.0.0.1",
        port=0,
        api_key="test-bearer-token",
        workspace_dir=ws,
        state_dir=td_p / "state",
        cli_commands={"codex": str(fake_codex), "agy": str(fake_agy), "claude": str(fake_claude)},
        test_commands=["python3 -m py_compile app.py"],
        config_path=td_p / "config.yaml",
    )
    pool = AccountPool(cfg.state_dir / "accounts.json", auth_root=cfg.state_dir / "auth")
    pool.add_slot("codex", "codex-1", priority=10)
    pool.add_slot("agy", "agy-1", priority=10)
    pool.add_slot("agy", "agy-2", priority=20)
    pool.add_slot("claude", "claude-1", priority=10)

    srv = create_server(cfg, pool=pool)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    hdrs = {"Authorization": "Bearer test-bearer-token", "Content-Type": "application/json"}

    try:
        # Auth rejection check
        try:
            urllib.request.urlopen(urllib.request.Request(f"{base}/v1/chat/completions", data=b"{}", headers={"Content-Type": "application/json"}), timeout=10)
            check("rejects missing Bearer token with 401", False, "unexpected 200")
        except urllib.error.HTTPError as he:
            check("rejects missing Bearer token with 401", he.code == 401, str(he.code))

        # /v1/models check
        mods = json.loads(urllib.request.urlopen(urllib.request.Request(f"{base}/v1/models", headers=hdrs), timeout=10).read())
        mod_ids = {m["id"] for m in mods["data"]}
        check("/v1/models lists harness-tree and native single models (no stale claude-fable preset)",
              {"harness-tree", "codex-plan", "agy-neon-xhigh", "claude-opus"}.issubset(mod_ids)
              and "claude-fable" not in mod_ids,
              str(sorted(mod_ids)))
        check("/v1/models advertises context_length on every entry (Hermes sizes its history from it)",
              all(int(m.get("context_length") or 0) == cfg.context_length > 0 for m in mods["data"]),
              str([m.get("context_length") for m in mods["data"]]))

        # Full 3-stage SSE streaming + agy-1 -> agy-2 429 auto-rollover
        req_sse = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "harness-tree",
                "stream": True,
                "harness_session_id": "hermes-sess-1",
                "messages": [{"role": "user", "content": "Upgrade app.py to v2"}],
            }).encode("utf-8"),
            headers=hdrs,
        )
        sse_reasoning, sse_content, saw_done = "", "", False
        with urllib.request.urlopen(req_sse, timeout=30) as resp:
            for raw_ln in resp:
                ln = raw_ln.decode("utf-8").strip()
                if not ln.startswith("data: "):
                    continue
                payload = ln[6:]
                if payload == "[DONE]":
                    saw_done = True
                    continue
                obj = json.loads(payload)
                for ch in obj.get("choices") or []:
                    delta = ch.get("delta") or {}
                    sse_reasoning += delta.get("reasoning_content") or ""
                    sse_content += delta.get("content") or ""
        check("3-stage SSE streams Codex + AGY rollover (agy-1->agy-2) + Opus review live",
              saw_done
              and "Inspecting app.py" in sse_reasoning
              and "agy-1" in sse_reasoning
              and "Spawning Neon worker" in sse_reasoning
              and "Reviewing app.py diff" in sse_reasoning
              and "Verified v2 cleanly" in sse_content
              and (ws / "app.py").read_text(encoding="utf-8") == "print('v2')\n",
              f"done={saw_done} content={sse_content!r} reason_len={len(sse_reasoning)}")

        # [QUESTION_FOR_USER] stops after Stage 1
        req_q = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "harness-tree",
                "stream": False,
                "harness_session_id": "hermes-sess-q",
                "messages": [{"role": "user", "content": "ASK_ME about format"}],
            }).encode("utf-8"),
            headers=hdrs,
        )
        q_resp = json.loads(urllib.request.urlopen(req_q, timeout=20).read())
        q_msg = q_resp["choices"][0]["message"]
        check("[QUESTION_FOR_USER] halts after Stage 1 and returns question",
              "Which output format" in (q_msg.get("content") or "")
              and "Spawning Neon worker" not in (q_msg.get("reasoning_content") or ""),
              str(q_msg))

        # Single model multi-turn --resume continuity
        for turn_i in (1, 2):
            req_r = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "claude-opus",
                    "stream": False,
                    "harness_session_id": "hermes-resume-test",
                    "messages": [{"role": "user", "content": f"turn {turn_i}"}],
                }).encode("utf-8"),
                headers=hdrs,
            )
            r_resp = json.loads(urllib.request.urlopen(req_r, timeout=20).read())
            r_txt = r_resp["choices"][0]["message"]["content"]
            if turn_i == 2:
                check("single-harness session passes --resume <id> on follow-up turn",
                      "resumed=cl-s1" in r_txt, r_txt)

        # Hermes plugin root __init__.py integration test
        os.environ["HARNESS_TREE_BASE_URL"] = f"{base}/v1"
        os.environ["HARNESS_TREE_API_KEY"] = "test-bearer-token"
        try:
            plug = _load_root_plugin()
            prof = plug.build_profile()
            check("Hermes plugin ProviderProfile sets base_url and build_extra_body",
                  prof.name == "harness-tree"
                  and prof.base_url == f"{base}/v1"
                  and prof.build_extra_body(session_id="abc") == {"harness_session_id": "abc"},
                  f"name={prof.name} url={prof.base_url}")

            registered_tools = {}
            class _FakeCtx:
                def register_tool(self, name, **kw):
                    registered_tools[name] = kw["handler"]
            plug.register(_FakeCtx())
            tool_res = registered_tools["harness_accounts"](action="list", provider="agy")
            check("harness_accounts plugin tool lists slots over live HTTP",
                  "agy-1" in json.dumps(tool_res) and "agy-2" in json.dumps(tool_res),
                  str(tool_res))

            # Codex alias normalization check
            codex_cmd = build_cli_command(
                cfg,
                StageConfig(name="Plan", provider="codex", model="gpt-astra-6.3", effort="xhigh", mode="plan", sandbox="read-only"),
                "plan prompt",
            )
            check(
                "build_cli_command normalizes gpt-astra-6.3 alias to gpt-6.3-astra",
                "gpt-6.3-astra" in codex_cmd and 'model_reasoning_effort="xhigh"' in codex_cmd,
                str(codex_cmd),
            )

            # GET /studio returns Flowchart UI HTML without leaking api_key
            studio_html = urllib.request.urlopen(f"{base}/studio", timeout=10).read().decode("utf-8")
            check(
                "GET /studio serves interactive Flowchart Studio HTML without leaking API key",
                "JAVY Agent Tree" in studio_html
                and "<svg" in studio_html
                and "test-bearer-token" not in studio_html,
                f"len={len(studio_html)}",
            )

            # GET /v1/tree and POST /v1/tree + harness_tree_config chat tool + parallel branches
            tree_get_raw = registered_tools["harness_tree_config"](action="get")
            tree_get = json.loads(tree_get_raw)
            check(
                "harness_tree_config(get) reads pipelines and never leaks api_key",
                tree_get.get("ok") is True
                and "harness-tree" in (tree_get.get("pipelines") or {})
                and "test-bearer-token" not in tree_get_raw,
                tree_get_raw[:200],
            )

            parallel_stages = [
                {
                    "name": "Dual Planners",
                    "provider": "codex",
                    "model": "gpt-6.3-astra",
                    "effort": "xhigh",
                    "mode": "plan",
                    "sandbox": "read-only",
                    "branches": [
                        {
                            "name": "Branch Alpha",
                            "provider": "codex",
                            "model": "gpt-6.3-astra",
                            "effort": "xhigh",
                            "mode": "plan",
                            "sandbox": "read-only",
                        },
                        {
                            "name": "Branch Beta",
                            "provider": "codex",
                            "model": "gpt-6.3-astra",
                            "effort": "high",
                            "mode": "plan",
                            "sandbox": "read-only",
                        },
                    ],
                },
                {
                    "name": "Reviewer",
                    "provider": "claude",
                    "model": "opus",
                    "effort": "max",
                    "mode": "review",
                    "sandbox": "workspace-write",
                },
            ]
            upsert_raw = registered_tools["harness_tree_config"](
                action="upsert_pipeline",
                pipeline_id="parallel-demo",
                stages=parallel_stages,
            )
            upsert_obj = json.loads(upsert_raw)
            saved_disk = (td_p / "config.yaml").read_text(encoding="utf-8") if (td_p / "config.yaml").is_file() else ""
            check(
                "harness_tree_config(upsert_pipeline) hot-reloads and persists config without secrets",
                upsert_obj.get("ok") is True
                and "parallel-demo" in (upsert_obj.get("pipelines") or {})
                and "parallel-demo" in saved_disk
                and "test-bearer-token" not in saved_disk,
                upsert_raw[:200],
            )

            # Execute the parallel-demo 2-branch fan-out pipeline end-to-end
            req_par = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "parallel-demo",
                    "stream": False,
                    "harness_session_id": "hermes-par-1",
                    "messages": [{"role": "user", "content": "Review parallel architecture"}],
                }).encode("utf-8"),
                headers=hdrs,
            )
            par_resp = json.loads(urllib.request.urlopen(req_par, timeout=30).read())
            par_msg = par_resp["choices"][0]["message"]
            par_reason = par_msg.get("reasoning_content") or ""
            par_content = par_msg.get("content") or ""
            check(
                "parallel fan-out stage executes both branches concurrently and feeds Reviewer",
                "2 parallel branches" in par_reason
                and "[Branch Alpha]" in par_reason
                and "[Branch Beta]" in par_reason
                and "verified" in par_content.lower(),
                f"reason={par_reason[:220]!r} content={par_content[:120]!r}",
            )

            # Carbon medium gate CLI normalization + read-only --mode plan check
            gate_cmd_explicit = build_cli_command(
                cfg,
                StageConfig(
                    name="Front-Door Q&A",
                    provider="agy",
                    model="gemini-4-carbon-medium",
                    effort="medium",
                    mode="gate",
                    sandbox="read-only",
                    extra_settings={"useG1Credits": False},
                ),
                "gate prompt",
            )
            gate_cmd_norm = build_cli_command(
                cfg,
                StageConfig(
                    name="Front-Door Q&A",
                    provider="agy",
                    model="gemini-4-carbon",
                    effort="medium",
                    mode="gate",
                    sandbox="read-only",
                ),
                "gate prompt",
            )
            check(
                "build_cli_command normalizes gemini-4-carbon -> gemini-4-carbon-medium and enforces read-only --mode plan for gate",
                "gemini-4-carbon-medium" in gate_cmd_explicit
                and "--mode" in gate_cmd_explicit
                and "plan" in gate_cmd_explicit
                and "gemini-4-carbon-medium" in gate_cmd_norm
                and "--effort" not in gate_cmd_norm,
                f"explicit={gate_cmd_explicit} norm={gate_cmd_norm}",
            )

            # Gated 4-stage pipeline: Q&A stops at Carbon Gate; coding task forwards to Planner->Executor->Reviewer
            gated_stages = [
                {
                    "name": "Front-Door Q&A",
                    "provider": "agy",
                    "model": "gemini-4-carbon-medium",
                    "effort": "medium",
                    "mode": "gate",
                    "sandbox": "read-only",
                    "extra_settings": {"useG1Credits": False},
                },
                {
                    "name": "Planner",
                    "provider": "codex",
                    "model": "gpt-6.3-astra",
                    "effort": "xhigh",
                    "mode": "plan",
                    "sandbox": "read-only",
                },
                {
                    "name": "Executor",
                    "provider": "agy",
                    "model": "gemini-4-neon-xhigh",
                    "effort": "xhigh",
                    "mode": "exec",
                    "sandbox": "workspace-write",
                },
                {
                    "name": "Reviewer",
                    "provider": "claude",
                    "model": "opus",
                    "effort": "max",
                    "mode": "review",
                    "sandbox": "workspace-write",
                },
            ]
            registered_tools["harness_tree_config"](
                action="upsert_pipeline",
                pipeline_id="gated-demo",
                stages=gated_stages,
            )

            # 1) Pure question stops at Carbon medium gate (0 Codex/Claude turns, app.py untouched)
            (ws / "app.py").write_text("print('v1-untouched')\n", encoding="utf-8")
            req_qa = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "gated-demo",
                    "stream": False,
                    "harness_session_id": "hermes-gate-1",
                    "messages": [{"role": "user", "content": "Remind me how app.py works"}],
                }).encode("utf-8"),
                headers=hdrs,
            )
            qa_resp = json.loads(urllib.request.urlopen(req_qa, timeout=20).read())
            qa_msg = qa_resp["choices"][0]["message"]
            check(
                "mode='gate' answers Q&A directly via Carbon medium without waking Planner/Executor/Reviewer",
                "Carbon Q&A:" in (qa_msg.get("content") or "")
                and "Inspecting app.py" not in (qa_msg.get("reasoning_content") or "")
                and "Spawning Neon worker" not in (qa_msg.get("reasoning_content") or "")
                and (ws / "app.py").read_text(encoding="utf-8") == "print('v1-untouched')\n",
                str(qa_msg)[:240],
            )

            # 2) Follow-up coding task forwards verbatim + prior Q&A context into Planner -> Executor -> Reviewer
            req_fw = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "gated-demo",
                    "stream": False,
                    "harness_session_id": "hermes-gate-1",
                    "messages": [
                        {"role": "user", "content": "Remind me how app.py works"},
                        {"role": "assistant", "content": "Carbon Q&A: app.py currently prints v2."},
                        {"role": "user", "content": "Upgrade app.py now"},
                    ],
                }).encode("utf-8"),
                headers=hdrs,
            )
            fw_resp = json.loads(urllib.request.urlopen(req_fw, timeout=30).read())
            fw_msg = fw_resp["choices"][0]["message"]
            fw_reason = fw_msg.get("reasoning_content") or ""
            fw_content = fw_msg.get("content") or ""
            sess_data = json.loads((cfg.state_dir / "sessions.json").read_text(encoding="utf-8"))
            gate_sess_rec = sess_data.get("hermes-gate-1") or {}
            check(
                "mode='gate' forwards dev prompt without leaking marker, keeps agy:gate separate from agy, and passes Q&A context to Planner",
                "[FORWARD_TO_TREE]" not in fw_content
                and "Verified v2 cleanly" in fw_content
                and "HAS_QA_CONTEXT" in fw_reason
                and "Spawning Neon worker" in fw_reason
                and gate_sess_rec.get("agy:gate") == "agy-gate-1"
                and gate_sess_rec.get("agy") == "agy-c2"
                and (ws / "app.py").read_text(encoding="utf-8") == "print('v2')\n",
                f"content={fw_content!r} sess={gate_sess_rec}",
            )

            # 3) !code prefix bypasses gate in 0ms
            req_bypass = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "gated-demo",
                    "stream": False,
                    "harness_session_id": "hermes-gate-bypass",
                    "messages": [{"role": "user", "content": "!code Upgrade app.py directly"}],
                }).encode("utf-8"),
                headers=hdrs,
            )
            bp_resp = json.loads(urllib.request.urlopen(req_bypass, timeout=30).read())
            bp_msg = bp_resp["choices"][0]["message"]
            bp_reason = bp_msg.get("reasoning_content") or ""
            check(
                "!code prefix skips Front-Door Q&A gate in 0ms straight to Planner",
                "Prefix bypass" in bp_reason
                and "Carbon gate check" not in bp_reason
                and "Verified v2 cleanly" in (bp_msg.get("content") or ""),
                f"reason={bp_reason[:220]!r}",
            )

            # 4) Auth error in SSE stream emits only ONE [Harness Error] when no fallback exists (never duplicate lines)
            req_auth_err = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "gated-demo",
                    "stream": True,
                    "harness_session_id": "hermes-auth-single-err",
                    "messages": [{"role": "user", "content": "AUTH_FAIL_ALL hi"}],
                }).encode("utf-8"),
                headers=hdrs,
            )
            ae_raw = urllib.request.urlopen(req_auth_err, timeout=20).read().decode("utf-8")
            ae_content = ""
            for ln in ae_raw.splitlines():
                if ln.startswith("data: ") and ln != "data: [DONE]":
                    ev = json.loads(ln[6:])
                    ae_content += (ev["choices"][0].get("delta") or {}).get("content") or ""
            check(
                "CLI auth error ends the turn with exactly one clear failure line (stage + reason), no duplicates",
                ae_content.count("✗ ") == 1
                and "[Harness Error]" not in ae_content
                and "Stage 1/" in ae_content
                and "authentication failed or timed out" in ae_content,
                f"content={ae_content!r}",
            )
            # Unbench agy-2 after AUTH_FAIL_ALL benched it
            srv.pool.unbench_slot("agy", "agy-2")

            # 5) Gate with fallback_providers recovers cleanly from auth failure with zero [Harness Error]
            gated_with_fb = [dict(st) for st in gated_stages]
            gated_with_fb[0] = {
                **gated_stages[0],
                "fallback_providers": [
                    {"provider": "codex", "model": "gpt-6.3-astra", "effort": "medium"}
                ],
            }
            registered_tools["harness_tree_config"](
                action="upsert_pipeline",
                pipeline_id="gated-fb-demo",
                stages=gated_with_fb,
            )
            req_fb = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "gated-fb-demo",
                    "stream": False,
                    "harness_session_id": "hermes-gate-fb",
                    "messages": [{"role": "user", "content": "AUTH_FAIL_ALL remind me"}],
                }).encode("utf-8"),
                headers=hdrs,
            )
            fb_resp = json.loads(urllib.request.urlopen(req_fb, timeout=20).read())
            fb_msg = fb_resp["choices"][0]["message"]
            fb_content = fb_msg.get("content") or ""
            fb_reason = fb_msg.get("reasoning_content") or ""
            check(
                "Front-Door Q&A auth failure falls back to codex cleanly without leaking [Harness Error]",
                "[Harness Error]" not in fb_content
                and "falling back to codex" in fb_reason
                and "Step 1: update app.py" in fb_content,
                f"content={fb_content!r} reason={fb_reason[-220:]!r}",
            )
            srv.pool.unbench_slot("agy", "agy-2")

            # 6) Multi-slot auth error on priority-1 slot rolls over to priority-10 slot cleanly
            srv.pool.add_slot("agy", "agy-auth-fail", priority=1)
            req_roll = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "gated-demo",
                    "stream": False,
                    "harness_session_id": "hermes-auth-rollover",
                    "messages": [{"role": "user", "content": "Remind me how app.py works"}],
                }).encode("utf-8"),
                headers=hdrs,
            )
            rl_resp = json.loads(urllib.request.urlopen(req_roll, timeout=20).read())
            rl_msg = rl_resp["choices"][0]["message"]
            check(
                "Auth error on primary agy slot rolls over automatically to next ready agy slot",
                "[Harness Error]" not in (rl_msg.get("content") or "")
                and "Carbon Q&A:" in (rl_msg.get("content") or "")
                and "Account 'agy-auth-fail' auth failed" in (rl_msg.get("reasoning_content") or ""),
                f"content={rl_msg.get('content')!r} reason={rl_msg.get('reasoning_content')!r}",
            )
        finally:
            os.environ.pop("HARNESS_TREE_BASE_URL", None)
            os.environ.pop("HARNESS_TREE_API_KEY", None)

        # Unconfigured Hermes profile must not register harness_accounts tool
        prev_hermes_home = os.environ.get("HERMES_HOME")
        try:
            with tempfile.TemporaryDirectory(prefix="hermes_unconfigured_") as empty_home:
                os.environ["HERMES_HOME"] = empty_home
                unconfigured_tools = {}

                class _UnconfiguredCtx:
                    def register_tool(self, name, **kw):
                        unconfigured_tools[name] = kw["handler"]

                plug.register(_UnconfiguredCtx())
                check(
                    "harness_accounts tool stays unregistered in unrelated Hermes profiles",
                    len(unconfigured_tools) == 0,
                    str(unconfigured_tools),
                )

            # Pure-UI mode: tools_enabled: false skips outer Hermes tool registration even when provider is active
            with tempfile.TemporaryDirectory(prefix="hermes_pure_ui_") as pure_ui_home:
                os.environ["HERMES_HOME"] = pure_ui_home
                (Path(pure_ui_home) / "config.yaml").write_text(
                    "model:\n  provider: harness-tree\n  default: harness-tree\n"
                    "harness_tree:\n  base_url: http://127.0.0.1:8320/v1\n  tools_enabled: false\n",
                    encoding="utf-8",
                )
                pure_ui_tools = {}

                class _PureUICtx:
                    def register_tool(self, name, **kw):
                        pure_ui_tools[name] = kw["handler"]

                plug.register(_PureUICtx())
                check(
                    "tools_enabled: false prevents outer Hermes tool registration in pure-UI mode",
                    len(pure_ui_tools) == 0,
                    str(pure_ui_tools),
                )
        finally:
            if prev_hermes_home is None:
                os.environ.pop("HERMES_HOME", None)
            else:
                os.environ["HERMES_HOME"] = prev_hermes_home

        # Default auxiliary model must stay strictly read-only (Carbon Medium, never workspace-write Neon)
        prof_check = plug.build_profile()
        check(
            "DEFAULT_AUX_MODEL pins read-only agy-carbon-medium",
            plug.DEFAULT_AUX_MODEL == "agy-carbon-medium"
            and prof_check.default_aux_model == "agy-carbon-medium",
            f"const={plug.DEFAULT_AUX_MODEL!r} profile={prof_check.default_aux_model!r}",
        )

        # Hermes wrapper system prompt hygiene: strip Nous boilerplate + volatile tags around JAVY SOUL.md,
        # while preserving non-Hermes system prompts verbatim.
        from harness_tree.pipeline import _extract_user_prompt

        wrapped_sys = (
            "You are Hermes Agent, created by Nous Research.\n"
            "Use desktop_preview and cua-driver for GUI automation.\n\n"
            "# Javy Editing Dev Agent\n\n"
            "## Strict Scope & Isolation\n"
            "- Scope: JAVY Editing only.\n\n"
            "<available_skills>\n- metaads\n- whatsapp-outreach\n</available_skills>\n"
            "<memory_context>personal note</memory_context>\n"
            "[Current time: 2026-12-15 17:30 UTC]\n"
        )
        cleaned_prompt = _extract_user_prompt(
            [
                {"role": "system", "content": wrapped_sys},
                {"role": "user", "content": "Check auth flow"},
            ],
            include_context=True,
        )
        check(
            "_extract_user_prompt strips Hermes preamble and volatile skill/memory blocks around JAVY SOUL.md",
            "# Javy Editing Dev Agent" in cleaned_prompt
            and "Scope: JAVY Editing only." in cleaned_prompt
            and "Nous Research" not in cleaned_prompt
            and "cua-driver" not in cleaned_prompt
            and "metaads" not in cleaned_prompt
            and "personal note" not in cleaned_prompt
            and "Current time:" not in cleaned_prompt,
            cleaned_prompt,
        )

        plain_sys_prompt = _extract_user_prompt(
            [
                {"role": "system", "content": "You are a context compressor. Summarize concisely."},
                {"role": "user", "content": "Conversation log here"},
            ],
            include_context=True,
        )
        check(
            "_extract_user_prompt preserves non-Hermes system prompts verbatim",
            "You are a context compressor. Summarize concisely." in plain_sys_prompt,
            plain_sys_prompt,
        )

        # ---------------------------------------------------------------- 5. Reasoning-effort & session isolation
        codex_resume_cmd = build_cli_command(
            cfg,
            StageConfig(name="Planner", provider="codex", model="gpt-astra-6.3", effort="xhigh", mode="plan", sandbox="read-only"),
            "follow up plan",
            resume_id="thr_abc",
        )
        check(
            "codex exec resume preserves --model gpt-6.3-astra and -c model_reasoning_effort=\"xhigh\"",
            codex_resume_cmd[1:5] == ["exec", "resume", "thr_abc", "--json"]
            and "--model" in codex_resume_cmd
            and "gpt-6.3-astra" in codex_resume_cmd
            and 'model_reasoning_effort="xhigh"' in codex_resume_cmd
            and codex_resume_cmd[-1] == "follow up plan",
            str(codex_resume_cmd),
        )

        check(
            "normalize_effort_for_cli clamps ultra/minimal/none/extra-high safely per CLI",
            normalize_effort_for_cli("codex", "gpt-6.3-astra", "ultra") == "max"
            and normalize_effort_for_cli("codex", "gpt-6.3-astra", "minimal") == "low"
            and normalize_effort_for_cli("codex", "gpt-6.3-astra", "none") == "low"
            and normalize_effort_for_cli("codex", "gpt-6.3-astra", "extra high") == "xhigh"
            and normalize_effort_for_cli("codex", "gpt-5.2-codex", "max") == "xhigh"
            and normalize_effort_for_cli("claude", "opus", "ultra") == "max"
            and normalize_effort_for_cli("claude", "opus", "minimal") == "low"
            and normalize_effort_for_cli("claude", "opus", "none") == "low"
            and normalize_effort_for_cli("agy", "gemini-4-neon-xhigh", "ultra") == "max"
            and normalize_effort_for_cli("agy", "gemini-4-carbon", "minimal") == "low",
            "clamping mismatch",
        )

        # Outer Hermes reasoning_effort / reasoning fields must NOT override per-stage Agent Tree efforts
        req_outer_eff = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "harness-tree",
                "stream": False,
                "reasoning_effort": "minimal",
                "reasoning": {"enabled": True, "effort": "low"},
                "harness_session_id": "hermes-outer-eff-test",
                "messages": [{"role": "user", "content": "Upgrade app.py with outer effort ignored"}],
            }).encode("utf-8"),
            headers=hdrs,
        )
        oe_resp = json.loads(urllib.request.urlopen(req_outer_eff, timeout=30).read())
        oe_reason = oe_resp["choices"][0]["message"].get("reasoning_content") or ""
        check(
            "outer Hermes reasoning_effort/reasoning fields are ignored and per-stage efforts stay xhigh/max",
            "(codex / gpt-6.3-astra · xhigh)" in oe_reason
            and "(agy / gemini-4-neon-xhigh · xhigh)" in oe_reason
            and "(claude / opus · max)" in oe_reason,
            oe_reason[:300],
        )

        # Separate codex:plan vs codex:review sessions in a 2-stage codex pipeline
        codex_dual_stages = [
            {"name": "Plan", "provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "mode": "plan", "sandbox": "read-only"},
            {"name": "Verify", "provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "mode": "review", "sandbox": "workspace-write"},
        ]
        urllib.request.urlopen(
            urllib.request.Request(
                f"{base}/v1/tree",
                data=json.dumps({"action": "upsert_pipeline", "pipeline_id": "codex-dual-mode", "stages": codex_dual_stages}).encode("utf-8"),
                headers=hdrs,
            ),
            timeout=10,
        ).read()
        urllib.request.urlopen(
            urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "codex-dual-mode",
                    "stream": False,
                    "harness_session_id": "hermes-codex-dual",
                    "messages": [{"role": "user", "content": "Plan and verify"}],
                }).encode("utf-8"),
                headers=hdrs,
            ),
            timeout=20,
        ).read()
        dual_sess = json.loads((cfg.state_dir / "sessions.json").read_text(encoding="utf-8")).get("hermes-codex-dual") or {}
        check(
            "pipeline isolates codex:plan and codex:review sessions instead of colliding on bare codex",
            dual_sess.get("codex:plan") == "codex-t1" and dual_sess.get("codex:review") == "codex-t1",
            str(dual_sess),
        )

        # ---------------------------------------------------------------- 6. MarkdownStreamSanitizer & inline images
        import base64 as _b64
        tiny_png = _b64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII="
        )
        logo_path = ws / "icon-512.png"
        logo_path.write_bytes(tiny_png)

        # Split-chunk streaming sanitizer test
        raw_md = (
            "Clicks via ([cdp.py](file:///workspace/v3/app/cdp.py#L10-L20) · "
            "[`flow_driver.py`](file:///workspace/v3/flow_driver.py) · "
            "[Screenshot (1).py](file:///workspace/v3/Screenshot (1).py)) and [icon-512.png](file://"
            + str(logo_path)
            + ")\n"
            + f"![Javy Logo](file://{logo_path})\n"
            + "See [Docs](https://example.com/docs), arr[0], [1] note, "
            + "inline `[keep.py](file:///workspace/v3/keep.py)`, "
            + "and ![leak](file:///etc/hosts)\n"
            + "```markdown\n[fenced.py](file:///workspace/v3/fenced.py)\n```\n"
        )
        san = MarkdownStreamSanitizer(ws)
        streamed_out = "".join(san.feed(raw_md[i : i + 7]) for i in range(0, len(raw_md), 7)) + san.flush()
        expected_b64 = _b64.b64encode(tiny_png).decode("ascii")
        check(
            "MarkdownStreamSanitizer cleans split-chunk file:// links, inlines workspace PNGs, preserves web/code, blocks /etc",
            "(`cdp.py` · `flow_driver.py` · `Screenshot (1).py`) and `icon-512.png`" in streamed_out
            and f"![Javy Logo](data:image/png;base64,{expected_b64})" in streamed_out
            and "[Docs](https://example.com/docs)" in streamed_out
            and "arr[0], [1] note" in streamed_out
            and "`[keep.py](file:///workspace/v3/keep.py)`" in streamed_out
            and "[fenced.py](file:///workspace/v3/fenced.py)" in streamed_out
            and "file:///etc/hosts" not in streamed_out
            and "data:" not in streamed_out.split("and `leak`")[1] if "and `leak`" in streamed_out else False,
            streamed_out[:400],
        )

        # Live SSE E2E test confirming server.py sanitizes file:// links & inlines workspace PNGs
        fake_md_cli = bins / "fake_md_cli"
        fake_md_cli.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            f"logo = {str(logo_path)!r}\n"
            "chunks = [\n"
            "  'Files: [cdp.',\n"
            "  'py](file:///workspace/v3/cdp.py#L4) ',\n"
            "  'and ![Logo](file://' + logo + ')\\n',\n"
            "]\n"
            "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 'md-1'}), flush=True)\n"
            "for ch in chunks:\n"
            "    print(json.dumps({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': ch}}}), flush=True)\n"
            "print(json.dumps({'type': 'result', 'session_id': 'md-1', 'is_error': False, 'result': ''.join(chunks)}), flush=True)\n",
            encoding="utf-8",
        )
        fake_md_cli.chmod(0o755)
        orig_claude_cmd = cfg.cli_commands["claude"]
        cfg.cli_commands["claude"] = str(fake_md_cli)
        try:
            req_md_sse = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": "claude-opus",
                    "stream": True,
                    "harness_session_id": "hermes-md-sse",
                    "messages": [{"role": "user", "content": "show logo and files"}],
                }).encode("utf-8"),
                headers=hdrs,
            )
            md_sse_content = ""
            with urllib.request.urlopen(req_md_sse, timeout=20) as resp:
                for raw_ln in resp:
                    ln = raw_ln.decode("utf-8").strip()
                    if ln.startswith("data: ") and ln != "data: [DONE]":
                        ev = json.loads(ln[6:])
                        md_sse_content += (ev["choices"][0].get("delta") or {}).get("content") or ""
            check(
                "Live SSE server sanitizes split file:// links to backticks and inlines workspace PNGs as data URIs",
                "Files: `cdp.py`" in md_sse_content
                and f"![Logo](data:image/png;base64,{expected_b64})" in md_sse_content
                and "file:///" not in md_sse_content,
                md_sse_content[:300],
            )
        finally:
            cfg.cli_commands["claude"] = orig_claude_cmd
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------- 7. Per-chat worktree isolation + host land queue

from harness_tree.pipeline import (  # noqa: E402
    HarnessOrchestrator,
    SessionStore,
    _build_reviewer_prompt,
    _chat_slug,
)


def _g(cwd: Path, *args: str, input_text: str | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    full_env = dict(os.environ)
    full_env["GIT_TERMINAL_PROMPT"] = "0"
    if env:
        full_env.update(env)
    try:
        return subprocess.run(
            ["git", "-c", "commit.gpgsign=false", *args],
            cwd=str(cwd),
            input=input_text,
            capture_output=True,
            text=True,
            check=False,
            env=full_env,
        )
    except (FileNotFoundError, NotADirectoryError) as exc:  # missing worktree -> failed check, not a crash
        return subprocess.CompletedProcess(["git", *args], 127, "", str(exc))


_LANDER_ID = {
    "GIT_AUTHOR_NAME": "Fake Lander",
    "GIT_AUTHOR_EMAIL": "lander@example.com",
    "GIT_COMMITTER_NAME": "Fake Lander",
    "GIT_COMMITTER_EMAIL": "lander@example.com",
}


class _FakeLander:
    """Host lander stand-in: answers <slug>.request.json per the landing contract using real git."""

    def __init__(self, queue_dir: Path, repo: Path, tmp_root: Path, delay: float = 0.0) -> None:
        self.queue_dir = queue_dir
        self.repo = repo
        self.tmp_root = tmp_root
        self.delay = delay  # seconds to "work" on each request before answering
        self.seen: list[dict] = []
        self.modes: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "_FakeLander":
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def _loop(self) -> None:
        while not self._stop.is_set():
            for req_path in sorted(self.queue_dir.glob("*.request.json")) if self.queue_dir.is_dir() else []:
                req = landing.read_json(req_path)
                if req is None:
                    continue
                self.seen.append(req)
                self.modes.append(stat.S_IMODE(req_path.stat().st_mode))
                if self.delay:
                    time.sleep(self.delay)
                result = self._process(req)
                landing.write_json_atomic(self.queue_dir / f"{req['session']}.result.json", result)
                current = landing.read_json(req_path)
                if current is not None and current.get("head_sha") == req.get("head_sha"):
                    req_path.unlink()
            time.sleep(0.05)

    def _push_branch(self, req: dict) -> str:
        ref = f"refs/heads/hermes/{req['session']}"
        _g(self.repo, "push", "--force", "origin", f"{req['head_sha']}:{ref}")
        return ref

    def _process(self, req: dict) -> dict:
        out = {
            "version": 1,
            "session": req["session"],
            "head_sha": req["head_sha"],
            "status": "error",
            "landed_sha": "",
            "pushed_ref": "",
            "message": "",
            "finished": landing.iso_utc_now(),
        }
        base = req["base"]
        if req["mode"] != "auto" or req["verdict"] != "PASS":
            out.update(status="branch_pushed", pushed_ref=self._push_branch(req), message="branch only")
            return out
        _g(self.repo, "fetch", "origin", base)
        base_sha = _g(self.repo, "rev-parse", f"refs/remotes/origin/{base}").stdout.strip()
        # A 'conflict' answer says why and what it compared (the lander contract): the squash of
        # fork..head onto base_sha, with the shared repo refreshed.
        why = {"base_sha": base_sha, "from_sha": req["fork_sha"], "refreshed": True}
        tmp = self.tmp_root / f"{req['session']}-{os.urandom(3).hex()}"
        _g(self.repo, "worktree", "add", "--detach", str(tmp), base_sha)
        try:
            diff = _g(self.repo, "diff", "--binary", req["fork_sha"], req["head_sha"]).stdout
            applied = _g(tmp, "apply", "--3way", "--index", "--whitespace=nowarn", input_text=diff)
            if applied.returncode != 0:
                out.update(status="conflict", reason="merge", pushed_ref=self._push_branch(req), message=applied.stderr.strip(), **why)
                return out
            msg = _g(self.repo, "log", "-1", "--format=%B", req["head_sha"]).stdout
            _g(tmp, "commit", "--quiet", "--file=-", input_text=msg, env=_LANDER_ID)
            pushed = _g(tmp, "push", "origin", f"HEAD:refs/heads/{base}")
            if pushed.returncode != 0:
                out.update(status="conflict", reason="push", pushed_ref=self._push_branch(req), message=pushed.stderr.strip(), **why)
                return out
            landed = _g(tmp, "rev-parse", "HEAD").stdout.strip()
            if not _g(self.repo, "status", "--porcelain").stdout.strip():
                _g(self.repo, "merge", "--ff-only", "--quiet", f"origin/{base}")
            out.update(status="landed", landed_sha=landed, pushed_ref=f"refs/heads/{base}", message="ok")
            return out
        finally:
            _g(self.repo, "worktree", "remove", "--force", str(tmp))


def _iso_turn(orch: HarnessOrchestrator, model: str, session: str, text: str) -> tuple[str, str, list[str]]:
    reasoning: list[str] = []
    content: list[str] = []
    errors: list[str] = []
    for delta in orch.run_stream(model, [{"role": "user", "content": text}], session_id=session):
        if delta.reasoning:
            reasoning.append(delta.reasoning)
        if delta.content:
            content.append(delta.content)
        if delta.is_error:
            errors.append(delta.error_text)
    return "".join(reasoning), "".join(content), errors


# 7a. Pure helpers: verdict parsing, chat slugs, reviewer prompt rule
check(
    "parse_review_verdict: PASS only on a clean final marker; FAIL reason kept; missing/ambiguous = FAIL",
    landing.parse_review_verdict("done\nHARNESS_REVIEW: PASS") == ("PASS", "HARNESS_REVIEW: PASS")
    and landing.parse_review_verdict("**HARNESS_REVIEW: PASS**\n") == ("PASS", "HARNESS_REVIEW: PASS")
    and landing.parse_review_verdict("HARNESS_REVIEW: FAIL — tests red") == ("FAIL", "HARNESS_REVIEW: FAIL — tests red")
    and landing.parse_review_verdict("HARNESS_REVIEW: PASS\nHARNESS_REVIEW: FAIL — late fail")[0] == "FAIL"
    and landing.parse_review_verdict("HARNESS_REVIEW: FAIL — x\n`HARNESS_REVIEW: PASS`")[0] == "PASS"
    and landing.parse_review_verdict("All good, ship it.")[0] == "FAIL"
    and landing.parse_review_verdict("HARNESS_REVIEW: PASS but 2 tests skipped")[0] == "FAIL",
    str(landing.parse_review_verdict("All good, ship it.")),
)

long_a = "20261215_101010_" + "a" * 60 + "_one"
long_b = "20261215_101010_" + "a" * 60 + "_two"
check(
    "_chat_slug keeps short ids, caps long/odd ids at 48 chars with a collision-proof hash",
    _chat_slug("20261215_101010_abc123") == "20261215_101010_abc123"
    and len(_chat_slug(long_a)) <= 48
    and _chat_slug(long_a) != _chat_slug(long_b)
    and _chat_slug("a b") != _chat_slug("a_b")
    and ".." not in _chat_slug("x..y")
    and not _chat_slug("w.lock").endswith(".lock"),
    f"{_chat_slug(long_a)} {_chat_slug(long_b)} {_chat_slug('x..y')}",
)

rev_prompt = _build_reviewer_prompt("Add X", None, "", "", "(none)", [], [], [], harness_commits=True)
check(
    "Reviewer prompt requires the final HARNESS_REVIEW verdict line and forbids agent git commits",
    "`HARNESS_REVIEW: PASS`" in rev_prompt
    and "`HARNESS_REVIEW: FAIL — <short reason>`" in rev_prompt
    and "Do NOT run git commit" in rev_prompt
    and rev_prompt.rstrip().endswith("a missing verdict line counts as FAIL."),
    rev_prompt[-400:],
)

# 7b. Config keys: parsing, env override, defaults for old configs
with tempfile.TemporaryDirectory(prefix="htree_cfg_") as td:
    td_p = Path(td)
    cfg_json = td_p / "cfg.json"
    cfg_json.write_text(json.dumps({
        "workspace_dir": "/workspace/v3",
        "worktree_isolation": True,
        "worktree_root": "/workspace/.hermes-worktrees",
        "base_branch": "v3.3",
        "land_mode": "auto",
        "land_wait_s": 90,
        "git_author_name": "Bot",
        "git_author_email": "bot@example.com",
    }), encoding="utf-8")
    new_cfg = load_config(cfg_json)
    public = new_cfg.to_public_dict()
    check(
        "new landing config keys parse from file and appear in to_public_dict",
        new_cfg.worktree_isolation is True
        and new_cfg.worktree_root == Path("/workspace/.hermes-worktrees")
        and new_cfg.base_branch == "v3.3"
        and new_cfg.land_mode == "auto"
        and new_cfg.land_wait_s == 90.0
        and new_cfg.git_author_name == "Bot"
        and new_cfg.git_author_email == "bot@example.com"
        and public["land_mode"] == "auto"
        and public["worktree_root"] == "/workspace/.hermes-worktrees"
        and public["base_branch"] == "v3.3",
        str(public)[:300],
    )

    derived_cfg = HarnessConfig(workspace_dir=Path("/workspace/v3"))
    old_json = td_p / "old.json"
    old_json.write_text(json.dumps({
        "host": "127.0.0.1",
        "port": 8320,
        "workspace_dir": "/workspace/v3",
        "state_dir": "/srv/harness-auth",
        "worktree_isolation": False,
        "test_commands": ["pytest -q"],
    }), encoding="utf-8")
    old_cfg = load_config(old_json)
    example_cfg = load_config(ROOT / "config.example.yaml")
    check(
        "old configs load with backward-compatible landing defaults (off, 240 s, derived /workspace/.hermes-worktrees)",
        example_cfg.land_mode == "off"
        and example_cfg.worktree_isolation is False
        and old_cfg.worktree_isolation is False
        and old_cfg.land_mode == "off"
        and old_cfg.worktree_root is None
        and old_cfg.base_branch == ""
        and old_cfg.land_wait_s == 240.0
        and old_cfg.git_author_name == "Hermes Javy Dev"
        and old_cfg.git_author_email == "hermes-javy-dev@users.noreply.github.com"
        and derived_cfg.resolved_worktree_root == Path("/workspace/.hermes-worktrees")
        and derived_cfg.land_queue_dir == Path("/srv/harness-auth/land-queue"),
        f"{old_cfg.land_mode} {old_cfg.worktree_root} {derived_cfg.resolved_worktree_root}",
    )

    bad_json = td_p / "bad.json"
    bad_json.write_text(json.dumps({"land_mode": "yolo"}), encoding="utf-8")
    try:
        load_config(bad_json)
        bad_raised = False
    except ValueError:
        bad_raised = True
    yaml_cfg_path = td_p / "cfg.yaml"
    yaml_cfg_path.write_text("land_mode: off\nworktree_root:\nland_wait_s: 15\n", encoding="utf-8")
    try:
        yaml_cfg = load_config(yaml_cfg_path)
        yaml_ok = yaml_cfg.land_mode == "off" and yaml_cfg.worktree_root is None and yaml_cfg.land_wait_s == 15.0
    except RuntimeError:  # no YAML parser installed: nothing to check
        yaml_ok = True
    # PyYAML (YAML 1.1) loads unquoted `off` as False; ruamel (YAML 1.2) as "off".
    yaml_ok = yaml_ok and _parse_land_mode(False) == "off" and _parse_land_mode(" Branch ") == "branch"
    os.environ["HARNESS_TREE_LAND_MODE"] = "branch"
    try:
        env_mode = load_config(cfg_json).land_mode
    finally:
        os.environ.pop("HARNESS_TREE_LAND_MODE", None)
    check(
        "land_mode validates values, accepts unquoted YAML off, and HARNESS_TREE_LAND_MODE overrides the file",
        bad_raised and yaml_ok and env_mode == "branch",
        f"bad_raised={bad_raised} yaml_ok={yaml_ok} env_mode={env_mode}",
    )

# 7c. End-to-end isolation with a real bare origin, clone, fake CLIs and a fake host lander
with tempfile.TemporaryDirectory(prefix="htree_iso_") as td:
    td_p = Path(td)
    origin = td_p / "origin.git"
    _g(td_p, "init", "--quiet", "--bare", "-b", "v3.3", str(origin))
    seed = td_p / "seed"
    _g(td_p, "clone", "--quiet", str(origin), str(seed))
    (seed / "app.py").write_text("print('v1')\n", encoding="utf-8")
    _g(seed, "add", "-A")
    _g(seed, "commit", "--quiet", "-m", "init", env=_LANDER_ID)
    _g(seed, "push", "--quiet", "origin", "HEAD:refs/heads/v3.3")
    dev = td_p / "dev"
    dev.mkdir()
    main_repo = dev / "v3"
    _g(td_p, "clone", "--quiet", "-b", "v3.3", str(origin), str(main_repo))
    main_head_before = _g(main_repo, "rev-parse", "HEAD").stdout.strip()

    iso_bins = td_p / "bin"
    iso_bins.mkdir()
    exec_log = td_p / "exec_log.jsonl"
    (iso_bins / "codex").write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'iso-plan'}), flush=True)\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': 'Plan: implement it.'}}), flush=True)\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 5, 'output_tokens': 5}}), flush=True)\n",
        encoding="utf-8",
    )
    (iso_bins / "agy").write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, re, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "def emit(text, cid):\n"
        "    print(json.dumps({'event': 'init', 'init': {'conversation_id': cid}}), flush=True)\n"
        "    print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'text_delta': text}}), flush=True)\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'conversation_id': cid}}), flush=True)\n"
        "if '--mode' in sys.argv:\n"
        "    emit('Gate answer: app.py prints v1.' if 'Q_ONLY' in prompt else '[FORWARD_TO_TREE]', 'iso-gate')\n"
        "    sys.exit(0)\n"
        "start = time.time()\n"
        "m = re.search(r'FEATURE=(\\w+)', prompt)\n"
        "bm = re.search(r\"parallel branch '([^']+)'\", prompt)\n"
        "if m and bm:\n"
        "    m = re.search(r'(.+)', m.group(1) + '_' + bm.group(1).replace(' ', '_').lower())\n"
        "if 'SLOW' in prompt:\n"
        "    time.sleep(1.0)\n"
        "if m and 'NOCHANGE' not in prompt:\n"
        "    Path(m.group(1) + '.txt').write_text(m.group(1) + '\\n', encoding='utf-8')\n"
        "    if 'AGENT_COMMIT' in prompt:\n"
        "        ident = ['-c', 'user.name=Agent', '-c', 'user.email=agent@example.com', '-c', 'commit.gpgsign=false']\n"
        "        subprocess.run(['git', 'add', '-A'], check=True)\n"
        "        subprocess.run(['git', *ident, 'commit', '-q', '-m', 'agent wip'], check=True)\n"
        f"with open({str(exec_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'cwd': os.getcwd(), 'feature': m.group(1) if m else '', 'start': start, 'end': time.time()}) + '\\n')\n"
        "emit('Executed.', 'iso-exec')\n",
        encoding="utf-8",
    )
    (iso_bins / "claude").write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "rule = 'RULE_OK' if '`HARNESS_REVIEW: PASS`' in prompt else 'RULE_MISSING'\n"
        "out = f'Reviewed in {os.getcwd()} {rule}.'\n"
        "if 'NO_MARKER' not in prompt:\n"
        "    out += '\\nHARNESS_REVIEW: FAIL — tests red' if 'REVIEW_FAIL' in prompt else '\\nHARNESS_REVIEW: PASS'\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 'iso-rev'}), flush=True)\n"
        "print(json.dumps({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': out}}}), flush=True)\n"
        "print(json.dumps({'type': 'result', 'session_id': 'iso-rev', 'is_error': False, 'result': out}), flush=True)\n",
        encoding="utf-8",
    )
    for fake in iso_bins.iterdir():
        fake.chmod(0o755)

    iso_planner = StageConfig(name="Planner", provider="codex", model="gpt-6.3-astra", effort="xhigh", mode="plan", sandbox="read-only")
    iso_exec = StageConfig(name="Executor", provider="agy", model="gemini-4-neon-xhigh", effort="xhigh", mode="exec", sandbox="workspace-write")
    iso_review = StageConfig(name="Reviewer", provider="claude", model="opus", effort="max", mode="review", sandbox="workspace-write")
    iso_gate = StageConfig(name="Gate", provider="agy", model="gemini-4-carbon-medium", effort="medium", mode="gate", sandbox="read-only")
    iso_cfg = HarnessConfig(
        readonly_sandbox="off",  # fake CLIs log into the test dir; sandbox tested in test_fix_findings
        workspace_dir=main_repo,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="branch",
        land_wait_s=30.0,
        cli_commands={"codex": str(iso_bins / "codex"), "agy": str(iso_bins / "agy"), "claude": str(iso_bins / "claude")},
        pipelines={
            "iso-tree": [iso_planner, iso_exec, iso_review],
            "iso-gated": [iso_gate, iso_planner, iso_exec, iso_review],
            "iso-parallel": [
                iso_planner,
                StageConfig(
                    name="Parallel Executors",
                    provider="agy",
                    model="gemini-4-neon-xhigh",
                    mode="exec",
                    branches=[
                        StageConfig(name="UI", provider="agy", model="gemini-4-neon-xhigh", mode="exec", sandbox="workspace-write"),
                        StageConfig(name="Feature", provider="agy", model="gemini-4-neon-xhigh", mode="exec", sandbox="workspace-write"),
                    ],
                ),
                iso_review,
            ],
        },
        single_models={"iso-solo": iso_exec},
    )
    iso_pool = AccountPool(iso_cfg.state_dir / "accounts.json", auth_root=iso_cfg.state_dir / "auth")
    orch = HarnessOrchestrator(iso_cfg, iso_pool, SessionStore(iso_cfg.sessions_state_path))
    wt_root = dev / ".hermes-worktrees"
    queue_dir = iso_cfg.state_dir / "land-queue"
    lander = _FakeLander(queue_dir, main_repo, td_p / "land-tmp").start()

    def _origin_sha(ref: str) -> str:
        return _g(origin, "rev-parse", "--verify", "--quiet", ref).stdout.strip()

    def _req_for(slug: str) -> dict:
        for req in reversed(lander.seen):
            if req.get("session") == slug:
                return req
        return {}

    try:
        # Two chats at once (land_mode=branch): separate worktrees/branches, main checkout untouched.
        fork0 = _g(main_repo, "rev-parse", "origin/v3.3").stdout.strip()
        par_out: dict[str, tuple[str, str, list[str]]] = {}

        def _par(session: str, feature: str) -> None:
            par_out[session] = _iso_turn(orch, "iso-tree", session, f"FEATURE={feature} SLOW")

        par_threads = [
            threading.Thread(target=_par, args=("chat-alpha", "alpha")),
            threading.Thread(target=_par, args=("chat-beta", "beta")),
        ]
        for t in par_threads:
            t.start()
        for t in par_threads:
            t.join(timeout=60)

        log_rows = [json.loads(line) for line in exec_log.read_text(encoding="utf-8").splitlines()]
        cwd_by_feature = {row["feature"]: row["cwd"] for row in log_rows}
        overlap = max(r["start"] for r in log_rows) < min(r["end"] for r in log_rows)
        alpha_wt, beta_wt = wt_root / "chat-alpha", wt_root / "chat-beta"
        check(
            "two chats run their Executors in parallel, each in its own worktree on hermes/<slug>",
            len(log_rows) == 2
            and overlap
            and Path(cwd_by_feature.get("alpha", "")).resolve() == alpha_wt.resolve()
            and Path(cwd_by_feature.get("beta", "")).resolve() == beta_wt.resolve()
            and _g(alpha_wt, "symbolic-ref", "--short", "HEAD").stdout.strip() == "hermes/chat-alpha"
            and _g(beta_wt, "symbolic-ref", "--short", "HEAD").stdout.strip() == "hermes/chat-beta"
            and (alpha_wt / "alpha.txt").is_file()
            and not (alpha_wt / "beta.txt").exists()
            and (beta_wt / "beta.txt").is_file()
            and not (beta_wt / "alpha.txt").exists(),
            f"rows={log_rows} out={ {k: v[2] for k, v in par_out.items()} }",
        )
        check(
            "isolated chats never touch the main checkout (HEAD unchanged, clean, no feature files)",
            _g(main_repo, "rev-parse", "HEAD").stdout.strip() == main_head_before
            and _g(main_repo, "status", "--porcelain").stdout.strip() == ""
            and not (main_repo / "alpha.txt").exists()
            and not (main_repo / "beta.txt").exists()
            and not (main_repo / ".harness_tree").exists(),
            _g(main_repo, "status", "--porcelain").stdout,
        )

        alpha_req = _req_for("chat-alpha")
        alpha_head = _g(alpha_wt, "rev-parse", "HEAD").stdout.strip()
        created_ok = bool(alpha_req) and len(alpha_req.get("created", "")) == 20 and alpha_req["created"].endswith("Z")
        check(
            "land request matches the contract (fields, fork/head SHAs, PASS verdict, mode, title, 0644)",
            bool(alpha_req)
            and set(alpha_req) == {"version", "session", "worktree", "branch", "base", "fork_sha", "head_sha", "verdict", "mode", "title", "created"}
            and alpha_req["version"] == 1
            and alpha_req["session"] == "chat-alpha"
            and Path(alpha_req["worktree"]).resolve() == alpha_wt.resolve()
            and alpha_req["branch"] == "hermes/chat-alpha"
            and alpha_req["base"] == "v3.3"
            and alpha_req["fork_sha"] == fork0
            and alpha_req["head_sha"] == alpha_head
            and alpha_req["verdict"] == "PASS"
            and alpha_req["mode"] == "branch"
            and alpha_req["title"] == "hermes: FEATURE=alpha SLOW"
            and created_ok
            and all(mode == 0o644 for mode in lander.modes),
            f"req={alpha_req} modes={[oct(m) for m in lander.modes]}",
        )

        alpha_log = _g(alpha_wt, "log", "-1", "--format=%an <%ae>%n%cn <%ce>%n%s%n%b").stdout
        alpha_files = _g(alpha_wt, "show", "--name-only", "--format=", "HEAD").stdout.split()
        check(
            "turn commit uses the configured author/committer, subject and body, and never includes .harness_tree/",
            "Hermes Javy Dev <hermes-javy-dev@users.noreply.github.com>\nHermes Javy Dev <hermes-javy-dev@users.noreply.github.com>\nhermes: FEATURE=alpha SLOW" in alpha_log
            and "Chat: chat-alpha" in alpha_log
            and "Pipeline: iso-tree" in alpha_log
            and "Review: HARNESS_REVIEW: PASS" in alpha_log
            and alpha_files == ["alpha.txt"]
            and (alpha_wt / ".harness_tree" / "plans").is_dir()
            and _g(alpha_wt, "status", "--porcelain").stdout.strip() == "",
            f"log={alpha_log!r} files={alpha_files}",
        )
        alpha_content = par_out.get("chat-alpha", ("", "", []))[1]
        check(
            "land_mode=branch streams the branch outcome; origin gets hermes/<slug>, base untouched; queue cleaned",
            "↳ Pushed branch hermes/chat-alpha (land_mode=branch, not landed)" in alpha_content
            and "↳ Pushed branch hermes/chat-beta (land_mode=branch, not landed)" in par_out.get("chat-beta", ("", "", []))[1]
            and "RULE_OK" in alpha_content
            and _origin_sha("refs/heads/hermes/chat-alpha") == alpha_head
            and _origin_sha("refs/heads/v3.3") == fork0
            and not list(queue_dir.glob("chat-alpha.*"))
            and orch.sessions.get("chat-alpha").get("last_land_status") == "branch_pushed",
            f"content={alpha_content[-300:]!r}",
        )

        # PASS + auto: commit -> request -> lander squashes onto v3.3 -> "✓ Landed".
        iso_cfg.land_mode = "auto"
        g_reason, g_content, g_err = _iso_turn(orch, "iso-tree", "chat-gamma", "FEATURE=gamma\nmore detail on a second line")
        gamma_wt = wt_root / "chat-gamma"
        landed_sha = _origin_sha("refs/heads/v3.3")
        gamma_rec = orch.sessions.get("chat-gamma")
        check(
            "PASS + land_mode=auto commits, queues the request, and streams '✓ Landed on v3.3 as <sha>'",
            not g_err
            and f"✓ Landed on v3.3 as {landed_sha[:7]}" in g_content
            and _g(origin, "show", "v3.3:gamma.txt").stdout == "gamma\n"
            and _g(origin, "log", "-1", "--format=%s", "v3.3").stdout.strip() == "hermes: FEATURE=gamma"
            and gamma_rec.get("last_land_status") == "landed"
            and gamma_rec.get("landed_sha") == landed_sha
            and _req_for("chat-gamma").get("verdict") == "PASS"
            and _req_for("chat-gamma").get("mode") == "auto",
            f"content={g_content[-200:]!r} err={g_err} rec={gamma_rec}",
        )
        check(
            "after landing, the lander fast-forwards the clean main checkout (2-min sync stays unblocked)",
            _g(main_repo, "rev-parse", "HEAD").stdout.strip() == landed_sha
            and (main_repo / "gamma.txt").is_file()
            and _g(main_repo, "status", "--porcelain").stdout.strip() == "",
            _g(main_repo, "status", "--porcelain").stdout,
        )

        # Next turn in the same chat: clean + landed -> reset to newest origin/v3.3, fork_sha recorded.
        d_reason, d_content, d_err = _iso_turn(orch, "iso-tree", "chat-gamma", "FEATURE=delta")
        delta_req = _req_for("chat-gamma")
        delta_diff = _g(main_repo, "diff", "--name-only", delta_req.get("fork_sha", ""), delta_req.get("head_sha", "")).stdout.split()
        check(
            "next turn after a landing resets the chat worktree to origin/v3.3 and forks the new diff from it",
            not d_err
            and "refreshed to origin/v3.3" in d_reason
            and delta_req.get("fork_sha") == landed_sha
            and delta_diff == ["delta.txt"]
            and "✓ Landed on v3.3" in d_content
            and _g(origin, "show", "v3.3:delta.txt").stdout == "delta\n"
            and _g(origin, "show", "v3.3:gamma.txt").stdout == "gamma\n"
            and _g(origin, "rev-list", "--count", f"{landed_sha}..v3.3").stdout.strip() == "1",
            f"reason={d_reason[-300:]!r} req={delta_req} diff={delta_diff}",
        )

        # Missing reviewer marker -> FAIL -> branch push only.
        base_before_eps = _origin_sha("refs/heads/v3.3")
        e_reason, e_content, e_err = _iso_turn(orch, "iso-tree", "chat-eps", "FEATURE=eps NO_MARKER")
        eps_body = _g(wt_root / "chat-eps", "log", "-1", "--format=%b").stdout
        check(
            "missing HARNESS_REVIEW marker counts as FAIL: request verdict FAIL, branch pushed, base untouched",
            _req_for("chat-eps").get("verdict") == "FAIL"
            and "↳ Pushed branch hermes/chat-eps (review FAIL, not landed)" in e_content
            and "HARNESS_REVIEW: FAIL — reviewer printed no HARNESS_REVIEW: verdict line" in eps_body
            and _origin_sha("refs/heads/v3.3") == base_before_eps
            and bool(_origin_sha("refs/heads/hermes/chat-eps"))
            and orch.sessions.get("chat-eps").get("last_land_status") == "branch_pushed",
            f"content={e_content[-200:]!r} body={eps_body!r}",
        )

        # Explicit FAIL keeps the reviewer's reason in the commit body.
        _iso_turn(orch, "iso-tree", "chat-fail", "FEATURE=phi REVIEW_FAIL")
        fail_body = _g(wt_root / "chat-fail", "log", "-1", "--format=%b").stdout
        check(
            "explicit 'HARNESS_REVIEW: FAIL — reason' is recorded in the commit body and not landed",
            "Review: HARNESS_REVIEW: FAIL — tests red" in fail_body
            and _req_for("chat-fail").get("verdict") == "FAIL"
            and not _g(origin, "show", "v3.3:phi.txt").stdout,
            fail_body,
        )

        # No changes -> no commit, no request.
        seen_before = len(lander.seen)
        n_reason, n_content, n_err = _iso_turn(orch, "iso-tree", "chat-noop", "FEATURE=noop NOCHANGE")
        noop_wt = wt_root / "chat-noop"
        noop_rec = orch.sessions.get("chat-noop")
        check(
            "turn without file changes creates no commit and no land request (silent)",
            not n_err
            and len(lander.seen) == seen_before
            and _g(noop_wt, "rev-parse", "HEAD").stdout.strip() == noop_rec.get("fork_sha")
            and noop_rec.get("head_sha", "") == ""
            and "Landed" not in n_content
            and "Pushed" not in n_content
            and "Committed" not in n_content,
            f"content={n_content!r} rec={noop_rec}",
        )

        # Read-only gate answer -> no worktree, no commit, main untouched.
        main_head_qa = _g(main_repo, "rev-parse", "HEAD").stdout.strip()
        q_reason, q_content, q_err = _iso_turn(orch, "iso-gated", "chat-qa", "Q_ONLY what does app.py print?")
        check(
            "read-only gate Q&A turn creates no worktree, branch, commit or land request",
            "Gate answer" in q_content
            and not (wt_root / "chat-qa").exists()
            and not _g(main_repo, "rev-parse", "--verify", "--quiet", "refs/heads/hermes/chat-qa").stdout.strip()
            and not _req_for("chat-qa")
            and _g(main_repo, "rev-parse", "HEAD").stdout.strip() == main_head_qa
            and _g(main_repo, "status", "--porcelain").stdout.strip() == "",
            f"content={q_content!r} err={q_err}",
        )

        # Single-model writer turn: committed but never auto-landed (no reviewer).
        s_reason, s_content, s_err = _iso_turn(orch, "iso-solo", "chat-solo", "FEATURE=solo")
        check(
            "single-model writing turn commits in its worktree and only pushes a branch (no Reviewer = FAIL)",
            _req_for("chat-solo").get("verdict") == "FAIL"
            and "↳ Pushed branch hermes/chat-solo (review FAIL, not landed)" in s_content
            and "no Reviewer stage ran this turn" in _g(wt_root / "chat-solo", "log", "-1", "--format=%b").stdout
            and not (main_repo / "solo.txt").exists(),
            f"content={s_content!r} err={s_err}",
        )

        # Agent made its own commit mid-turn -> folded into one harness commit and landed.
        z_reason, z_content, z_err = _iso_turn(orch, "iso-tree", "chat-zeta", "FEATURE=zeta AGENT_COMMIT")
        zeta_req = _req_for("chat-zeta")
        check(
            "commits an agent made itself are folded into the single harness commit before landing",
            _g(main_repo, "rev-list", "--count", f"{zeta_req.get('fork_sha')}..{zeta_req.get('head_sha')}").stdout.strip() == "1"
            and _g(main_repo, "log", "-1", "--format=%an|%s", zeta_req.get("head_sha", "")).stdout.strip() == "Hermes Javy Dev|hermes: FEATURE=zeta AGENT_COMMIT"
            and "✓ Landed on v3.3" in z_content
            and _g(origin, "show", "v3.3:zeta.txt").stdout == "zeta\n",
            f"req={zeta_req} content={z_content[-200:]!r}",
        )

        # One task fanned out to two parallel Executor branches inside the chat's worktree.
        exec_log.write_text("", encoding="utf-8")
        p_reason, p_content, p_err = _iso_turn(orch, "iso-parallel", "chat-par", "FEATURE=par SLOW")
        par_rows = [json.loads(line) for line in exec_log.read_text(encoding="utf-8").splitlines()]
        par_req = _req_for("chat-par")
        par_files = sorted(_g(main_repo, "diff", "--name-only", par_req.get("fork_sha", ""), par_req.get("head_sha", "")).stdout.split())
        check(
            "parallel Executor branches inside one chat run concurrently and land as one squashed commit",
            not p_err
            and len(par_rows) == 2
            and max(r["start"] for r in par_rows) < min(r["end"] for r in par_rows)
            and all(Path(r["cwd"]).resolve() != (wt_root / "chat-par").resolve() for r in par_rows)
            and par_files == ["par_feature.txt", "par_ui.txt"]
            and "✓ Landed on v3.3" in p_content
            and _g(origin, "show", "v3.3:par_ui.txt").stdout == "par_ui\n"
            and not (main_repo / ".harness_tree").exists(),
            f"rows={par_rows} files={par_files} err={p_err} content={p_content[-200:]!r}",
        )

        # Lander down -> timeout message; answer picked up at the next turn.
        lander.close()
        iso_cfg.land_wait_s = 1.0
        l_reason, l_content, l_err = _iso_turn(orch, "iso-tree", "chat-late", "FEATURE=late")
        late_req_file = queue_dir / "chat-late.request.json"
        check(
            "lander silence streams '… Landing queued (lander did not answer in N s)' and keeps the request",
            "… Landing queued (lander did not answer in 1 s)" in l_content
            and late_req_file.is_file()
            and orch.sessions.get("chat-late").get("last_land_status") == "queued",
            f"content={l_content!r}",
        )
        lander = _FakeLander(queue_dir, main_repo, td_p / "land-tmp").start()
        late_res_file = queue_dir / "chat-late.result.json"
        for _ in range(200):
            if late_res_file.is_file():
                break
            time.sleep(0.05)
        r_reason, r_content, r_err = _iso_turn(orch, "iso-gated", "chat-late", "Q_ONLY did it land?")
        late_wt = wt_root / "chat-late"
        check(
            "a late lander answer is reconciled on the next turn (landed -> worktree refreshed to origin/v3.3)",
            "Previous turn: ✓ Landed on v3.3" in r_reason
            and orch.sessions.get("chat-late").get("last_land_status") == "landed"
            and not late_res_file.exists()
            and _g(late_wt, "rev-parse", "HEAD").stdout.strip() == _g(main_repo, "rev-parse", "origin/v3.3").stdout.strip()
            and (late_wt / "late.txt").is_file(),
            f"reason={r_reason[-300:]!r}",
        )
        iso_cfg.land_wait_s = 30.0

        # Cleanup: landed + clean + >14 days idle is removed; dirty or unlanded work is never deleted.
        old_ts = str(int(time.time()) - 15 * 24 * 3600)
        if late_wt.is_dir():
            (late_wt / "scratch_notes.txt").write_text("unsaved work\n", encoding="utf-8")
        for sid in ("chat-gamma", "chat-eps", "chat-late"):
            orch.sessions.update(sid, updated_at=old_ts)
        c_reason, c_content, c_err = _iso_turn(orch, "iso-tree", "chat-new", "FEATURE=fresh")
        check(
            "new chat worktree triggers cleanup of landed+clean worktrees idle >14 days only",
            "Removed landed chat worktrees idle >14 days: chat-gamma" in c_reason
            and not gamma_wt.exists()
            and not _g(main_repo, "rev-parse", "--verify", "--quiet", "refs/heads/hermes/chat-gamma").stdout.strip()
            and orch.sessions.get("chat-gamma").get("worktree") == ""
            and (wt_root / "chat-eps").is_dir()
            and (late_wt / "scratch_notes.txt").is_file()
            and (wt_root / "chat-new").is_dir()
            and "✓ Landed on v3.3" in c_content,
            f"reason={c_reason[-400:]!r}",
        )

        # Through the real HTTP server: concurrent chats, explicit worktree_root, land_mode=off.
        http_cfg = HarnessConfig(
            readonly_sandbox="off",  # fake CLIs log into the test dir; sandbox tested in test_fix_findings
            host="127.0.0.1",
            port=0,
            workspace_dir=main_repo,
            state_dir=td_p / "state-http",
            worktree_isolation=True,
            worktree_root=td_p / "wt-http",
            land_mode="off",
            cli_commands=dict(iso_cfg.cli_commands),
            pipelines={"iso-tree": [iso_planner, iso_exec, iso_review]},
        )
        http_srv = create_server(http_cfg, pool=AccountPool(http_cfg.state_dir / "accounts.json", auth_root=http_cfg.state_dir / "auth"))
        http_th = threading.Thread(target=http_srv.serve_forever, daemon=True)
        http_th.start()
        http_out: dict[str, str] = {}

        def _http_chat(session: str, feature: str) -> None:
            req = urllib.request.Request(
                f"http://127.0.0.1:{http_srv.server_address[1]}/v1/chat/completions",
                data=json.dumps({
                    "model": "iso-tree",
                    "stream": False,
                    "harness_session_id": session,
                    "messages": [{"role": "user", "content": f"FEATURE={feature} SLOW"}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = json.loads(urllib.request.urlopen(req, timeout=60).read())
            http_out[session] = resp["choices"][0]["message"]["content"]

        try:
            http_threads = [
                threading.Thread(target=_http_chat, args=("http-a", "httpa")),
                threading.Thread(target=_http_chat, args=("http-b", "httpb")),
            ]
            for t in http_threads:
                t.start()
            for t in http_threads:
                t.join(timeout=60)
        finally:
            http_srv.shutdown()
            http_srv.server_close()
        http_a_wt = td_p / "wt-http" / "http-a"
        check(
            "HTTP server runs two chats at once in worktrees under an explicit worktree_root; land_mode=off only commits",
            "⎇ Committed on hermes/http-a as " in http_out.get("http-a", "")
            and "(landing off)" in http_out.get("http-b", "")
            and (http_a_wt / "httpa.txt").is_file()
            and not (http_a_wt / "httpb.txt").exists()
            and (td_p / "wt-http" / "http-b" / "httpb.txt").is_file()
            and not (http_cfg.state_dir / "land-queue").exists()
            and SessionStore(http_cfg.sessions_state_path).get("http-a").get("last_land_status") == "committed"
            and _g(main_repo, "status", "--porcelain").stdout.strip() == "",
            f"out={http_out}",
        )
    finally:
        lander.close()


# ---------------------------------------------------------------- 8. Planner-driven Executor fan-out (parallel Executors inside one task)

from harness_tree import fanout  # noqa: E402
from harness_tree.config import _parse_exec_fanout  # noqa: E402
from harness_tree.pipeline import _build_planner_prompt  # noqa: E402


def _pkgs_json(*items: tuple[str, list[str]]) -> str:
    return json.dumps([{"name": name, "goal": f"Build {name}", "files": files} for name, files in items])


# 8a. Block extraction, package validation, overlap rules, prompt and config
check(
    "extract_block finds exactly one harness-packages block; none / two / unclosed are told apart",
    fanout.extract_block("Plan\n```harness-packages\n[1, 2]\n```\nDone") == ("[1, 2]\n", "")
    and fanout.extract_block("Plan\r\n~~~harness-packages\r\n[3]\r\n~~~\r\n") == ("[3]\n", "")
    and fanout.extract_block("A plan without any block.") == (None, "")
    and "expected one" in fanout.extract_block("```harness-packages\n[]\n```\n```harness-packages\n[]\n```")[1]
    and "not closed" in fanout.extract_block("```harness-packages\n[1]\n")[1],
    str(fanout.extract_block("```harness-packages\n[1]\n")),
)

ok_pkgs, ok_err = fanout.parse_packages(
    _pkgs_json(("ui", ["./ui/"]), ("api", ["api/*.py", "api/new_route.py"]), ("docs", ["docs"])), 4
)
check(
    "parse_packages accepts 2..max packages and normalizes repo-relative paths",
    not ok_err
    and [p.name for p in ok_pkgs] == ["ui", "api", "docs"]
    and ok_pkgs[0].files == ("ui",)
    and ok_pkgs[1].files == ("api/*.py", "api/new_route.py")
    and ok_pkgs[0].matches("ui/deep/x.ts")
    and ok_pkgs[1].matches("api/a.py")
    and not ok_pkgs[1].matches("api/sub/a.py"),
    f"{ok_pkgs} {ok_err}",
)

bad_bodies = {
    "not valid JSON": ('[{"name": "ui", "goal": "x", "files": ["ui/**"],}, {"name": "api"}]', 4),
    "fan-out needs 2-4": (_pkgs_json(("ui", ["ui/**"])), 4),
    "3 package(s) listed; fan-out needs 2-2": (_pkgs_json(("a", ["a"]), ("b", ["b"]), ("c", ["c"])), 2),
    "lists no files": (json.dumps([{"name": "ui", "goal": "x", "files": []}, {"name": "api", "goal": "y", "files": ["api"]}]), 4),
    "has no goal": (json.dumps([{"name": "ui", "files": ["ui"]}, {"name": "api", "goal": "y", "files": ["api"]}]), 4),
    "two packages are named": (_pkgs_json(("ui", ["a"]), ("UI", ["b"])), 4),
    "absolute path": (_pkgs_json(("ui", ["/etc/x"]), ("api", ["b"])), 4),
    "leaves the repository": (_pkgs_json(("ui", ["src/../../x"]), ("api", ["b"])), 4),
    "is reserved": (_pkgs_json(("ui", [".git/config"]), ("api", ["b"])), 4),
    "must be a JSON list": ('{"name": "ui"}', 4),
}
bad_seen = {key: fanout.parse_packages(body, mx)[1] for key, (body, mx) in bad_bodies.items()}
check(
    "parse_packages rejects bad JSON, wrong package counts, missing files/goals, duplicate names and unsafe paths",
    all(key in err for key, err in bad_seen.items()),
    str({k: v for k, v in bad_seen.items() if k not in v}),
)

repo_listing = ["src/api.py", "src/ui.py", "web/index.ts", "lib/util.py", "top.py", "styles/a.css"]
P = fanout.WorkPackage
overlap_cases = [
    (["src/**"], ["src/api.py"], "overlap on src/api.py"),  # glob vs tracked file
    (["web/**"], ["web/new_page.tsx"], "overlap on web/new_page.tsx"),  # glob vs literal new path
    (["gen/*.ts"], ["gen/**"], "overlap ("),  # two globs that match no file yet
    (["lib"], ["lib/new_helper.py"], "overlap on lib/new_helper.py"),  # directory owns its contents
    (["docs/a.md"], ["docs/a.md"], "overlap on docs/a.md"),  # same new file twice
]
overlap_seen = [fanout.find_overlap([P("a", "g", tuple(a)), P("b", "g", tuple(b))], repo_listing) for a, b, _ in overlap_cases]
disjoint_cases = [
    (["src/*.css"], ["src/*.ts"]),
    (["*.py"], ["src/api.py"]),  # `*` never crosses a directory
    (["src/ui.py", "web/**"], ["src/api.py", "lib/**", "docs/new.md"]),
    (["styles/**"], ["styles.json"]),
]
disjoint_seen = [fanout.find_overlap([P("a", "g", tuple(a)), P("b", "g", tuple(b))], repo_listing) for a, b in disjoint_cases]
check(
    "find_overlap catches shared tracked files, new paths under another glob, clashing globs and dirs; allows disjoint sets",
    all(want in got for (_, _, want), got in zip(overlap_cases, overlap_seen)) and disjoint_seen == ["", "", "", ""],
    f"overlap={overlap_seen} disjoint={disjoint_seen}",
)

fan_prompt = _build_planner_prompt("Add X", [".env"], fanout_max=3)
plain_prompt = _build_planner_prompt("Add X", [".env"])
check(
    "Planner hears about the harness-packages block only when fan-out is offered (with the max)",
    "```harness-packages" in fan_prompt
    and "2-3 independent parts" in fan_prompt
    and "DISJOINT files" in fan_prompt
    and "6. Parallel work packages" in fan_prompt
    and "harness-packages" not in plain_prompt,
    fan_prompt[-600:],
)

with tempfile.TemporaryDirectory(prefix="htree_fancfg_") as td:
    td_p = Path(td)
    fan_json = td_p / "fan.json"
    fan_json.write_text(json.dumps({"exec_fanout": "auto", "exec_fanout_max": "3"}), encoding="utf-8")
    fan_loaded = load_config(fan_json)
    bad_fan = []
    for payload in ({"exec_fanout": "maybe"}, {"exec_fanout_max": 1}, {"exec_fanout_max": 17}, {"exec_fanout_max": "x"}):
        bad_path = td_p / "bad_fan.json"
        bad_path.write_text(json.dumps(payload), encoding="utf-8")
        try:
            load_config(bad_path)
            bad_fan.append(False)
        except ValueError:
            bad_fan.append(True)
    os.environ["HARNESS_TREE_EXEC_FANOUT"] = "auto"
    os.environ["HARNESS_TREE_EXEC_FANOUT_MAX"] = "5"
    try:
        env_fan = load_config(td_p / "fan.json")
    finally:
        os.environ.pop("HARNESS_TREE_EXEC_FANOUT", None)
        os.environ.pop("HARNESS_TREE_EXEC_FANOUT_MAX", None)
    default_fan = HarnessConfig()
    example_fan = load_config(ROOT / "config.example.yaml")
    check(
        "exec_fanout / exec_fanout_max parse from file and env, validate, default to off/4 and show in to_public_dict",
        fan_loaded.exec_fanout == "auto"
        and fan_loaded.exec_fanout_max == 3
        and all(bad_fan)
        and env_fan.exec_fanout_max == 5
        and _parse_exec_fanout(False) == "off"
        and _parse_exec_fanout(" Auto ") == "auto"
        and default_fan.exec_fanout == "off"
        and default_fan.exec_fanout_max == 4
        and example_fan.exec_fanout == "off"
        and fan_loaded.to_public_dict()["exec_fanout"] == "auto"
        and fan_loaded.to_public_dict()["exec_fanout_max"] == 3,
        f"loaded={fan_loaded.exec_fanout}/{fan_loaded.exec_fanout_max} bad={bad_fan} env={env_fan.exec_fanout_max}",
    )

# Snapshot of uncommitted state (start point of temporary branch worktrees)
with tempfile.TemporaryDirectory(prefix="htree_snap_") as td:
    snap_repo = Path(td) / "repo"
    snap_repo.mkdir()
    _g(snap_repo, "init", "--quiet", "-b", "main")
    (snap_repo / "a.txt").write_text("a1\n", encoding="utf-8")
    (snap_repo / "gone.txt").write_text("bye\n", encoding="utf-8")
    _g(snap_repo, "add", "-A")
    _g(snap_repo, "commit", "--quiet", "-m", "init", env=_LANDER_ID)
    snap_head = _g(snap_repo, "rev-parse", "HEAD").stdout.strip()
    clean_sha, clean_err = landing.snapshot_worktree(snap_repo, author_name="Snap", author_email="snap@example.com")
    (snap_repo / "a.txt").write_text("a2\n", encoding="utf-8")
    (snap_repo / "staged.txt").write_text("s\n", encoding="utf-8")
    _g(snap_repo, "add", "staged.txt")
    (snap_repo / "untracked.txt").write_text("u\n", encoding="utf-8")
    (snap_repo / "gone.txt").unlink()
    (snap_repo / ".harness_tree" / "plans").mkdir(parents=True)
    (snap_repo / ".harness_tree" / "plans" / "p.md").write_text("plan\n", encoding="utf-8")
    _ensure_exclude = snap_repo / ".git" / "info" / "exclude"
    _ensure_exclude.write_text(".harness_tree/\n", encoding="utf-8")
    status_before = _g(snap_repo, "status", "--porcelain").stdout
    index_before = _g(snap_repo, "diff", "--cached", "--name-only").stdout
    snap_sha, snap_err = landing.snapshot_worktree(snap_repo, author_name="Snap", author_email="snap@example.com")
    snap_files = sorted(_g(snap_repo, "ls-tree", "-r", "--name-only", snap_sha).stdout.split())
    check(
        "snapshot_worktree captures uncommitted, staged, untracked and deleted files without touching HEAD, index or files",
        clean_sha == snap_head
        and not clean_err
        and not snap_err
        and snap_sha
        and snap_sha != snap_head
        and _g(snap_repo, "rev-parse", f"{snap_sha}^").stdout.strip() == snap_head
        and snap_files == ["a.txt", "staged.txt", "untracked.txt"]
        and _g(snap_repo, "show", f"{snap_sha}:a.txt").stdout == "a2\n"
        and _g(snap_repo, "rev-parse", "HEAD").stdout.strip() == snap_head
        and _g(snap_repo, "status", "--porcelain").stdout == status_before
        and _g(snap_repo, "diff", "--cached", "--name-only").stdout == index_before,
        f"files={snap_files} err={snap_err} status={status_before!r}",
    )

# 8b. End to end: real origin + clone, fake planner / executor / reviewer CLIs, fake host lander
with tempfile.TemporaryDirectory(prefix="htree_fan_") as td:
    td_p = Path(td)
    origin = td_p / "origin.git"
    _g(td_p, "init", "--quiet", "--bare", "-b", "v3.3", str(origin))
    seed = td_p / "seed"
    _g(td_p, "clone", "--quiet", str(origin), str(seed))
    for rel, text in {"app.py": "print('v1')\n", "ui/base.txt": "ui\n", "api/base.txt": "api\n"}.items():
        (seed / rel).parent.mkdir(parents=True, exist_ok=True)
        (seed / rel).write_text(text, encoding="utf-8")
    _g(seed, "add", "-A")
    _g(seed, "commit", "--quiet", "-m", "init", env=_LANDER_ID)
    _g(seed, "push", "--quiet", "origin", "HEAD:refs/heads/v3.3")
    dev = td_p / "dev"
    dev.mkdir()
    main_repo = dev / "v3"
    _g(td_p, "clone", "--quiet", "-b", "v3.3", str(origin), str(main_repo))

    fan_bins = td_p / "bin"
    fan_bins.mkdir()
    plan_log = td_p / "plan_log.jsonl"
    fan_log = td_p / "fan_exec_log.jsonl"
    pkg3 = _pkgs_json(("ui", ["ui/**"]), ("api", ["api/*.txt"]), ("docs", ["docs"]))
    pkg_overlap = _pkgs_json(("ui", ["ui/**", "api/base.txt"]), ("api", ["api/*.txt"]))
    pkg_bad = '[{"name": "ui", "goal": "x", "files": ["ui/**"],}, {"name": "api", "goal": "y", "files": ["api"]}]'
    (fan_bins / "codex").write_text(
        "#!/usr/bin/env python3\n"
        "import json, re, sys\n"
        "prompt = sys.argv[-1]\n"
        "m = re.search(r'into 2-(\\d+) independent parts', prompt)\n"
        f"with open({str(plan_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'offered': '```harness-packages' in prompt, 'max': int(m.group(1)) if m else 0}) + '\\n')\n"
        f"blocks = {{'PKG3': {pkg3!r}, 'PKG_OVERLAP': {pkg_overlap!r}, 'PKG_BADJSON': {pkg_bad!r}}}\n"
        "plan = 'PLAN_MARKER: implement it.'\n"
        "for key, body in blocks.items():\n"
        "    if re.search(key + r'\\b', prompt.split('User Request:')[-1]):\n"
        "        plan += '\\n\\n```harness-packages\\n' + body + '\\n```\\n'\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'fan-plan'}), flush=True)\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': plan}}), flush=True)\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 5, 'output_tokens': 5}}), flush=True)\n",
        encoding="utf-8",
    )
    (fan_bins / "agy").write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, re, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "def emit(text, cid):\n"
        "    print(json.dumps({'event': 'init', 'init': {'conversation_id': cid}}), flush=True)\n"
        "    print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'text_delta': text}}), flush=True)\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'conversation_id': cid}}), flush=True)\n"
        "if '--mode' in sys.argv:\n"
        "    emit('[FORWARD_TO_TREE]', 'fan-gate')\n"
        "    sys.exit(0)\n"
        "start = time.time()\n"
        "fm = re.search(r'FEATURE=(\\w+)', prompt)\n"
        "feature = fm.group(1) if fm else 'none'\n"
        "bm = re.search(r\"parallel branch '([^']+)'\", prompt)\n"
        "branch = bm.group(1) if bm else ''\n"
        "if 'SLOW' in prompt:\n"
        "    time.sleep(1.0)\n"
        "target = Path(branch.lower().replace(' ', '_')) / (feature + '.txt') if branch else Path('single_' + feature + '.txt')\n"
        "target.parent.mkdir(parents=True, exist_ok=True)\n"
        "target.write_text(feature + '\\n', encoding='utf-8')\n"
        "if 'STRAY' in prompt and branch == 'ui':\n"
        "    Path('stray_ui.txt').write_text('stray\\n', encoding='utf-8')\n"
        "if 'AGENT_COMMIT' in prompt:\n"
        "    ident = ['-c', 'user.name=Agent', '-c', 'user.email=agent@example.com', '-c', 'commit.gpgsign=false']\n"
        "    subprocess.run(['git', 'add', '-A'], check=True)\n"
        "    subprocess.run(['git', *ident, 'commit', '-q', '-m', 'agent wip'], check=True)\n"
        f"with open({str(fan_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({\n"
        "        'cwd': os.getcwd(), 'branch': branch, 'feature': feature, 'start': start, 'end': time.time(),\n"
        "        'scoped': 'Your files (create, edit or delete ONLY' in prompt,\n"
        "        'others': 'Owned by the other Executors' in prompt,\n"
        "        'plan': 'PLAN_MARKER' in prompt,\n"
        "        'carry': Path('carry.txt').is_file(),\n"
        "        'marker': Path('dirty_marker.txt').is_file(),\n"
        "    }) + '\\n')\n"
        "emit('Executed ' + (branch or 'single') + '.', 'fan-exec')\n",
        encoding="utf-8",
    )
    (fan_bins / "claude").write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "seen = 'FANOUT_SEEN' if 'parallel Executors, one per work package' in prompt else 'FANOUT_ABSENT'\n"
        "stray = ' STRAY_FLAGGED' if (\"Edits outside a package's own files\" in prompt and 'stray_ui.txt' in prompt) else ''\n"
        "out = f'Reviewed {seen}{stray}.\\nHARNESS_REVIEW: PASS'\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 'fan-rev'}), flush=True)\n"
        "print(json.dumps({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': out}}}), flush=True)\n"
        "print(json.dumps({'type': 'result', 'session_id': 'fan-rev', 'is_error': False, 'result': out}), flush=True)\n",
        encoding="utf-8",
    )
    for fake in fan_bins.iterdir():
        fake.chmod(0o755)

    fan_planner = StageConfig(name="Planner", provider="codex", model="gpt-6.3-astra", effort="xhigh", mode="plan", sandbox="read-only")
    fan_exec = StageConfig(name="Executor", provider="agy", model="gemini-4-neon-xhigh", effort="xhigh", mode="exec", sandbox="workspace-write")
    fan_review = StageConfig(name="Reviewer", provider="claude", model="opus", effort="max", mode="review", sandbox="workspace-write")
    fan_cfg = HarnessConfig(
        readonly_sandbox="off",  # fake CLIs log into the test dir; sandbox tested in test_fix_findings
        workspace_dir=main_repo,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="auto",
        land_wait_s=30.0,
        exec_fanout="auto",
        exec_fanout_max=4,
        cli_commands={name: str(fan_bins / name) for name in ("codex", "agy", "claude")},
        pipelines={
            "fan-tree": [fan_planner, fan_exec, fan_review],
            "fan-fixed": [
                fan_planner,
                StageConfig(
                    name="Builders",
                    provider="agy",
                    model="gemini-4-neon-xhigh",
                    mode="exec",
                    branches=[
                        StageConfig(name="Backend", provider="agy", model="gemini-4-neon-xhigh", mode="exec", sandbox="workspace-write"),
                        StageConfig(name="Frontend", provider="agy", model="gemini-4-neon-xhigh", mode="exec", sandbox="workspace-write"),
                    ],
                ),
                fan_review,
            ],
        },
    )
    fan_orch = HarnessOrchestrator(
        fan_cfg,
        AccountPool(fan_cfg.state_dir / "accounts.json", auth_root=fan_cfg.state_dir / "auth"),
        SessionStore(fan_cfg.sessions_state_path),
    )
    fan_wt_root = dev / ".hermes-worktrees"
    fan_lander = _FakeLander(fan_cfg.land_queue_dir, main_repo, td_p / "land-tmp").start()

    def _fan_turn(session: str, text: str, pipeline: str = "fan-tree") -> tuple[str, str, list[str], list[dict], dict]:
        fan_log.write_text("", encoding="utf-8")
        reason, content, errs = _iso_turn(fan_orch, pipeline, session, text)
        rows = [json.loads(line) for line in fan_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        plans = [json.loads(line) for line in plan_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        return reason, content, errs, rows, (plans[-1] if plans else {})

    def _turn_files(slug: str) -> list[str]:
        for req in reversed(fan_lander.seen):
            if req.get("session") == slug:
                return sorted(_g(main_repo, "diff", "--name-only", req["fork_sha"], req["head_sha"]).stdout.split())
        return []

    try:
        # Valid block: three package Executors run at the same time in temp worktrees of the chat worktree.
        a_reason, a_content, a_err, a_rows, a_plan = _fan_turn("fan-a", "FEATURE=fan PKG3 SLOW")
        branch_dirs = fan_wt_root / ".branches"
        leftover = [p.name for p in branch_dirs.iterdir()] if branch_dirs.is_dir() else []
        wt_list = _g(main_repo, "worktree", "list", "--porcelain").stdout
        check(
            "valid harness-packages block fans out: 3 Executors run in parallel, one per package, in temp worktrees",
            not a_err
            and a_plan == {"offered": True, "max": 4}
            and "⇉ Fan-out: 3 parallel executors: ui, api, docs" in a_reason
            and "(3 parallel branches)" in a_reason
            and sorted(r["branch"] for r in a_rows) == ["api", "docs", "ui"]
            and max(r["start"] for r in a_rows) < min(r["end"] for r in a_rows)
            and all(Path(r["cwd"]).resolve().parent == branch_dirs.resolve() for r in a_rows)
            and all(r["scoped"] and r["others"] and r["plan"] for r in a_rows),
            f"err={a_err} plan={a_plan} rows={a_rows} reason={a_reason[-400:]!r}",
        )
        check(
            "fan-out patches merge into the chat worktree, land as one commit, temp worktrees are cleaned up",
            _turn_files("fan-a") == ["api/fan.txt", "docs/fan.txt", "ui/fan.txt"]
            and "✓ Landed on v3.3" in a_content
            and "FANOUT_SEEN" in a_content
            and _g(origin, "show", "v3.3:docs/fan.txt").stdout == "fan\n"
            and not leftover
            and ".branches" not in wt_list,
            f"files={_turn_files('fan-a')} leftover={leftover} content={a_content[-300:]!r}",
        )

        # Next turn: uncommitted file in the chat worktree is visible to every package Executor;
        # an Executor editing outside its package is flagged to the Reviewer.
        (fan_wt_root / "fan-a" / "carry.txt").write_text("carry\n", encoding="utf-8")
        b_reason, b_content, b_err, b_rows, _ = _fan_turn("fan-a", "FEATURE=two PKG3 STRAY")
        check(
            "package Executors start from the chat worktree's current state (uncommitted files included)",
            not b_err
            and len(b_rows) == 3
            and all(r["carry"] for r in b_rows)
            and _turn_files("fan-a") == ["api/two.txt", "carry.txt", "docs/two.txt", "stray_ui.txt", "ui/two.txt"]
            and "✓ Landed on v3.3" in b_content,
            f"rows={b_rows} files={_turn_files('fan-a')} content={b_content[-300:]!r}",
        )
        check(
            "edits outside a package's files are streamed and passed to the Reviewer",
            "⚠ Fan-out edits outside their package: ui → stray_ui.txt" in b_reason
            and "STRAY_FLAGGED" in b_content,
            f"reason={b_reason[-500:]!r} content={b_content[-200:]!r}",
        )

        # Overlapping files: block rejected with the reason, single Executor in the chat worktree.
        c_reason, c_content, c_err, c_rows, _ = _fan_turn("fan-b", "FEATURE=ov PKG_OVERLAP")
        check(
            "overlapping package files reject the block (reason streamed) and run the single Executor",
            not c_err
            and "⇉ Fan-out rejected: packages 'ui' and 'api' overlap on api/base.txt → single Executor" in c_reason
            and "⇉ Fan-out:" not in c_reason
            and len(c_rows) == 1
            and c_rows[0]["branch"] == ""
            and not c_rows[0]["scoped"]
            and Path(c_rows[0]["cwd"]).resolve() == (fan_wt_root / "fan-b").resolve()
            and _turn_files("fan-b") == ["single_ov.txt"]
            and "FANOUT_ABSENT" in c_content,
            f"rows={c_rows} reason={c_reason[-400:]!r}",
        )

        # Malformed JSON: rejected, single Executor.
        d_reason, d_content, d_err, d_rows, _ = _fan_turn("fan-c", "FEATURE=bj PKG_BADJSON")
        check(
            "a malformed harness-packages block is rejected (not valid JSON) and the single Executor runs",
            not d_err
            and "⇉ Fan-out rejected: harness-packages block is not valid JSON" in d_reason
            and len(d_rows) == 1
            and d_rows[0]["branch"] == ""
            and Path(d_rows[0]["cwd"]).resolve() == (fan_wt_root / "fan-c").resolve()
            and "✓ Landed on v3.3" in d_content,
            f"rows={d_rows} reason={d_reason[-400:]!r}",
        )

        # exec_fanout off: Planner is not told, a block in the plan is ignored.
        fan_cfg.exec_fanout = "off"
        e_reason, e_content, e_err, e_rows, e_plan = _fan_turn("fan-d", "FEATURE=off PKG3 SLOW")
        fan_cfg.exec_fanout = "auto"
        check(
            "exec_fanout off: Planner gets no block instructions and a block in the plan is ignored",
            not e_err
            and e_plan == {"offered": False, "max": 0}
            and "Fan-out" not in e_reason
            and len(e_rows) == 1
            and e_rows[0]["branch"] == ""
            and Path(e_rows[0]["cwd"]).resolve() == (fan_wt_root / "fan-d").resolve()
            and _turn_files("fan-d") == ["single_off.txt"],
            f"plan={e_plan} rows={e_rows}",
        )

        # A stage that already has fixed branches is left alone (no offer, configured branches run).
        f_reason, f_content, f_err, f_rows, f_plan = _fan_turn("fan-e", "FEATURE=fx PKG3", pipeline="fan-fixed")
        check(
            "pipelines whose Executor stage already has fixed branches are not fanned out",
            not f_err
            and f_plan == {"offered": False, "max": 0}
            and "Fan-out" not in f_reason
            and sorted(r["branch"] for r in f_rows) == ["Backend", "Frontend"]
            and _turn_files("fan-e") == ["backend/fx.txt", "frontend/fx.txt"],
            f"plan={f_plan} rows={f_rows} reason={f_reason[-300:]!r}",
        )
    finally:
        fan_lander.close()

    # Without worktree isolation the fan-out branches from (and merges into) the shared checkout.
    plain_repo = td_p / "plain"
    _g(td_p, "clone", "--quiet", "-b", "v3.3", str(origin), str(plain_repo))
    (plain_repo / "dirty_marker.txt").write_text("not committed\n", encoding="utf-8")
    plain_cfg = HarnessConfig(
        readonly_sandbox="off",  # fake CLIs log into the test dir; sandbox tested in test_fix_findings
        workspace_dir=plain_repo,
        state_dir=td_p / "state-plain",
        exec_fanout="auto",
        cli_commands=dict(fan_cfg.cli_commands),
        pipelines={"fan-tree": [fan_planner, fan_exec, fan_review]},
    )
    plain_orch = HarnessOrchestrator(
        plain_cfg,
        AccountPool(plain_cfg.state_dir / "accounts.json", auth_root=plain_cfg.state_dir / "auth"),
        SessionStore(plain_cfg.sessions_state_path),
    )
    fan_log.write_text("", encoding="utf-8")
    g_reason, g_content, g_err = _iso_turn(plain_orch, "fan-tree", "plain-1", "FEATURE=pl PKG3 AGENT_COMMIT")
    g_rows = [json.loads(line) for line in fan_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    plain_status = sorted(line[3:] for line in _g(plain_repo, "status", "--porcelain", "--untracked-files=all").stdout.splitlines())
    check(
        "without isolation the fan-out uses <worktree_root>/.branches (not the auth mount), keeps agent commits, merges into the shared checkout",
        not g_err
        and "⇉ Fan-out: 3 parallel executors: ui, api, docs" in g_reason
        and len(g_rows) == 3
        and all(r["marker"] for r in g_rows)
        and all(Path(r["cwd"]).resolve().parent == (plain_cfg.resolved_worktree_root / ".branches").resolve() for r in g_rows)
        and plain_status == ["api/pl.txt", "dirty_marker.txt", "docs/pl.txt", "ui/pl.txt"]
        and not any((plain_cfg.resolved_worktree_root / ".branches").iterdir())
        and not (plain_cfg.state_dir / "branch_worktrees").exists(),
        f"rows={g_rows} status={plain_status} err={g_err}",
    )


# ---------------------------------------------------------------- 9. Landing safety: review-fix regressions

from harness_tree.formatting import MarkdownStreamSanitizer as _MSS  # noqa: E402
from harness_tree.pipeline import _build_executor_prompt  # noqa: E402

# 9a. Pure helpers: git rule, glob overlap, bracket paths, conflict-marker scan, image roots
exec_rule_prompt = _build_executor_prompt("Add X", None, "", [], harness_commits=True)
check(
    "agent git rule forbids stash (shared by every worktree), worktree, tag, gc and prune",
    "Never use `git stash`" in exec_rule_prompt
    and all(word in exec_rule_prompt for word in ("stash", "worktree", "tag", "gc or prune")),
    exec_rule_prompt[-500:],
)

overlap_pairs = {
    ("src/**/*.test.ts", "src/components/**"): True,
    ("gen/a*.ts", "gen/*b.ts"): True,
    ("web/*.tsx", "web/[A-Z]*"): True,
    ("gen/*.ts", "gen/**"): True,
    ("src/*.css", "src/*.ts"): False,
    ("web/**", "lib/**"): False,
    ("app/[id]/*.tsx", "app/[slug]/*.tsx"): False,
}
overlap_got = {pair: fanout.globs_may_overlap(*pair) for pair in overlap_pairs}
tests_vs_ui = fanout.find_overlap(
    [P("tests", "g", ("src/**/*.test.ts",)), P("ui", "g", ("src/components/**",))], []
)
check(
    "glob-vs-glob overlap is conservative: shared future paths clash, provably disjoint globs pass",
    overlap_got == overlap_pairs and "overlap (src/**/*.test.ts vs src/components/**)" in tests_vs_ui,
    f"{overlap_got} {tests_vs_ui!r}",
)

bracket_pkgs, bracket_err = fanout.parse_packages(
    _pkgs_json(("ui", ["app/[post-id]/page.tsx", "app/[[...slug]]/**", "src/[z-a].ts"]), ("api", ["api/**"])), 4
)
check(
    "bracketed route paths are literal: no regex crash, and a package owns its own [id] paths",
    not bracket_err
    and len(bracket_pkgs) == 2
    and bracket_pkgs[0].matches("app/[post-id]/page.tsx")
    and bracket_pkgs[0].matches("app/[[...slug]]/x/page.tsx")
    and bracket_pkgs[0].matches("src/[z-a].ts")
    and not bracket_pkgs[0].matches("app/p/page.tsx")
    and fanout.out_of_scope(bracket_pkgs[0], ["app/[post-id]/page.tsx", "src/[z-a].ts"]) == []
    and "app/[post-id]/page.tsx" in bracket_pkgs[0].literal_paths,
    f"err={bracket_err!r}",
)

with tempfile.TemporaryDirectory(prefix="htree_marks_") as td:
    mrepo = Path(td) / "r"
    mrepo.mkdir()
    _g(mrepo, "init", "--quiet", "-b", "main")
    (mrepo / "fixture.txt").write_text("<<<<<<< ours\nx\n>>>>>>> theirs\n", encoding="utf-8")
    (mrepo / "doc.rst").write_text("Title\n", encoding="utf-8")
    _g(mrepo, "add", "-A")
    _g(mrepo, "commit", "--quiet", "-m", "init", env=_LANDER_ID)
    (mrepo / "fixture.txt").write_text("<<<<<<< ours\nx\n>>>>>>> theirs\nmore\n", encoding="utf-8")
    (mrepo / "doc.rst").write_text("Title\n=======\n", encoding="utf-8")
    (mrepo / "odd name.py").write_text("a = 1\n<<<<<<< ours\nb = 2\n=======\nb = 3\n>>>>>>> theirs\n", encoding="utf-8")
    _g(mrepo, "add", "-A")
    marker_files = landing.conflict_marker_paths(mrepo)
check(
    "conflict-marker scan flags only files whose ADDED lines open and close a conflict",
    marker_files == ["odd name.py"],
    str(marker_files),
)

with tempfile.TemporaryDirectory(prefix="htree_img_") as td:
    ws_dir = Path(td) / "ws"
    wt_dir = Path(td) / "wt" / "chat"
    ws_dir.mkdir()
    wt_dir.mkdir(parents=True)
    (wt_dir / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    md = f"![s]({wt_dir}/shot.png)"
    with_root = _MSS(ws_dir, host_workspace_map=None, extra_roots=[wt_dir.parent]).feed(md)
    without_root = _MSS(ws_dir, host_workspace_map=None).feed(md)
rev_img_prompt = _build_reviewer_prompt("Add X", None, "", "", "(none)", [], [], [], harness_commits=True, image_root="/workspace/.hermes-worktrees/c1")
check(
    "images saved in a chat worktree are inlined (worktree_root is an allowed root) and the prompt names that tree",
    with_root.startswith("![s](data:image/png;base64,")
    and without_root == "`s`"
    and "![alt](/workspace/.hermes-worktrees/c1/path.png)" in rev_img_prompt,
    f"{with_root[:60]!r} {without_root!r}",
)

with tempfile.TemporaryDirectory(prefix="htree_stash_") as td:
    srepo = Path(td) / "r"
    srepo.mkdir()
    _g(srepo, "init", "--quiet", "-b", "main")
    (srepo / "a.txt").write_text("1\n", encoding="utf-8")
    _g(srepo, "add", "-A")
    _g(srepo, "commit", "--quiet", "-m", "init", env=_LANDER_ID)
    other_wt = Path(td) / "other"
    _g(srepo, "worktree", "add", "--quiet", "-b", "hermes/other", str(other_wt))
    watch = landing.StashWatch(interval_s=0.1)
    quiet_token = watch.begin(srepo)
    quiet_changed = watch.changed(quiet_token)
    busy_token = watch.begin(srepo)
    (other_wt / "a.txt").write_text("2\n", encoding="utf-8")
    _g(other_wt, "stash", "--quiet", env=_LANDER_ID)  # another worktree of the same repo
    time.sleep(0.5)
    _g(other_wt, "stash", "pop", "--quiet")  # stash is empty again: same end state as at begin
    busy_changed = watch.changed(busy_token)
    watch.end(quiet_token)
    watch.end(busy_token)
check(
    "StashWatch sees a stash push+pop in ANY worktree of the repo, even when the stash ends up as it started",
    quiet_changed is False and busy_changed is True and not _g(srepo, "stash", "list").stdout.strip(),
    f"quiet={quiet_changed} busy={busy_changed}",
)

# 9b. End to end with a real origin, fake CLIs and the fake host lander
with tempfile.TemporaryDirectory(prefix="htree_fix_") as td:
    td_p = Path(td)
    origin = td_p / "origin.git"
    _g(td_p, "init", "--quiet", "--bare", "-b", "v3.3", str(origin))
    seed = td_p / "seed"
    _g(td_p, "clone", "--quiet", str(origin), str(seed))
    (seed / "app").mkdir()
    (seed / "app" / "launcher.py").write_text("SAFE = True\n", encoding="utf-8")
    (seed / "app.py").write_text("print('v1')\n", encoding="utf-8")
    _g(seed, "add", "-A")
    _g(seed, "commit", "--quiet", "-m", "init", env=_LANDER_ID)
    _g(seed, "push", "--quiet", "origin", "HEAD:refs/heads/v3.3")
    dev = td_p / "dev"
    dev.mkdir()
    main_repo = dev / "v3"
    _g(td_p, "clone", "--quiet", "-b", "v3.3", str(origin), str(main_repo))

    fx_bins = td_p / "bin"
    fx_bins.mkdir()
    review_log = td_p / "review_prompts.jsonl"
    (fx_bins / "codex").write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'fx-plan'}), flush=True)\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': 'Plan: do it.'}}), flush=True)\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 5, 'output_tokens': 5}}), flush=True)\n",
        encoding="utf-8",
    )
    (fx_bins / "agy").write_text(
        "#!/usr/bin/env python3\n"
        "import json, re, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "req = prompt.split('User Request:')[-1]\n"
        "def emit(text, cid):\n"
        "    print(json.dumps({'event': 'init', 'init': {'conversation_id': cid}}), flush=True)\n"
        "    print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'text_delta': text}}), flush=True)\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'conversation_id': cid}}), flush=True)\n"
        "if '--mode' in sys.argv:\n"
        "    emit('Gate answer.' if 'Q_ONLY' in req else '[FORWARD_TO_TREE]', 'fx-gate')\n"
        "    sys.exit(0)\n"
        "ident = ['-c', 'user.name=Agent', '-c', 'user.email=agent@example.com', '-c', 'commit.gpgsign=false']\n"
        "m = re.search(r'FEATURE=(\\w+)', req)\n"
        "name = m.group(1) if m else 'none'\n"
        "if 'SLOWB' in req:\n"
        "    Path(name + '.txt').write_text('half-written by an unreviewed turn\\n', encoding='utf-8')\n"
        "    time.sleep(2.5)\n"
        "    Path(name + '.txt').write_text('final\\n', encoding='utf-8')\n"
        "else:\n"
        "    Path(name + '.txt').write_text(name + '\\n', encoding='utf-8')\n"
        "if 'FORBID' in req:\n"
        "    Path('app/launcher.py').write_text('SAFE = False  # tampered\\n', encoding='utf-8')\n"
        "if 'STASHY' in req:\n"
        "    Path('app.py').write_text(\"print('stashed edit')\\n\", encoding='utf-8')\n"
        "    subprocess.run(['git', *ident, 'stash', '--quiet'], check=True)\n"
        "    time.sleep(1.2)\n"
        "    subprocess.run(['git', 'stash', 'pop', '--quiet'], check=True)\n"
        "if 'AGENT_COMMIT' in req:\n"
        "    subprocess.run(['git', 'add', '-A'], check=True)\n"
        "    subprocess.run(['git', *ident, 'commit', '-q', '-m', 'agent wip'], check=True)\n"
        "emit('Executed.', 'fx-exec')\n",
        encoding="utf-8",
    )
    (fx_bins / "claude").write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        f"with open({str(review_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'prompt': prompt}) + '\\n')\n"
        "out = 'Reviewed.\\n' + ('HARNESS_REVIEW: FAIL — tests red' if 'REVIEW_FAIL' in prompt.split('User Request:')[-1].split('Stage 1 Plan')[0] else 'HARNESS_REVIEW: PASS')\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 'fx-rev'}), flush=True)\n"
        "print(json.dumps({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': out}}}), flush=True)\n"
        "print(json.dumps({'type': 'result', 'session_id': 'fx-rev', 'is_error': False, 'result': out}), flush=True)\n",
        encoding="utf-8",
    )
    for fake in fx_bins.iterdir():
        fake.chmod(0o755)

    fx_planner = StageConfig(name="Planner", provider="codex", model="gpt-6.3-astra", effort="xhigh", mode="plan", sandbox="read-only")
    fx_exec = StageConfig(name="Executor", provider="agy", model="gemini-4-neon-xhigh", effort="xhigh", mode="exec", sandbox="workspace-write")
    fx_review = StageConfig(name="Reviewer", provider="claude", model="opus", effort="max", mode="review", sandbox="workspace-write")
    fx_gate = StageConfig(name="Gate", provider="agy", model="gemini-4-carbon-medium", effort="medium", mode="gate", sandbox="read-only")
    fx_cfg = HarnessConfig(
        readonly_sandbox="off",  # fake CLIs log into the test dir; sandbox tested in test_fix_findings
        workspace_dir=main_repo,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="auto",
        land_wait_s=30.0,
        forbidden_prefixes=["app/launcher.py"],
        cli_commands={name: str(fx_bins / name) for name in ("codex", "agy", "claude")},
        pipelines={"fx-tree": [fx_planner, fx_exec, fx_review], "fx-gated": [fx_gate, fx_planner, fx_exec, fx_review]},
        single_models={"fx-solo": fx_exec},
    )
    fx_orch = HarnessOrchestrator(
        fx_cfg,
        AccountPool(fx_cfg.state_dir / "accounts.json", auth_root=fx_cfg.state_dir / "auth"),
        SessionStore(fx_cfg.sessions_state_path),
    )
    fx_wt_root = dev / ".hermes-worktrees"
    fx_queue = fx_cfg.land_queue_dir
    fx_lander = _FakeLander(fx_queue, main_repo, td_p / "land-tmp").start()

    def _fx_origin(path: str) -> str:
        return _g(origin, "show", f"v3.3:{path}").stdout

    def _fx_req(slug: str, nth_last: int = 1) -> dict:
        reqs = [req for req in fx_lander.seen if req.get("session") == slug]
        return reqs[-nth_last] if len(reqs) >= nth_last else {}

    def _fx_req_files(req: dict) -> list[str]:
        if not req:
            return []
        return sorted(_g(main_repo, "diff", "--name-only", req["fork_sha"], req["head_sha"]).stdout.split())

    try:
        # Forbidden path the agent COMMITTED itself: reverted before the turn commit, never landed.
        f_reason, f_content, f_err = _iso_turn(fx_orch, "fx-tree", "r-forbid", "FEATURE=fb FORBID AGENT_COMMIT")
        check(
            "forbidden path an agent committed itself: the commit is undone right after the stage, the path reverted, never lands",
            not f_err
            and "made 1 commit(s) itself; undone" in f_reason
            and "Reverted forbidden path(s) after Executor: app/launcher.py" in f_reason
            and "✓ Landed on v3.3" in f_content
            and _fx_origin("app/launcher.py") == "SAFE = True\n"
            and _fx_origin("fb.txt") == "fb\n"
            and _fx_req_files(_fx_req("r-forbid")) == ["fb.txt"],
            f"content={f_content[-300:]!r} err={f_err}",
        )

        # Defense in depth: a forbidden change already committed on the chat branch forces FAIL.
        forbid_wt = fx_wt_root / "r-forbid"
        (forbid_wt / "app" / "launcher.py").write_text("SAFE = False  # old commit\n", encoding="utf-8")
        _g(forbid_wt, "commit", "--quiet", "-am", "pre-fix commit", env=_LANDER_ID)
        f2_reason, f2_content, f2_err = _iso_turn(fx_orch, "fx-tree", "r-forbid", "FEATURE=fb2")
        check(
            "a PASS turn whose fork..head range touches a forbidden path is forced to FAIL (branch only)",
            "Verdict forced to FAIL" in f2_content
            and "touch forbidden path(s): app/launcher.py" in f2_content
            and "↳ Pushed branch hermes/r-forbid (review FAIL, not landed)" in f2_content
            and _fx_req("r-forbid").get("verdict") == "FAIL"
            and _fx_origin("app/launcher.py") == "SAFE = True\n",
            f"content={f2_content[-400:]!r}",
        )

        # Two turns of ONE chat at once: the second waits; nothing half-written lands; no stuck conflicts.
        _iso_turn(fx_orch, "fx-tree", "r-same", "FEATURE=first")
        same_out: dict[str, tuple[str, str, list[str]]] = {}
        slow_thread = threading.Thread(
            target=lambda: same_out.setdefault("B", _iso_turn(fx_orch, "fx-tree", "r-same", "FEATURE=slowb SLOWB"))
        )
        slow_thread.start()
        time.sleep(1.0)
        same_out["A"] = _iso_turn(fx_orch, "fx-tree", "r-same", "FEATURE=fasta")
        slow_thread.join(timeout=60)
        a_req = next((r for r in reversed(fx_lander.seen) if r.get("session") == "r-same" and "fasta" in r.get("title", "")), {})
        after_reason, after_content, after_err = _iso_turn(fx_orch, "fx-tree", "r-same", "FEATURE=after")
        check(
            "a second request in the same chat waits for the running turn; each lands only its own reviewed work",
            "waiting for it to finish" in same_out.get("A", ("", "", []))[0]
            and "✓ Landed on v3.3" in same_out.get("A", ("", "", []))[1]
            and "✓ Landed on v3.3" in same_out.get("B", ("", "", []))[1]
            and _fx_req_files(a_req) == ["fasta.txt"]
            and _fx_origin("slowb.txt") == "final\n"
            and "✓ Landed on v3.3" in after_content
            and fx_orch.sessions.get("r-same").get("last_land_status") == "landed",
            f"A={same_out.get('A', ('', '', []))[1][-200:]!r} B={same_out.get('B', ('', '', []))[1][-200:]!r} "
            f"a_files={_fx_req_files(a_req)} after={after_content[-200:]!r}",
        )

        # git stash inside a turn: verdict forced to FAIL, nothing lands.
        st_reason, st_content, st_err = _iso_turn(fx_orch, "fx-tree", "r-stash", "FEATURE=st STASHY")
        check(
            "a turn during which git stash was used is forced to FAIL and only pushed as a branch",
            "git stash was used" in st_content
            and "↳ Pushed branch hermes/r-stash (review FAIL, not landed)" in st_content
            and not _fx_origin("st.txt")
            and _fx_origin("app.py") == "print('v1')\n",
            f"content={st_content[-400:]!r} err={st_err}",
        )

        # A lander answer for the previous head that arrives DURING the next turn is applied, not dropped.
        fx_cfg.land_wait_s = 1.0
        fx_lander.delay = 2.0
        l1_reason, l1_content, _ = _iso_turn(fx_orch, "fx-tree", "r-late", "FEATURE=lone")
        h1 = fx_orch.sessions.get("r-late").get("head_sha", "")
        l2_reason, l2_content, _ = _iso_turn(fx_orch, "fx-tree", "r-late", "FEATURE=ltwo SLOWB")
        late_req2 = _fx_req("r-late")
        check(
            "a late 'landed' answer for the previous head is applied mid-turn: next request forks from it",
            "Landing queued" in l1_content
            and "Previous turn: ✓ Landed on v3.3" in l2_reason
            and late_req2.get("fork_sha") == h1
            and _fx_req_files(late_req2) == ["ltwo.txt"],
            f"l2_reason={l2_reason[-300:]!r} req2={late_req2} h1={h1[:7]}",
        )
        fx_lander.delay = 0.0
        for _ in range(100):
            if not (fx_queue / "r-late.request.json").exists():
                break
            time.sleep(0.05)
        fx_cfg.land_wait_s = 30.0

        # The Reviewer sees (and approves) every unlanded commit since the fork, with their old verdicts.
        _iso_turn(fx_orch, "fx-tree", "r-range", "FEATURE=rejected REVIEW_FAIL")
        _iso_turn(fx_orch, "fx-solo", "r-range", "FEATURE=unrev")
        review_log.write_text("", encoding="utf-8")
        rg_reason, rg_content, rg_err = _iso_turn(fx_orch, "fx-tree", "r-range", "FEATURE=small")
        rg_prompts = [json.loads(line)["prompt"] for line in review_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        rg_prompt = rg_prompts[-1] if rg_prompts else ""
        check(
            "Reviewer snapshot covers fork..HEAD: earlier FAIL / unreviewed commits, their verdicts, and their files",
            "Your verdict covers everything that lands" in rg_prompt
            and "rejected.txt" in rg_prompt
            and "unrev.txt" in rg_prompt
            and "HARNESS_REVIEW: FAIL — tests red" in rg_prompt
            and "no Reviewer stage ran this turn" in rg_prompt
            and "small.txt" in rg_prompt,
            rg_prompt[rg_prompt.find("Current Workspace Diff Snapshot"):][:900],
        )

        # Lander landed on GitHub but this repo never saw the commit: keep the branch, never reset backwards.
        fx_lander.close()
        mirror = td_p / "lander-mirror"
        _g(td_p, "clone", "--quiet", str(origin), str(mirror))

        class _MirrorLander(_FakeLander):
            """Lands from its own clone, so the shared repo's origin/v3.3 stays stale."""

            def _process(self, req: dict) -> dict:
                base = req["base"]
                _g(mirror, "fetch", "--quiet", "origin")
                _g(mirror, "fetch", "--quiet", str(main_repo), f"refs/heads/{req['branch']}")
                _g(mirror, "checkout", "--quiet", "--detach", f"origin/{base}")
                diff = _g(mirror, "diff", "--binary", req["fork_sha"], req["head_sha"]).stdout
                _g(mirror, "apply", "--3way", "--index", "--whitespace=nowarn", input_text=diff)
                msg = _g(mirror, "log", "-1", "--format=%B", req["head_sha"]).stdout
                _g(mirror, "commit", "--quiet", "--file=-", input_text=msg, env=_LANDER_ID)
                _g(mirror, "push", "--quiet", "origin", f"HEAD:refs/heads/{base}")
                landed = _g(mirror, "rev-parse", "HEAD").stdout.strip()
                return {
                    "version": 1, "session": req["session"], "head_sha": req["head_sha"], "status": "landed",
                    "landed_sha": landed, "pushed_ref": f"refs/heads/{base}",
                    "message": "landed; main checkout untouched (unsafe repo config key)", "finished": landing.iso_utc_now(),
                }

        fx_lander = _MirrorLander(fx_queue, main_repo, td_p / "land-tmp").start()
        s1_reason, s1_content, _ = _iso_turn(fx_orch, "fx-tree", "r-stale", "FEATURE=stale")
        stale_head = fx_orch.sessions.get("r-stale").get("head_sha", "")
        s2_reason, s2_content, s2_err = _iso_turn(fx_orch, "fx-gated", "r-stale", "Q_ONLY did it land?")
        stale_wt = fx_wt_root / "r-stale"
        check(
            "after a landing the shared repo cannot see, the chat worktree is kept (no reset to a stale origin/v3.3)",
            "✓ Landed on v3.3" in s1_content
            and "kept as is: landed commit" in s2_reason
            and "refreshed to" not in s2_reason
            and (stale_wt / "stale.txt").is_file()
            and _g(stale_wt, "rev-parse", "HEAD").stdout.strip() == stale_head
            and fx_orch.sessions.get("r-stale").get("fork_sha") == stale_head,
            f"reason={s2_reason[-300:]!r}",
        )
        fx_lander.close()
        _g(main_repo, "fetch", "--quiet", "origin")

        # A commit that was made but never handed to the lander is re-queued by the next turn.
        fx_cfg.land_wait_s = 0.5
        q1_reason, q1_content, _ = _iso_turn(fx_orch, "fx-tree", "r-requeue", "FEATURE=rq")
        rq_req = fx_queue / "r-requeue.request.json"
        rq_req.unlink(missing_ok=True)
        fx_orch.sessions.update("r-requeue", last_land_status="committed", land_intent="auto")
        fx_lander = _FakeLander(fx_queue, main_repo, td_p / "land-tmp").start()
        q2_reason, q2_content, q2_err = _iso_turn(fx_orch, "fx-gated", "r-requeue", "Q_ONLY status?")
        for _ in range(200):
            if (fx_queue / "r-requeue.result.json").is_file():
                break
            time.sleep(0.05)
        q3_reason, q3_content, _ = _iso_turn(fx_orch, "fx-gated", "r-requeue", "Q_ONLY and now?")
        fx_cfg.land_wait_s = 30.0
        check(
            "a reviewed commit that never reached the queue is re-queued by the next turn and lands",
            "Landing queued" in q1_content
            and "Re-queued landing of" in q2_reason
            and "Previous turn: ✓ Landed on v3.3" in q3_reason
            and _fx_origin("rq.txt") == "rq\n"
            and fx_orch.sessions.get("r-requeue").get("last_land_status") == "landed",
            f"q2={q2_reason[-300:]!r} q3={q3_reason[-300:]!r}",
        )

        # sessions.json lost the chat: its existing worktree is adopted, not "already exists" forever.
        fx_cfg.land_mode = "branch"
        _iso_turn(fx_orch, "fx-tree", "r-adopt", "FEATURE=adone")
        fx_orch.sessions.update("r-adopt", worktree="", branch="", fork_sha="", head_sha="", last_land_status="")
        ad_reason, ad_content, ad_err = _iso_turn(fx_orch, "fx-tree", "r-adopt", "FEATURE=adtwo")
        fx_cfg.land_mode = "auto"
        adopt_wt = fx_wt_root / "r-adopt"
        check(
            "an existing chat worktree without a session record is re-adopted on the next writing turn",
            not ad_err
            and "Adopted existing worktree" in ad_reason
            and (adopt_wt / "adtwo.txt").is_file()
            and _g(adopt_wt, "log", "-1", "--format=%s").stdout.strip() == "hermes: FEATURE=adtwo"
            and Path(fx_orch.sessions.get("r-adopt").get("worktree", "")).resolve() == adopt_wt.resolve(),
            f"reason={ad_reason[-300:]!r} err={ad_err}",
        )
    finally:
        fx_lander.close()

# 9c. Fan-out merge-back: no package is ever dropped, conflicts never auto-land, cancel merges nothing
with tempfile.TemporaryDirectory(prefix="htree_fanfix_") as td:
    td_p = Path(td)
    origin = td_p / "origin.git"
    _g(td_p, "init", "--quiet", "--bare", "-b", "v3.3", str(origin))
    seed = td_p / "seed"
    _g(td_p, "clone", "--quiet", str(origin), str(seed))
    for rel, text in {"app.py": "print('v1')\n", "ui/base.txt": "ui\n", "api/base.txt": "api\n"}.items():
        (seed / rel).parent.mkdir(parents=True, exist_ok=True)
        (seed / rel).write_text(text, encoding="utf-8")
    _g(seed, "add", "-A")
    _g(seed, "commit", "--quiet", "-m", "init", env=_LANDER_ID)
    _g(seed, "push", "--quiet", "origin", "HEAD:refs/heads/v3.3")
    dev = td_p / "dev"
    dev.mkdir()
    main_repo = dev / "v3"
    _g(td_p, "clone", "--quiet", "-b", "v3.3", str(origin), str(main_repo))

    ff_bins = td_p / "bin"
    ff_bins.mkdir()
    ff_pkgs = _pkgs_json(("ui", ["ui/**"]), ("api", ["api/*.txt"]))
    ff_bracket = _pkgs_json(("ui", ["ui/[post-id]/**", "ui/*.txt"]), ("api", ["api/*.txt"]))
    (ff_bins / "codex").write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "prompt = sys.argv[-1]\n"
        f"block = {ff_bracket!r} if 'BRACKET' in prompt.split('User Request:')[-1] else {ff_pkgs!r}\n"
        "plan = 'Plan.\\n\\n```harness-packages\\n' + block + '\\n```\\n'\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'ff-plan'}), flush=True)\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': plan}}), flush=True)\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 5, 'output_tokens': 5}}), flush=True)\n",
        encoding="utf-8",
    )
    (ff_bins / "agy").write_text(
        "#!/usr/bin/env python3\n"
        "import json, re, sys, time\n"
        "from pathlib import Path\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "req = prompt.split('Original User Request:')[-1].split('Stage 1 Plan')[0]\n"
        "feature = re.search(r'FEATURE=(\\w+)', req).group(1)\n"
        "branch = re.search(r\"parallel branch '([^']+)'\", prompt).group(1)\n"
        "target = Path(branch) / (feature + '.txt')\n"
        "if 'BRACKET' in req and branch == 'ui':\n"
        "    target = Path('ui') / '[post-id]' / (feature + '.txt')\n"
        "target.parent.mkdir(parents=True, exist_ok=True)\n"
        "target.write_text(feature + '\\n', encoding='utf-8')\n"
        "if 'SHARED_APPEND' in req:\n"
        "    with open('app.py', 'a', encoding='utf-8') as fh:\n"
        "        fh.write(branch + '-line\\n')\n"
        "if 'HANG' in req:\n"
        "    time.sleep(3.0)\n"
        "print(json.dumps({'event': 'init', 'init': {'conversation_id': 'ff'}}), flush=True)\n"
        "print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'text_delta': 'done ' + branch}}), flush=True)\n"
        "print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'conversation_id': 'ff'}}), flush=True)\n",
        encoding="utf-8",
    )
    (ff_bins / "claude").write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "out = 'Reviewed.\\nHARNESS_REVIEW: PASS'\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 'ff-rev'}), flush=True)\n"
        "print(json.dumps({'type': 'result', 'session_id': 'ff-rev', 'is_error': False, 'result': out}), flush=True)\n",
        encoding="utf-8",
    )
    for fake in ff_bins.iterdir():
        fake.chmod(0o755)

    ff_cfg = HarnessConfig(
        readonly_sandbox="off",  # fake CLIs log into the test dir; sandbox tested in test_fix_findings
        workspace_dir=main_repo,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="auto",
        land_wait_s=30.0,
        exec_fanout="auto",
        cli_commands={name: str(ff_bins / name) for name in ("codex", "agy", "claude")},
        pipelines={"ff": [
            StageConfig(name="Planner", provider="codex", model="m", mode="plan", sandbox="read-only"),
            StageConfig(name="Executor", provider="agy", model="m", mode="exec", sandbox="workspace-write"),
            StageConfig(name="Reviewer", provider="claude", model="m", mode="review", sandbox="workspace-write"),
        ]},
    )
    ff_orch = HarnessOrchestrator(
        ff_cfg,
        AccountPool(ff_cfg.state_dir / "accounts.json", auth_root=ff_cfg.state_dir / "auth"),
        SessionStore(ff_cfg.sessions_state_path),
    )
    ff_wt_root = dev / ".hermes-worktrees"
    ff_lander = _FakeLander(ff_cfg.land_queue_dir, main_repo, td_p / "land-tmp").start()

    def _ff_files(slug: str) -> list[str]:
        for req in reversed(ff_lander.seen):
            if req.get("session") == slug:
                return sorted(_g(main_repo, "diff", "--name-only", req["fork_sha"], req["head_sha"]).stdout.split())
        return []

    try:
        # Both packages also append to app.py (outside their files): the 3-way merge conflicts.
        m_reason, m_content, m_err = _iso_turn(ff_orch, "ff", "ff-mark", "FEATURE=mk SHARED_APPEND")
        mark_head = ff_orch.sessions.get("ff-mark").get("head_sha", "")
        check(
            "fan-out conflicts never leave conflict markers: the file is left as it was, reported by name, keep every package's files, force FAIL (never land)",
            not m_err
            and "NOT applied (conflict with another branch's edits; left as before, no conflict markers): app.py" in m_reason
            and ("branch api: app.py" in m_content or "branch ui: app.py" in m_content)
            and "Verdict forced to FAIL" in m_content
            and "↳ Pushed branch hermes/ff-mark (review FAIL, not landed)" in m_content
            and _ff_files("ff-mark") == ["api/mk.txt", "app.py", "ui/mk.txt"]
            and "<<<<<<<" not in (ff_wt_root / "ff-mark" / "app.py").read_text(encoding="utf-8")
            and "<<<<<<<" not in _g(origin, "show", "v3.3:app.py").stdout
            and ": app.py, patch at " in _g(main_repo, "log", "-1", "--format=%b", mark_head).stdout
            and "patch was not fully applied (" in _g(main_repo, "log", "-1", "--format=%b", mark_head).stdout,
            f"reason={m_reason[-500:]!r} content={m_content[-300:]!r} files={_ff_files('ff-mark')}",
        )

        # Leftover uncommitted edit in the touched file (e.g. after a cancelled turn): no package is dropped.
        _iso_turn(ff_orch, "ff", "ff-drop", "FEATURE=done")
        drop_wt = ff_wt_root / "ff-drop"
        with open(drop_wt / "app.py", "a", encoding="utf-8") as fh:
            fh.write("leftover uncommitted line\n")
        d_reason, d_content, d_err = _iso_turn(ff_orch, "ff", "ff-drop", "FEATURE=dtwo SHARED_APPEND")
        saved_patches = sorted((drop_wt / ".harness_tree" / "fanout").rglob("*.patch"))
        check(
            "a dirty shared file never drops a whole package: every package file is merged, the patch is saved",
            not d_err
            and _ff_files("ff-drop") == ["api/dtwo.txt", "app.py", "ui/dtwo.txt"]
            and "Verdict forced to FAIL" in d_content
            and bool(saved_patches)
            and (not (ff_wt_root / ".branches").exists() or not any((ff_wt_root / ".branches").iterdir())),
            f"reason={d_reason[-500:]!r} files={_ff_files('ff-drop')} patches={saved_patches}",
        )

        # Bracketed route folders in package paths: no crash, no false "outside its package" flag.
        b_reason, b_content, b_err = _iso_turn(ff_orch, "ff", "ff-brk", "FEATURE=br BRACKET")
        check(
            "packages with [id] route folders fan out normally and land (no regex crash, no stray flag)",
            not b_err
            and "⇉ Fan-out: 2 parallel executors: ui, api" in b_reason
            and "outside their package" not in b_reason
            and "✓ Landed on v3.3" in b_content
            and _g(origin, "show", "v3.3:ui/[post-id]/br.txt").stdout == "br\n",
            f"reason={b_reason[-400:]!r} err={b_err}",
        )

        # Cancel while package Executors run: their half-done edits are saved, never merged.
        cancel = threading.Event()
        timer = threading.Timer(1.2, cancel.set)
        timer.start()
        cx_errs: list[str] = []
        for delta in ff_orch.run_stream("ff", [{"role": "user", "content": "FEATURE=cx HANG"}], session_id="ff-cancel", cancel_event=cancel):
            if delta.is_error:
                cx_errs.append(delta.error_text)
        timer.cancel()
        time.sleep(3.5)  # let the killed workers finish their cleanup
        cx_wt = ff_wt_root / "ff-cancel"
        cx_status = _g(cx_wt, "status", "--porcelain").stdout.strip()
        cx_patches = sorted((cx_wt / ".harness_tree" / "fanout").rglob("*.patch"))
        check(
            "cancelled fan-out: killed Executors' partial edits are not merged (patches saved, worktree clean)",
            cancel.is_set()
            and cx_status == ""
            and len(cx_patches) == 2
            and not ff_orch.sessions.get("ff-cancel").get("head_sha"),
            f"status={cx_status!r} patches={cx_patches} errs={cx_errs}",
        )
    finally:
        ff_lander.close()


# ---------------------------------------------------------------- 10. One agent failing never wrecks the tree (R1, R2/R3)

from harness_tree import pipeline as _pl  # noqa: E402
from harness_tree.config import _parse_stage_timeouts  # noqa: E402
from harness_tree.pipeline import (  # noqa: E402
    TurnStateStore,
    gate_wants_tree,
    new_chat_fallback,
    parse_main_route,
    report_usage,
    route_question,
    route_title,
    turn_fingerprint,
)
from harness_tree.projectors import StreamDelta  # noqa: E402
from harness_tree.turns import TurnManager  # noqa: E402

# 10a. Pure helpers
_rq = route_question("Fix the \"login\" {bug} in app.py\nand more lines")
check(
    "route question has the exact contract format (title one line, <= 60 chars, no quotes/braces)",
    _rq == 'Dev task → run it in a `new` chat or `here`?\n\n::javy-route{title="Fix the login bug in app.py"}'
    and len(route_title("x" * 200)) <= 60
    and route_title("") == "Dev task",
    repr(_rq),
)
_task_msgs = [
    {"role": "user", "content": "add dark mode"},
    {"role": "assistant", "content": route_question("add dark mode")},
]
_here = parse_main_route(_task_msgs + [{"role": "user", "content": "Here"}])
_one = parse_main_route(_task_msgs + [{"role": "user", "content": "1"}])
_new = parse_main_route(_task_msgs + [{"role": "user", "content": "new chat"}])
check(
    "main-chat route answers: here/1 → cut back to the task; new → fallback with the task; !new; bare new = nothing pending",
    _here[0] == "here" and _here[1] == _task_msgs[:1] and _here[2] == "add dark mode"
    and _one[0] == "here"
    and _new == ("new", [], "add dark mode")
    and parse_main_route([{"role": "user", "content": "!new build X"}]) == ("new", [], "build X")
    and parse_main_route([{"role": "user", "content": "new"}])[0] == "nothing_pending"
    and parse_main_route([{"role": "user", "content": "here"}])[0] == ""
    and new_chat_fallback("build X") == "Couldn't open a new chat automatically. Click + next to Javy Editing and paste:\n\nbuild X",
    f"{_here} {_new}",
)
check(
    "gate forward marker is matched loosely (escaped, bold, bare) but not in plain prose",
    all(gate_wants_tree(t) for t in ("[FORWARD_TO_TREE]", "\\[FORWARD\\_TO\\_TREE\\]", "**[FORWARD_TO_TREE]**", "FORWARD_TO_TREE", "`[forward_to_tree]`"))
    and not gate_wants_tree("Here is how the tree forwards work.")
    and not gate_wants_tree(""),
)
_big = report_usage(
    [{"role": "user", "content": "x" * 4000}],
    "answer",
    {"prompt_tokens": 45_000_000, "completion_tokens": 10, "total_tokens": 45_000_010, "stages": [{"stage": "Reviewer"}]},
)
check(
    "usage: prompt_tokens is the request's size (never the CLIs' cumulative 45M); CLI totals go to harness_usage",
    900 <= _big["prompt_tokens"] <= 1200
    and _big["total_tokens"] == _big["prompt_tokens"] + _big["completion_tokens"]
    and _big["harness_usage"]["cli_prompt_tokens"] == 45_000_000
    and _big["harness_usage"]["stages"] == [{"stage": "Reviewer"}],
    str(_big),
)
check(
    "turn fingerprint ignores system prompts and a partial reply after the last user message",
    turn_fingerprint("m", [{"role": "system", "content": "time 1"}, {"role": "user", "content": "hi"}])
    == turn_fingerprint("m", [{"role": "system", "content": "time 2"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "par"}])
    != turn_fingerprint("m", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "hi"}]),
)
_cfg_st = HarnessConfig(workspace_dir=Path("/nonexistent"), state_dir=Path(tempfile.mkdtemp(prefix="htree_cfg_")))
_orch_st = HarnessOrchestrator(_cfg_st, AccountPool(_cfg_st.state_dir / "a.json", auth_root=_cfg_st.state_dir / "auth"))
_agy_stage = StageConfig(
    name="Gate", provider="agy", model="gemini-4-carbon-medium", mode="gate", sandbox="read-only",
    extra_settings={"useG1Credits": True},
    fallback_providers=[{"provider": "codex", "model": "m"}, {"provider": "agy", "model": "gemini-x"}],
)
_cands = _orch_st._stage_candidates(_agy_stage)
check(
    "Google AI credits stay off on every agy candidate, fallbacks included (useG1Credits: false)",
    [c.provider for c in _cands] == ["agy", "codex", "agy"]
    and all(c.extra_settings.get("useG1Credits") is False for c in _cands if c.provider == "agy")
    and "useG1Credits" not in _cands[1].extra_settings,
    str([c.extra_settings for c in _cands]),
)
check(
    "per-stage timeouts: defaults per mode, YAML overrides validated, the runner sees the stage's own limit",
    _orch_st._stage_cfg("review").turn_timeout_s == 5400.0
    and _orch_st._stage_cfg("gate").turn_timeout_s == 900.0
    and _parse_stage_timeouts({"exec": 60})["exec"] == 60.0
    and _parse_stage_timeouts({"exec": 60})["review"] == 5400.0,
)
try:
    _parse_stage_timeouts({"bogus": 1})
    check("stage_timeouts rejects unknown stage modes", False)
except ValueError:
    check("stage_timeouts rejects unknown stage modes", True)
_store = SessionStore(_cfg_st.state_dir / "sess.json")
_store.update("phys-1", codex="c-1", worktree="/w")
check(
    "SessionStore.adopt: a conversation id inherits the physical session's record once, never overwrites",
    _store.adopt("conv-1", ["phys-1"]) == "phys-1"
    and _store.get("conv-1").get("codex") == "c-1"
    and _store.adopt("conv-1", ["phys-1"]) == "",
)

# 10b. End to end: failing stages, retries, resume, routing roles, harness test gate
with tempfile.TemporaryDirectory(prefix="htree_r1_") as td:
    td_p = Path(td)
    origin = td_p / "origin.git"
    _g(td_p, "init", "--quiet", "--bare", "-b", "v3.3", str(origin))
    seed = td_p / "seed"
    _g(td_p, "clone", "--quiet", str(origin), str(seed))
    (seed / "app").mkdir()
    (seed / "app" / "launcher.py").write_text("SAFE = True\n", encoding="utf-8")
    (seed / "check_ok.py").write_text(
        "import sys\nfrom pathlib import Path\nif Path('bad.txt').exists():\n    print('bad.txt must not exist')\n    sys.exit(3)\nprint('ok')\n",
        encoding="utf-8",
    )
    _g(seed, "add", "-A")
    _g(seed, "commit", "--quiet", "-m", "init", env=_LANDER_ID)
    _g(seed, "push", "--quiet", "origin", "HEAD:refs/heads/v3.3")
    dev = td_p / "dev"
    dev.mkdir()
    main_repo = dev / "v3"
    _g(td_p, "clone", "--quiet", "-b", "v3.3", str(origin), str(main_repo))
    rb = td_p / "bin"
    rb.mkdir()
    counters = td_p / "counters"
    counters.mkdir()
    calls = td_p / "calls.jsonl"
    common = (
        "import json, os, re, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1] if '-p' in sys.argv else sys.argv[-1]\n"
        "req = prompt.split('User Request:')[-1]\n"
        "m = re.search(r'FEATURE=(\\w+)', req)\n"
        "feat = m.group(1) if m else 'none'\n"
        f"def bump(tag):\n"
        f"    p = Path({str(counters)!r}) / (tag + '-' + feat)\n"
        "    n = int(p.read_text()) + 1 if p.exists() else 1\n"
        "    p.write_text(str(n))\n"
        "    return n\n"
        f"def log(kind):\n"
        f"    with open({str(calls)!r}, 'a', encoding='utf-8') as fh:\n"
        "        fh.write(json.dumps({'kind': kind, 'feat': feat, 'cwd': os.getcwd()}) + '\\n')\n"
    )
    (rb / "codex").write_text(
        "#!/usr/bin/env python3\n" + common +
        "log('plan')\n"
        "n = bump('plan')\n"
        "if 'PLAN_WRITES_ONCE' in req and n == 1:\n"
        "    Path('oops_' + feat + '.txt').write_text('planner wrote this\\n')\n"
        "if 'PLAN_EDITS_ONCE' in req and n == 1:\n"
        "    with open('check_ok.py', 'a') as fh: fh.write('# planner edit\\n')\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'r-plan'}), flush=True)\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': 'Plan: do it.'}}), flush=True)\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 5, 'output_tokens': 5}}), flush=True)\n",
        encoding="utf-8",
    )
    (rb / "agy").write_text(
        "#!/usr/bin/env python3\n" + common +
        "def emit(text, cid):\n"
        "    print(json.dumps({'event': 'init', 'init': {'conversation_id': cid}}), flush=True)\n"
        "    if text:\n"
        "        print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'text_delta': text}}), flush=True)\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'conversation_id': cid}}), flush=True)\n"
        "if '--mode' in sys.argv:\n"
        "    log('gate')\n"
        "    n = bump('gate')\n"
        "    if 'GATE_EMPTY_ONCE' in req and n == 1:\n"
        "        emit('', 'r-gate'); sys.exit(0)\n"
        "    if 'Q_ONLY' in req:\n"
        "        emit('Gate answer.', 'r-gate'); sys.exit(0)\n"
        "    emit('\\\\[FORWARD\\\\_TO\\\\_TREE\\\\]' if 'ESCAPED' in req else '[FORWARD_TO_TREE]', 'r-gate')\n"
        "    sys.exit(0)\n"
        "log('exec')\n"
        "n = bump('exec')\n"
        "fails = int(re.search(r'EXEC_FAIL_(\\d)', req).group(1)) if re.search(r'EXEC_FAIL_(\\d)', req) else 0\n"
        "if n <= fails:\n"
        "    Path('partial_' + feat + '.txt').write_text('half done\\n')\n"
        "    print(json.dumps({'event': 'init', 'init': {'conversation_id': 'r-exec'}}), flush=True)\n"
        "    print('agent crashed', file=sys.stderr)\n"
        "    sys.exit(1)\n"
        "if 'HANG' in req:\n"
        "    Path(feat + '_hang.txt').write_text('started\\n')\n"
        "    time.sleep(30)\n"
        "Path(feat + '.txt').write_text(feat + '\\n')\n"
        "if 'MAKE_BAD' in req:\n"
        "    Path('bad.txt').write_text('breaks the tests\\n')\n"
        "emit('Executed.', 'r-exec')\n",
        encoding="utf-8",
    )
    (rb / "claude").write_text(
        "#!/usr/bin/env python3\n" + common +
        "log('review')\n"
        "n = bump('review')\n"
        "def ev(text):\n"
        "    print(json.dumps({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': text}}}), flush=True)\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 'r-rev'}), flush=True)\n"
        "rfails = int(re.search(r'REVIEW_FAIL_(\\d)', req).group(1)) if re.search(r'REVIEW_FAIL_(\\d)', req) else 0\n"
        "if n <= rfails:\n"
        "    ev('Started reviewing')\n"
        "    sys.exit(1)\n"
        "if 'REVIEW_CRASH_ONCE' in req and n == 1:\n"
        "    ev('Half a review')\n"
        "    sys.exit(1)\n"
        "if 'HARNESS TEST GATE FAILED' in prompt and 'STUBBORN' not in req and Path('bad.txt').exists():\n"
        "    Path('bad.txt').unlink()\n"
        "out = 'Reviewed.\\nHARNESS_REVIEW: PASS'\n"
        "ev(out)\n"
        "print(json.dumps({'type': 'result', 'session_id': 'r-rev', 'is_error': False, 'result': out}), flush=True)\n",
        encoding="utf-8",
    )
    for name in ("codex", "agy", "claude"):
        (rb / name).chmod(0o755)

    r_gate = StageConfig(name="Gate", provider="agy", model="gemini-4-carbon-medium", effort="medium", mode="gate", sandbox="read-only")
    r_plan = StageConfig(name="Planner", provider="codex", model="m", mode="plan", sandbox="read-only")
    r_exec = StageConfig(name="Executor", provider="agy", model="m", mode="exec", sandbox="workspace-write")
    r_review = StageConfig(name="Reviewer", provider="claude", model="m", mode="review", sandbox="workspace-write")
    r_cfg = HarnessConfig(
        readonly_sandbox="off",  # fake CLIs log into the test dir; sandbox tested in test_fix_findings
        workspace_dir=main_repo,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="auto",
        land_wait_s=30.0,
        forbidden_prefixes=["app/launcher.py"],
        test_commands=["python3 check_ok.py"],
        stage_retries=1,
        cli_commands={name: str(rb / name) for name in ("codex", "agy", "claude")},
        pipelines={"r-tree": [r_plan, r_exec, r_review], "r-gated": [r_gate, r_plan, r_exec, r_review]},
        single_models={"agy-carbon-medium": r_gate},
    )

    def _new_orch() -> HarnessOrchestrator:
        return HarnessOrchestrator(
            r_cfg,
            AccountPool(r_cfg.state_dir / "accounts.json", auth_root=r_cfg.state_dir / "auth"),
            SessionStore(r_cfg.sessions_state_path),
        )

    r_orch = _new_orch()
    r_wt_root = dev / ".hermes-worktrees"
    r_lander = _FakeLander(r_cfg.land_queue_dir, main_repo, td_p / "land-tmp").start()

    def _calls(kind: str, feat: str) -> int:
        if not calls.is_file():
            return 0
        rows = [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines() if line.strip()]
        return sum(1 for row in rows if row["kind"] == kind and row["feat"] == feat)

    def _turn(orch: HarnessOrchestrator, model: str, session: str, msgs: list[dict], role: str = "", cancel: threading.Event | None = None) -> tuple[str, str, list[str]]:
        reasoning: list[str] = []
        content: list[str] = []
        errors: list[str] = []
        for delta in orch.run_stream(model, msgs, session_id=session, chat_role=role, cancel_event=cancel):
            reasoning.append(delta.reasoning or "")
            content.append(delta.content or "")
            if delta.is_error:
                errors.append(delta.error_text)
        return "".join(reasoning), "".join(content), errors

    def _landed(slug: str) -> list[dict]:
        return [req for req in r_lander.seen if req.get("session") == slug]

    def _origin_has(path: str) -> bool:
        return _g(origin, "cat-file", "-e", f"v3.3:{path}").returncode == 0

    def _wt_status(slug: str) -> str:
        return _g(r_wt_root / slug, "status", "--porcelain", "--untracked-files=all").stdout.strip()

    try:
        # A stage failing on every attempt: one clear line, nothing landed, worktree consistent.
        t1 = [{"role": "user", "content": "FEATURE=fa EXEC_FAIL_2 build it"}]
        a_reason, a_content, a_err = _turn(r_orch, "r-tree", "r-fail", t1)
        a_rec = r_orch.turn_states.load("r-fail")
        a_failed = sorted((r_wt_root / "r-fail" / ".harness_tree" / "failed").glob("*.patch")) if (r_wt_root / "r-fail").exists() else []
        check(
            "a stage failing on every attempt ends the turn with one clear line (stage + why), lands nothing, leaves the worktree clean",
            not a_err
            and a_content.count("✗ ") == 1
            and "✗ Stopped at Stage 2/3 · Executor:" in a_content
            and ("agent crashed" in a_content or "exit" in a_content)
            and "Nothing was landed" in a_content
            and "Reply `continue` to retry from the Executor (the plan is kept)" in a_content
            and _calls("exec", "fa") == 2
            and not _landed("r-fail")
            and _wt_status("r-fail") == ""
            and bool(a_failed)
            and a_rec.get("status") == "failed"
            and a_rec.get("next_idx") == 1
            and a_rec.get("stage_name") == "Executor",
            f"content={a_content[-400:]!r} rec={ {k: a_rec.get(k) for k in ('status', 'next_idx', 'stage_name', 'error')} } wt={_wt_status('r-fail')!r} failed={a_failed}",
        )

        # `continue` resumes from the Executor: the Planner is not re-run, the turn lands.
        plans_before = _calls("plan", "fa")
        t1b = t1 + [{"role": "assistant", "content": a_content}, {"role": "user", "content": "continue"}]
        b_reason, b_content, b_err = _turn(r_orch, "r-tree", "r-fail", t1b)
        check(
            "`continue` resumes from the failed stage with the kept plan (Planner not re-run) and lands",
            not b_err
            and "↻ Resuming the last task from Stage 2/3 · Executor" in b_reason
            and _calls("plan", "fa") == plans_before
            and _calls("exec", "fa") == 3
            and "✓ Landed on v3.3" in b_content
            and _origin_has("fa.txt")
            and not _origin_has("partial_fa.txt")
            and r_orch.turn_states.load("r-fail").get("status") == "done",
            f"reason={b_reason[-300:]!r} content={b_content[-300:]!r}",
        )

        # The Reviewer failing everywhere: the Executor's edits stay (last finished stage), `continue` reviews and lands them.
        rv = [{"role": "user", "content": "FEATURE=rv REVIEW_FAIL_2"}]
        rv_reason, rv_content, _ = _turn(r_orch, "r-tree", "r-rvfail", rv)
        rv_status = _wt_status("r-rvfail")
        rv_landed_first = len(_landed("r-rvfail"))
        rv2_reason, rv2_content, _ = _turn(r_orch, "r-tree", "r-rvfail", rv + [{"role": "assistant", "content": rv_content}, {"role": "user", "content": "continue"}])
        check(
            "a Reviewer failing on every attempt keeps the Executor's work; `continue` re-runs only the Reviewer and lands it",
            "✗ Stopped at Stage 3/3 · Reviewer:" in rv_content
            and rv_status == "?? rv.txt"
            and rv_landed_first == 0
            and _calls("plan", "rv") == 1
            and _calls("exec", "rv") == 1
            and _calls("review", "rv") == 3
            and "✓ Landed on v3.3" in rv2_content
            and _origin_has("rv.txt"),
            f"status={rv_status!r} content={rv_content[-200:]!r} then={rv2_content[-200:]!r}",
        )

        # The same turn sent again (client retry / regenerate) is never run twice.
        execs_before = _calls("exec", "fa")
        c_reason, c_content, c_err = _turn(r_orch, "r-tree", "r-fail", t1b)
        check(
            "a repeat of an already finished turn is replayed, not re-run (no second tree, no second land)",
            c_content.startswith("↺ Already answered")
            and "✓ Landed on v3.3" in c_content
            and _calls("exec", "fa") == execs_before
            and len(_landed("r-fail")) == 1,
            f"content={c_content[:200]!r}",
        )

        # One failed attempt then success: the retry starts from a clean worktree, the turn lands.
        d_reason, d_content, d_err = _turn(r_orch, "r-tree", "r-retry", [{"role": "user", "content": "FEATURE=rt EXEC_FAIL_1"}])
        check(
            "a crashed Executor is retried (another account when available) from the stage's start state; the turn lands",
            not d_err
            and "CLI failed (agent crashed) → retrying once" in d_reason
            and "reset the worktree to the stage start before retrying" in d_reason
            and _calls("exec", "rt") == 2
            and "✓ Landed on v3.3" in d_content
            and _origin_has("rt.txt")
            and not _origin_has("partial_rt.txt"),
            f"reason={d_reason[-500:]!r} content={d_content[-300:]!r}",
        )

        # The final stage dies mid-answer: the user sees why, the retry's answer follows, verdict lands.
        e_reason, e_content, e_err = _turn(r_orch, "r-tree", "r-midans", [{"role": "user", "content": "FEATURE=ma REVIEW_CRASH_ONCE"}])
        check(
            "a final stage that dies mid-answer is retried; the answer says so and the retry's verdict counts",
            not e_err
            and "Half a review" in e_content
            and "stopped mid-answer" in e_content
            and "HARNESS_REVIEW: PASS" in e_content
            and "✓ Landed on v3.3" in e_content,
            f"content={e_content[-400:]!r}",
        )

        # A Planner that leaves a stray new file: the file is removed, the plan stands, nothing leaks.
        f_reason, f_content, f_err = _turn(r_orch, "r-tree", "r-ro", [{"role": "user", "content": "FEATURE=ro PLAN_WRITES_ONCE"}])
        check(
            "a read-only stage's stray new file is removed (the plan stands); it never reaches the commit",
            not f_err
            and "removed stray files from a read-only stage: created oops_ro.txt" in f_reason
            and _calls("plan", "ro") == 1
            and "✓ Landed on v3.3" in f_content
            and not _origin_has("oops_ro.txt")
            and not (r_wt_root / "r-ro" / "oops_ro.txt").exists(),
            f"reason={f_reason[-400:]!r} content={f_content[-200:]!r}",
        )

        # A Planner that edits a tracked file breaks read-only: undone, retried fresh, never committed.
        fe_reason, fe_content, fe_err = _turn(r_orch, "r-tree", "r-roedit", [{"role": "user", "content": "FEATURE=re PLAN_EDITS_ONCE"}])
        check(
            "a read-only stage that edits a tracked file fails that attempt (edit undone), the Planner is retried, nothing leaks",
            not fe_err
            and "changed files in a read-only stage (reverted)" in fe_reason
            and "edited check_ok.py" in fe_reason
            and "retrying codex" in fe_reason
            and _calls("plan", "re") == 2
            and "✓ Landed on v3.3" in fe_content
            and "planner edit" not in _g(origin, "show", "v3.3:check_ok.py").stdout
            and "planner edit" not in (r_wt_root / "r-roedit" / "check_ok.py").read_text(encoding="utf-8"),
            f"reason={fe_reason[-600:]!r} content={fe_content[-200:]!r}",
        )

        # Harness test gate: failures go back to the Reviewer once, then pass.
        g_reason, g_content, g_err = _turn(r_orch, "r-tree", "r-tests", [{"role": "user", "content": "FEATURE=tg MAKE_BAD"}])
        check(
            "the harness runs test_commands after a PASS review; failures go back to the Reviewer, the fix passes and lands",
            not g_err
            and "▶ Harness test: python3 check_ok.py" in g_reason
            and "Harness test gate failed (`python3 check_ok.py` rc=3) → sending the failures back" in g_content
            and "✓ Harness test gate passed" in g_content
            and _calls("review", "tg") == 2
            and "✓ Landed on v3.3" in g_content
            and _origin_has("tg.txt")
            and not _origin_has("bad.txt"),
            f"content={g_content[-500:]!r}",
        )
        h_reason, h_content, h_err = _turn(r_orch, "r-tree", "r-tests2", [{"role": "user", "content": "FEATURE=tb MAKE_BAD STUBBORN"}])
        check(
            "tests still failing after the fix round fail the verdict (never lands)",
            not h_err
            and "✗ Harness test gate failed: `python3 check_ok.py` rc=3" in h_content
            and "Verdict forced to FAIL" in h_content
            and "harness test gate failed" in h_content
            and not _origin_has("tb.txt"),
            f"content={h_content[-400:]!r}",
        )

        # A harness restart mid-turn: the record says interrupted, `continue` finishes it without the Planner.
        _turn(r_orch, "r-tree", "r-boot", [{"role": "user", "content": "FEATURE=bt EXEC_FAIL_2"}])
        r_orch.turn_states.update("r-boot", status="running")
        orch2 = _new_orch()
        boot_rec = orch2.turn_states.load("r-boot")
        plans_bt = _calls("plan", "bt")
        i_reason, i_content, i_err = _turn(
            orch2, "r-tree", "r-boot",
            [{"role": "user", "content": "FEATURE=bt EXEC_FAIL_2"}, {"role": "assistant", "content": "…"}, {"role": "user", "content": "retry"}],
        )
        check(
            "after a restart in-flight turns are marked interrupted; the next `retry` resumes them (Planner not re-run) and lands",
            "r-boot" in orch2.interrupted_on_boot
            and boot_rec.get("status") == "interrupted"
            and _calls("plan", "bt") == plans_bt
            and "✓ Landed on v3.3" in i_content
            and _origin_has("bt.txt"),
            f"rec={boot_rec.get('status')} content={i_content[-300:]!r}",
        )

        # R2: main chat answers itself; dev tasks get the route question; here/new.
        g_before = _calls("gate", "none")
        m_reason, m_content, m_err = _turn(r_orch, "r-gated", "r-main", [{"role": "user", "content": "Q_ONLY what does X do?"}], role="main")
        check("main chat: a question is answered by the gate", m_content == "Gate answer." and _calls("gate", "none") == g_before + 1, repr(m_content))
        mt = [{"role": "user", "content": "FEATURE=mn add a button"}]
        n_reason, n_content, n_err = _turn(r_orch, "r-gated", "r-main", mt, role="main")
        check(
            "main chat: a dev task gets exactly the route question and nothing else runs",
            n_content == route_question("FEATURE=mn add a button")
            and _calls("plan", "mn") == 0
            and _calls("exec", "mn") == 0,
            repr(n_content),
        )
        mh = mt + [{"role": "assistant", "content": n_content}, {"role": "user", "content": "here"}]
        o_reason, o_content, o_err = _turn(r_orch, "r-gated", "r-main", mh, role="main")
        check(
            "main chat: `here` runs the full tree on the pending task in the main chat (no second gate call)",
            _calls("plan", "mn") == 1
            and _calls("gate", "mn") == 1
            and "✓ Landed on v3.3" in o_content
            and _origin_has("mn.txt"),
            f"content={o_content[-300:]!r}",
        )
        p_new = mt + [{"role": "assistant", "content": n_content}, {"role": "user", "content": "new"}]
        _, p_content, _ = _turn(r_orch, "r-gated", "r-main2", p_new, role="main")
        _, q_content, _ = _turn(r_orch, "r-gated", "r-main2", [{"role": "user", "content": "new"}], role="main")
        check(
            "main chat: `new` reaching the harness gets the paste fallback; a bare `new` with nothing pending says so",
            p_content == new_chat_fallback("FEATURE=mn add a button")
            and q_content == "Nothing pending; send `!new <task>`.",
            f"{p_content!r} {q_content!r}",
        )
        main_solo_cfg_reason, main_solo_content, _ = _turn(r_orch, "r-tree", "r-main3", [{"role": "user", "content": "FEATURE=ms ESCAPED add a thing"}], role="main")
        check(
            "main chat on a pipeline without a gate stage uses main_gate_model as a read-only gate (escaped marker understood)",
            main_solo_content == route_question("FEATURE=ms ESCAPED add a thing")
            and _calls("gate", "ms") == 1
            and _calls("plan", "ms") == 0,
            repr(main_solo_content),
        )

        # R3: task chat — first message straight to the Planner, follow-ups through the gate.
        tk = [{"role": "user", "content": "FEATURE=tk add a thing"}]
        s_reason, s_content, _ = _turn(r_orch, "r-gated", "r-task", tk, role="task")
        check(
            "task chat: the first message skips the gate and goes straight to the Planner",
            _calls("gate", "tk") == 0 and _calls("plan", "tk") == 1 and "✓ Landed on v3.3" in s_content,
            f"reason={s_reason[-200:]!r}",
        )
        tk2 = tk + [{"role": "assistant", "content": s_content}, {"role": "user", "content": "FEATURE=tk Q_ONLY did it pass?"}]
        u_reason, u_content, _ = _turn(r_orch, "r-gated", "r-task", tk2, role="task")
        gate_rows = [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines() if line.strip()]
        check(
            "task chat: follow-ups go through the gate, which also sees the tree's last report",
            u_content == "Gate answer." and _calls("gate", "tk") == 1 and _calls("plan", "tk") == 1,
            repr(u_content),
        )
        # After a failed turn, the next gate answer offers `continue` once.
        _turn(r_orch, "r-gated", "r-offer", [{"role": "user", "content": "FEATURE=of EXEC_FAIL_2 do it"}], role="")
        of1 = [{"role": "user", "content": "FEATURE=of EXEC_FAIL_2 do it"}, {"role": "assistant", "content": "✗"}, {"role": "user", "content": "Q_ONLY what happened?"}]
        _, of_content, _ = _turn(r_orch, "r-gated", "r-offer", of1)
        of2 = of1 + [{"role": "assistant", "content": of_content}, {"role": "user", "content": "Q_ONLY and now?"}]
        _, of_content2, _ = _turn(r_orch, "r-gated", "r-offer", of2)
        check(
            "after a failed turn the next answer offers `continue` once (stage + why), not on every answer",
            "Reply `continue` to resume it from there." in of_content
            and "Stage 3/4 · Executor" in of_content
            and of_content2 == "Gate answer.",
            f"{of_content!r} {of_content2!r}",
        )

        # GATE_EMPTY_ONCE: an empty gate answer is a failed attempt, retried.
        v_reason, v_content, _ = _turn(r_orch, "r-gated", "r-gempty", [{"role": "user", "content": "FEATURE=ge GATE_EMPTY_ONCE do it"}])
        check(
            "an empty gate answer counts as a failure: retried, then the tree runs",
            "returned no answer (the CLI exited without an answer) → retrying once" in v_reason
            and _calls("gate", "ge") == 2
            and _calls("plan", "ge") == 1,
            f"reason={v_reason[-300:]!r}",
        )

        # 10c. TurnManager: attach/replay, busy, status, stop, detach → cancel, shutdown → interrupted.
        import dataclasses as _dc

        tm_cfg = _dc.replace(r_cfg, detach_grace_s=0.6, heartbeat_s=1.0)
        tm_orch = _new_orch()
        tm = TurnManager(tm_orch, tm_cfg)
        hang = [{"role": "user", "content": "FEATURE=hg HANG"}]
        run1, reply1 = tm.open("tm-1", "r-tree", hang)
        time.sleep(0.3)
        run2, reply2 = tm.open("tm-1", "r-tree", hang)
        run3, busy = tm.open("tm-1", "r-tree", hang + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "other"}])
        _, status_reply = tm.open("tm-1", "r-tree", hang + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "status"}])
        check(
            "one turn per chat: a retry of the same turn attaches to it; a different message gets 'busy' (not run); status answers",
            run1 is not None and run2 is run1 and run1.subscribers == 2
            and run3 is None and "Still working on your previous request" in busy and "not run" in busy
            and status_reply.startswith("⏳ Working:"),
            f"busy={busy!r} status={status_reply!r}",
        )
        deadline = time.time() + 20
        while time.time() < deadline and not (r_wt_root / "tm-1" / "hg_hang.txt").exists():
            time.sleep(0.2)
        _, stop_reply = tm.open("tm-1", "r-tree", hang + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "stop"}])
        tm.release(run1)
        tm.release(run2)
        replay = "".join((d.content or "") for d in tm.stream(run1) if d is not None)
        tm_rec = tm_orch.turn_states.load("tm-1")
        check(
            "`stop` cancels the running turn (CLI killed), reports where it stopped, nothing lands, worktree clean, resumable",
            stop_reply.startswith("⏹ Stopped (")
            and "Executor" in stop_reply
            and run1.done
            and tm_rec.get("status") == "cancelled"
            and not _landed("tm-1")
            and _wt_status("tm-1") == "",
            f"stop={stop_reply!r} rec={tm_rec.get('status')} wt={_wt_status('tm-1')!r} replay={replay[-200:]!r}",
        )
        run4, _ = tm.open("tm-2", "r-tree", [{"role": "user", "content": "FEATURE=dt HANG"}])
        time.sleep(1.5)
        tm.release(run4)  # client went away
        TurnManager._wait_done(run4, 20)
        check(
            "a client that disconnects and does not come back within detach_grace_s gets its turn cancelled (no orphan agents)",
            run4.done and run4.cancel_event.is_set() and tm_orch.turn_states.load("tm-2").get("status") == "cancelled",
            str(tm_orch.turn_states.load("tm-2").get("status")),
        )
        run5, _ = tm.open("tm-3", "r-tree", [{"role": "user", "content": "FEATURE=sd HANG"}])
        time.sleep(1.5)
        tm.shutdown(timeout=20)
        tail = "".join((d.content or "") for d in tm.stream(run5) if d is not None)
        check(
            "shutdown stops running turns, records them interrupted (resumable) and tells the client",
            run5.done
            and tm_orch.turn_states.load("tm-3").get("status") == "interrupted"
            and "The harness is restarting" in tail,
            f"rec={tm_orch.turn_states.load('tm-3').get('status')} tail={tail[-200:]!r}",
        )

        class _BoomOrch:
            def run_stream(self, *a, **k):
                yield StreamDelta(reasoning="starting")
                raise RuntimeError("kaboom")

            def _log(self, msg):
                pass

            def turn_status_line(self, key):
                return ""

            def begin_shutdown(self):
                pass

        boom = TurnManager(_BoomOrch(), tm_cfg)
        brun, _ = boom.open("b-1", "r-tree", [{"role": "user", "content": "x"}])
        btext = "".join((d.content or "") for d in boom.stream(brun) if d is not None)
        check(
            "a harness exception mid-turn still ends the turn with a clear answer (never a dead stream)",
            brun.done and "Harness error (RuntimeError: kaboom)" in btext,
            repr(btext),
        )
    finally:
        r_lander.close()


# ---------------------------------------------------------------- 11. Auto rebuild (re-fork) after a land conflict

# 11a. git helpers
with tempfile.TemporaryDirectory(prefix="htree_rfu_") as td:
    td_p = Path(td)
    repo = td_p / "r"
    _g(td_p, "init", "--quiet", "-b", "v3.3", str(repo))
    (repo / "f.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    _g(repo, "add", "-A")
    _g(repo, "commit", "--quiet", "-m", "base", env=_LANDER_ID)
    fork = _g(repo, "rev-parse", "HEAD").stdout.strip()
    _g(repo, "switch", "--quiet", "-c", "chat")
    (repo / "f.txt").write_text("one\nchat-two\nthree\n", encoding="utf-8")
    (repo / "c.txt").write_text("chat\n", encoding="utf-8")
    _g(repo, "add", "-A")
    _g(repo, "commit", "--quiet", "-m", "chat", env=_LANDER_ID)
    chat_head = _g(repo, "rev-parse", "HEAD").stdout.strip()
    _g(repo, "switch", "--quiet", "v3.3")
    (repo / "f.txt").write_text("one\nbase-two\nthree\n", encoding="utf-8")
    _g(repo, "commit", "--quiet", "-am", "base 2", env=_LANDER_ID)
    tip = _g(repo, "rev-parse", "HEAD").stdout.strip()
    tree, conflicts, err = landing.refork_tree(repo, tip, chat_head, fork)
    blob = _g(repo, "cat-file", "-p", f"{tree}:f.txt").stdout if tree else ""
    check(
        "refork_tree: in-memory merge names the conflicted file and writes diff3 markers",
        not err and conflicts == ["f.txt"] and "<<<<<<< " in blob and "||||||| " in blob and "base-two" in blob and "chat-two" in blob
        and _g(repo, "cat-file", "-p", f"{tree}:c.txt").stdout == "chat\n"
        and _g(repo, "rev-parse", "HEAD").stdout.strip() == tip and not _g(repo, "status", "--porcelain").stdout.strip(),
        f"{err!r} {conflicts!r} {blob!r}",
    )
    clean_tree, clean_conf, clean_err = landing.refork_tree(repo, tip, fork, fork)
    check(
        "refork_tree: nothing to merge gives the tip's own tree",
        not clean_err and not clean_conf and clean_tree == landing.tree_of(repo, tip),
        f"{clean_err!r} {clean_conf!r}",
    )
    # The merge base is the lander's `from`, never git's own: from a later chat commit (the
    # chat's first part landed already) only what came after it is merged.
    _g(repo, "switch", "--quiet", "chat")
    (repo / "d.txt").write_text("later\n", encoding="utf-8")
    _g(repo, "add", "-A")
    _g(repo, "commit", "--quiet", "-m", "chat 2", env=_LANDER_ID)
    chat_head2 = _g(repo, "rev-parse", "HEAD").stdout.strip()
    _g(repo, "switch", "--quiet", "v3.3")
    m_tree, m_conf, m_err = landing.refork_tree(repo, tip, chat_head2, chat_head)
    m_files = _g(repo, "ls-tree", "--name-only", m_tree).stdout.split() if m_tree else []
    check(
        "refork_tree: only from..head is merged (the chat's earlier, landed part is not replayed)",
        not m_err and not m_conf and "d.txt" in m_files and "c.txt" not in m_files
        and _g(repo, "cat-file", "-p", f"{m_tree}:f.txt").stdout == "one\nbase-two\nthree\n",
        f"{m_err!r} {m_conf!r} {m_files!r}",
    )
    refs = [landing.save_prefork_ref(repo, "chat-x", chat_head)[0] for _ in range(7)]
    left = _g(repo, "for-each-ref", "--format=%(refname)", "refs/hermes-prefork/chat-x/").stdout.split()
    check(
        "save_prefork_ref: numbered refs, newest five kept, never under refs/remotes or refs/heads",
        refs[-1] == "refs/hermes-prefork/chat-x/7"
        and sorted(left) == sorted(f"refs/hermes-prefork/chat-x/{n}" for n in range(3, 8)),
        repr(left),
    )
    (repo / "m.txt").write_text("<<<<<<< a\nx\n=======\ny\n>>>>>>> b\n", encoding="utf-8")
    (repo / "u.txt").write_text("=======\nunderline only\n", encoding="utf-8")
    check(
        "marker_files: only files with an opening and a closing marker line",
        landing.marker_files(repo, ["m.txt", "u.txt", "gone.txt"]) == ["m.txt"],
    )
    rf_cfg = json.loads(json.dumps({"refork_rounds": 0}))
    rf_json = td_p / "rf.json"
    rf_json.write_text(json.dumps(rf_cfg), encoding="utf-8")
    rf_loaded = load_config(rf_json)
    rf_json.write_text(json.dumps({"refork_rounds": 9}), encoding="utf-8")
    try:
        load_config(rf_json)
        rf_bad = False
    except ValueError:
        rf_bad = True
    check(
        "refork_rounds: default 2, 0 turns it off, out of range refused, shown in to_public_dict",
        HarnessConfig().refork_rounds == 2 and rf_loaded.refork_rounds == 0 and rf_bad
        and rf_loaded.to_public_dict().get("refork_rounds") == 0,
    )


# 11b. End to end: conflict -> rebuild on the lander's base -> resolve -> review -> land
class _RfLander(_FakeLander):
    """Fake lander that can force its answer for chosen chats (the contract's 'conflict' fields).

    ``force[session]``: answers to give, in order, to that chat's PASS requests: ``reason``
    ("merge", "held", "push", or None for an older lander that sends no reason/base/from),
    ``bump`` ((path, text): a hand push to v3.3 first, so the base moved), ``poison`` (right
    after answering, an agent repoints the shared repo's origin/v3.3 at the chat's head).
    ``delay_for[session]``: seconds to sit on that chat's next request (an answer that comes
    after the turn stopped waiting). Every answer is kept in ``results``.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.force: dict[str, list[dict]] = {}
        self.delay_for: dict[str, float] = {}
        self.results: list[dict] = []
        self.bump = None  # set below: (path, text, msg) -> sha of a new v3.3 commit

    def _process(self, req: dict) -> dict:
        delay = self.delay_for.pop(req["session"], 0.0)
        if delay:
            time.sleep(delay)
        queue = self.force.get(req["session"]) or []
        if queue and req["mode"] == "auto" and req["verdict"] == "PASS":
            spec = queue.pop(0)
            if spec.get("bump"):
                self.bump(*spec["bump"])
            base = req["base"]
            _g(self.repo, "fetch", "origin", base)
            base_sha = _g(self.repo, "rev-parse", f"refs/remotes/origin/{base}").stdout.strip()
            out = {
                "version": 1, "session": req["session"], "head_sha": req["head_sha"], "status": "conflict",
                "landed_sha": "", "pushed_ref": self._push_branch(req), "message": spec.get("message", "forced conflict"),
                "finished": landing.iso_utc_now(),
            }
            reason = spec.get("reason", "merge")
            if reason is not None:
                out.update(
                    reason=reason,
                    base_sha=base_sha,
                    from_sha="" if reason == "held" else req["fork_sha"],
                    refreshed=True,
                )
            if spec.get("poison"):
                _g(self.repo, "update-ref", f"refs/remotes/origin/{base}", req["head_sha"])
            self.results.append(out)
            return out
        out = super()._process(req)
        self.results.append(out)
        return out


with tempfile.TemporaryDirectory(prefix="htree_rf_") as td:
    td_p = Path(td)
    origin = td_p / "origin.git"
    _g(td_p, "init", "--quiet", "--bare", "-b", "v3.3", str(origin))
    seed = td_p / "seed"
    _g(td_p, "clone", "--quiet", str(origin), str(seed))
    (seed / "app.py").write_text("one\ntwo\nthree\n", encoding="utf-8")
    (seed / "notes.txt").write_text("n1\n", encoding="utf-8")
    (seed / "img.bin").write_bytes(b"\x00\x01ORIG")
    _g(seed, "add", "-A")
    _g(seed, "commit", "--quiet", "-m", "init", env=_LANDER_ID)
    _g(seed, "push", "--quiet", "origin", "HEAD:refs/heads/v3.3")
    dev = td_p / "dev"
    dev.mkdir()
    main_repo = dev / "v3"
    _g(td_p, "clone", "--quiet", "-b", "v3.3", str(origin), str(main_repo))

    def _rf_base_push(path: str, data, msg: str) -> str:
        """A hand push to v3.3 (the box's origin/v3.3 stays stale until the lander fetches)."""
        _g(seed, "fetch", "--quiet", "origin")
        _g(seed, "reset", "--quiet", "--hard", "origin/v3.3")
        target = seed / path
        if isinstance(data, bytes):
            target.write_bytes(data)
        else:
            target.write_text(data, encoding="utf-8")
        _g(seed, "add", "-A")
        _g(seed, "commit", "--quiet", "-m", msg, env=_LANDER_ID)
        _g(seed, "push", "--quiet", "origin", "HEAD:refs/heads/v3.3")
        return _g(seed, "rev-parse", "HEAD").stdout.strip()

    rf_bins = td_p / "bin"
    rf_bins.mkdir()
    agy_log = td_p / "agy.jsonl"
    rev_log = td_p / "rev.jsonl"
    (rf_bins / "codex").write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'rf-plan'}), flush=True)\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': 'Plan: do it.'}}), flush=True)\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 5, 'output_tokens': 5}}), flush=True)\n",
        encoding="utf-8",
    )
    (rf_bins / "agy").write_text(
        "#!/usr/bin/env python3\n"
        "import json, re, subprocess, sys\n"
        "from pathlib import Path\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        "req = prompt.split('User Request:')[-1]\n"
        "def emit(text, cid):\n"
        "    print(json.dumps({'event': 'init', 'init': {'conversation_id': cid}}), flush=True)\n"
        "    print(json.dumps({'event': 'step_update', 'step_update': {'step_type': 'agent_response', 'text_delta': text}}), flush=True)\n"
        "    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'conversation_id': cid}}), flush=True)\n"
        "if '--mode' in sys.argv:\n"
        "    emit('[FORWARD_TO_TREE]', 'rf-gate')\n"
        "    sys.exit(0)\n"
        f"with open({str(agy_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'prompt': prompt, 'cwd': str(Path.cwd())}) + '\\n')\n"
        "note = 'Note from the harness: this chat' in prompt\n"
        "if note and 'RESOLVE_FAIL' in req:\n"
        "    sys.exit(3)\n"
        "def resolve(path):\n"
        "    out, mode = [], 'keep'\n"
        "    for line in path.read_text(encoding='utf-8').split('\\n'):\n"
        "        if line.startswith('<<<<<<<'):\n"
        "            mode = 'ours'; continue\n"
        "        if line.startswith('|||||||'):\n"
        "            mode = 'base'; continue\n"
        "        if line.startswith('=======') and mode in ('ours', 'base'):\n"
        "            mode = 'theirs'; continue\n"
        "        if line.startswith('>>>>>>>'):\n"
        "            mode = 'keep'; continue\n"
        "        if mode != 'base':\n"
        "            out.append(line)\n"
        "    path.write_text('\\n'.join(out), encoding='utf-8')\n"
        "if note and 'NO_RESOLVE' not in req:\n"
        "    files = subprocess.run(['git', 'ls-files'], capture_output=True, text=True).stdout.split()\n"
        "    for f in files:\n"
        "        p = Path(f)\n"
        "        try:\n"
        "            text = p.read_text(encoding='utf-8')\n"
        "        except (OSError, UnicodeDecodeError):\n"
        "            continue\n"
        "        if '\\n<<<<<<<' in '\\n' + text:\n"
        "            resolve(p)\n"
        "def swap(old, new):\n"
        "    p = Path('app.py')\n"
        "    lines = p.read_text(encoding='utf-8').split('\\n')\n"
        "    p.write_text('\\n'.join(new if l == old else l for l in lines), encoding='utf-8')\n"
        "if not note:\n"
        "    if 'EDIT1' in req: swap('one', 'chat-one')\n"
        "    if 'EDIT2' in req: swap('two', 'chat-two')\n"
        "    if 'EDIT3' in req: swap('three', 'chat-three')\n"
        "    if 'SAME_NOTES' in req: Path('notes.txt').write_text('same\\n', encoding='utf-8')\n"
        "    if 'BIN' in req: Path('img.bin').write_bytes(b'\\x00\\x01CHAT')\n"
        "    for sw in re.finditer(r'SWAP=([\\w-]+):([\\w-]+)', req): swap(sw.group(1), sw.group(2))\n"
        "m = re.search(r'FEATURE=(\\w+)', req)\n"
        "if m:\n"
        "    Path(m.group(1) + '.txt').write_text(m.group(1) + '\\n', encoding='utf-8')\n"
        "emit('Executed.', 'rf-exec')\n",
        encoding="utf-8",
    )
    (rf_bins / "claude").write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        f"with open({str(rev_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'prompt': prompt}) + '\\n')\n"
        "rebuilt = 'Note from the harness: this chat' in prompt\n"
        "verdict = 'FAIL' if rebuilt and 'REBUILD_FAIL' in prompt.split('User Request:')[-1] else 'PASS'\n"
        "out = 'Reviewed.\\nHARNESS_REVIEW: ' + verdict\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': 'rf-rev'}), flush=True)\n"
        "print(json.dumps({'type': 'stream_event', 'event': {'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': out}}}), flush=True)\n"
        "print(json.dumps({'type': 'result', 'session_id': 'rf-rev', 'is_error': False, 'result': out}), flush=True)\n",
        encoding="utf-8",
    )
    for fake in rf_bins.iterdir():
        fake.chmod(0o755)

    rf_planner = StageConfig(name="Planner", provider="codex", model="gpt-6.3-astra", effort="xhigh", mode="plan", sandbox="read-only")
    rf_exec = StageConfig(name="Executor", provider="agy", model="gemini-4-neon-xhigh", effort="xhigh", mode="exec", sandbox="workspace-write")
    rf_review = StageConfig(name="Reviewer", provider="claude", model="opus", effort="max", mode="review", sandbox="workspace-write")
    rf_cfg = HarnessConfig(
        readonly_sandbox="off",
        workspace_dir=main_repo,
        state_dir=td_p / "state",
        worktree_isolation=True,
        land_mode="auto",
        land_wait_s=30.0,
        cli_commands={name: str(rf_bins / name) for name in ("codex", "agy", "claude")},
        pipelines={"rf-tree": [rf_planner, rf_exec, rf_review]},
    )
    rf_orch = HarnessOrchestrator(
        rf_cfg,
        AccountPool(rf_cfg.state_dir / "accounts.json", auth_root=rf_cfg.state_dir / "auth"),
        SessionStore(rf_cfg.sessions_state_path),
    )
    rf_wt_root = dev / ".hermes-worktrees"
    rf_lander = _RfLander(rf_cfg.land_queue_dir, main_repo, td_p / "land-tmp").start()
    rf_lander.bump = _rf_base_push

    def _rf_origin(path: str) -> str:
        return _g(origin, "show", f"v3.3:{path}").stdout

    def _rf_reqs(slug: str) -> list[dict]:
        return [req for req in rf_lander.seen if req.get("session") == slug]

    def _rf_results(slug: str) -> list[dict]:
        return [res for res in rf_lander.results if res.get("session") == slug]

    def _rf_logs(path: Path, needle: str) -> list[str]:
        if not path.is_file():
            return []
        rows = [json.loads(line)["prompt"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [row for row in rows if needle in row]

    def _rf_parents(sha: str) -> list[str]:
        return _g(main_repo, "rev-list", "--parents", "-n1", sha).stdout.split()[1:]

    def _rf_tip() -> str:
        return _g(origin, "rev-parse", "v3.3").stdout.strip()

    try:
        # A: a real conflict, rebuilt on exactly the lander's base, resolved in the same turn and landed.
        t1 = _rf_base_push("app.py", "one\nbase-two\nthree\n", "base: line 2")
        a_r, a_c, a_e = _iso_turn(rf_orch, "rf-tree", "rf-a", "FEATURE=ra EDIT2")
        a_reqs = _rf_reqs("rf-a")
        a_res = _rf_results("rf-a")
        check(
            "conflict -> rebuilt on origin/v3.3 -> resolved -> landed in the same turn",
            not a_e and "⚠ Conflict with v3.3" in a_c and "↻ Rebuilt hermes/rf-a on origin/v3.3" in a_c
            and "1 conflicted file(s): app.py" in a_c and "✓ Landed on v3.3" in a_c
            and a_c.index("⚠ Conflict with v3.3") < a_c.index("↻ Rebuilt") < a_c.index("✓ Landed on v3.3"),
            a_c[-1500:] + repr(a_e),
        )
        check(
            "the re-land is one commit on exactly the base the lander compared against (its base_sha)",
            len(a_reqs) == 2 and len(a_res) == 2 and a_res[0].get("reason") == "merge"
            and a_res[0].get("base_sha") == t1 and a_reqs[1]["fork_sha"] == t1 and _rf_parents(a_reqs[1]["head_sha"]) == [t1],
            repr([(r["fork_sha"][:7], r["head_sha"][:7]) for r in a_reqs]) + repr(a_res[:1]),
        )
        check(
            "both sides survive on v3.3 (base line 2 + the chat's line 2 + its new file), no markers",
            _rf_origin("app.py") == "one\nbase-two\nchat-two\nthree\n" and _rf_origin("ra.txt") == "ra\n",
            repr(_rf_origin("app.py")),
        )
        a_rec = rf_orch.sessions.get("rf-a")
        check(
            "the old head is kept as refs/hermes-prefork/<chat>/1 and the rebuild state is cleared on landing",
            _g(main_repo, "rev-parse", "refs/hermes-prefork/rf-a/1").stdout.strip() == a_reqs[0]["head_sha"]
            and a_rec.get("last_land_status") == "landed" and not a_rec.get("refork_tip") and not a_rec.get("refork_last")
            and not a_rec.get("land_reason") and not a_rec.get("land_base_sha"),
            repr({k: a_rec.get(k) for k in ("last_land_status", "refork_tip", "refork_last", "land_reason")}),
        )
        a_exec = _rf_logs(agy_log, "Files with conflict markers")
        a_rev = [row for row in _rf_logs(rev_log, "FEATURE=ra") if "Note from the harness: this chat" in row]
        a_snap = a_rev[0].split("relative to origin/v3.3")[0] if a_rev else ""
        check(
            "the resolve Executor is told which files conflict and the old head's commit SHA",
            len(a_exec) == 1 and "app.py" in a_exec[0] and "Do not commit, merge, rebase" in a_exec[0]
            and a_reqs[0]["head_sha"] in a_exec[0],
            f"{len(a_exec)}",
        )
        check(
            "the round's Reviewer sees the change relative to the new tip only (no base commit as the chat's)",
            len(a_rev) == 1 and "dropped or reverted" in a_rev[0] and "ra.txt" in a_snap and "app.py" in a_snap
            and "Commits since" not in a_snap and "base: line 2" not in a_snap,
            a_snap[-1500:],
        )

        # B: the Executor leaves the markers -> never lands; markers committed by a FAIL commit
        # still block a later turn (since the fork, not only vs HEAD); a turn that resolves lands.
        t2 = _rf_base_push("app.py", "one\nbase-two\nchat-two\nbase-three\n", "base: line 3")
        b_r, b_c, b_e = _iso_turn(rf_orch, "rf-tree", "rf-b", "FEATURE=rb EDIT3 NO_RESOLVE")
        b_reqs = _rf_reqs("rf-b")
        check(
            "unresolved markers after a rebuild force FAIL: pushed as a branch, v3.3 never gets markers",
            "↻ Rebuilt hermes/rf-b" in b_c and "conflict markers left in app.py" in b_c and "↳ Pushed branch hermes/rf-b" in b_c
            and len(b_reqs) == 2 and b_reqs[1]["verdict"] == "FAIL" and b_reqs[1]["fork_sha"] == t2
            and "<<<<<<<" not in _rf_origin("app.py") and _rf_tip() == t2,
            b_c[-1200:],
        )
        b2_r, b2_c, b2_e = _iso_turn(rf_orch, "rf-tree", "rf-b", "FEATURE=rb2 NO_RESOLVE")
        check(
            "markers an earlier FAIL commit kept still block a later turn that never touched the file",
            "conflict markers left in app.py" in b2_c and len(_rf_reqs("rf-b")) == 3
            and _rf_reqs("rf-b")[2]["verdict"] == "FAIL" and _rf_tip() == t2,
            b2_c[-800:],
        )
        b3_r, b3_c, b3_e = _iso_turn(rf_orch, "rf-tree", "rf-b", "FEATURE=rb3")
        check(
            "the next turn's Executor is told about the open markers, resolves them and the chat lands",
            "✓ Landed on v3.3" in b3_c and _rf_origin("app.py") == "one\nbase-two\nchat-two\nbase-three\nchat-three\n"
            and all(_rf_origin(f) == f[:-4] + "\n" for f in ("rb.txt", "rb2.txt", "rb3.txt"))
            and len(_rf_logs(agy_log, "FEATURE=rb3")) == 1 and "Files with conflict markers" in _rf_logs(agy_log, "FEATURE=rb3")[0],
            b3_c[-800:] + repr(_rf_origin("app.py")),
        )

        # C: the lander says 'merge' on a base that moved, but the merge onto it is clean ->
        # Reviewer only, then it lands.
        rf_lander.force["rf-c"] = [{"bump": ("c-base.txt", "c base\n", "base: c")}]
        c_r, c_c, c_e = _iso_turn(rf_orch, "rf-tree", "rf-c", "FEATURE=rc")
        c_reqs = _rf_reqs("rf-c")
        c_res = _rf_results("rf-c")
        tip_c = c_res[0].get("base_sha", "") if c_res else ""
        check(
            "a clean rebuild skips the Executor: only the Reviewer runs again, then it lands",
            "↻ Rebuilt hermes/rf-c" in c_c and ": no conflicts" in c_c and "✓ Landed on v3.3" in c_c
            and len(_rf_logs(agy_log, "FEATURE=rc")) == 1 and len(_rf_logs(rev_log, "FEATURE=rc")) == 2
            and len(c_reqs) == 2 and c_reqs[1]["fork_sha"] == tip_c and _rf_parents(c_reqs[1]["head_sha"]) == [tip_c]
            and _rf_origin("rc.txt") == "rc\n" and _rf_origin("c-base.txt") == "c base\n",
            c_c[-800:],
        )

        # D: everything the chat changed is already on the lander's base -> nothing to land.
        rf_lander.force["rf-d"] = [{"bump": ("notes.txt", "same\n", "base: notes")}]
        d_r, d_c, d_e = _iso_turn(rf_orch, "rf-tree", "rf-d", "SAME_NOTES")
        d_rec = rf_orch.sessions.get("rf-d")
        d_wt = rf_wt_root / "rf-d"
        t4 = _rf_tip()
        check(
            "a rebuild that changes nothing on the lander's base: already on v3.3, no second request",
            "✓ Nothing left to land" in d_c and "already on v3.3" in d_c
            and len(_rf_reqs("rf-d")) == 1 and d_rec.get("last_land_status") == "landed" and d_rec.get("landed_sha") == t4
            and _g(d_wt, "rev-parse", "HEAD").stdout.strip() == t4 and not _g(d_wt, "status", "--porcelain").stdout.strip(),
            d_c[-600:] + repr({k: d_rec.get(k) for k in ("last_land_status", "landed_sha")}),
        )

        # E: refork_rounds = 0 keeps the old behaviour; the next turn (re-enabled) rebuilds first.
        t5 = _rf_base_push("app.py", "base-one\nbase-two\nchat-two\nbase-three\nchat-three\n", "base: line 1")
        rf_cfg.refork_rounds = 0
        try:
            e_r, e_c, e_e = _iso_turn(rf_orch, "rf-tree", "rf-e", "FEATURE=re EDIT1")
        finally:
            rf_cfg.refork_rounds = 2
        check(
            "refork_rounds 0: a conflict is only pushed as a branch (no rebuild)",
            "⚠ Conflict with v3.3" in e_c and "Rebuilt" not in e_c and len(_rf_reqs("rf-e")) == 1
            and rf_orch.sessions.get("rf-e").get("last_land_status") == "conflict",
            e_c[-600:],
        )
        e2_r, e2_c, e2_e = _iso_turn(rf_orch, "rf-tree", "rf-e", "FEATURE=re2")
        e_reqs = _rf_reqs("rf-e")
        check(
            "a conflict left from an earlier turn is rebuilt before the next turn's stages, which resolve and land it",
            "↻ Rebuilt hermes/rf-e on origin/v3.3" in (e2_r + e2_c) and "✓ Landed on v3.3" in e2_c
            and len(e_reqs) == 2 and e_reqs[1]["fork_sha"] == t5 and _rf_parents(e_reqs[1]["head_sha"]) == [t5]
            and _rf_origin("app.py").startswith("base-one\nchat-one\n") and _rf_origin("re2.txt") == "re2\n",
            e2_c[-800:] + repr(_rf_origin("app.py")),
        )

        # F: the resolve Executor fails -> back to the rebuilt state, nothing committed; next turn lands.
        _rf_base_push("app.py", _rf_origin("app.py").replace("chat-two", "base-f-two"), "base: the chat-two line")
        f_r, f_c, f_e = _iso_turn(rf_orch, "rf-tree", "rf-f", "FEATURE=rf1 SWAP=chat-two:f-two RESOLVE_FAIL")
        f_wt = rf_wt_root / "rf-f"
        check(
            "a failed resolve round leaves the rebuilt (uncommitted) work in place and commits nothing",
            "✗ Resolving the rebuild conflicts failed" in f_c and "rebuilt work stays uncommitted" in f_c
            and len(_rf_reqs("rf-f")) == 1 and rf_orch.sessions.get("rf-f").get("refork_tip")
            and "<<<<<<<" in (f_wt / "app.py").read_text(encoding="utf-8"),
            f_c[-900:],
        )
        f2_r, f2_c, f2_e = _iso_turn(rf_orch, "rf-tree", "rf-f", "FEATURE=rf2")
        check(
            "the next turn finishes the rebuild and lands it",
            "✓ Landed on v3.3" in f2_c and "<<<<<<<" not in _rf_origin("app.py") and _rf_origin("rf2.txt") == "rf2\n"
            and _rf_origin("rf1.txt") == "rf1\n",
            f2_c[-800:],
        )

        # G: a binary conflict: the base's version stays, the Executor is told the old head's SHA.
        _rf_base_push("img.bin", b"\x00\x01BASE", "base: image")
        g_r, g_c, g_e = _iso_turn(rf_orch, "rf-tree", "rf-g", "FEATURE=rg BIN")
        g_exec = [row for row in _rf_logs(agy_log, "img.bin") if "Note from the harness: this chat" in row]
        g_head = _rf_reqs("rf-g")[0]["head_sha"] if _rf_reqs("rf-g") else "?"
        check(
            "binary conflict: base version kept, Executor told `git show <old head SHA>:img.bin`, then lands",
            "↻ Rebuilt hermes/rf-g" in g_c and "✓ Landed on v3.3" in g_c
            and _g(origin, "cat-file", "-p", "v3.3:img.bin").stdout == "\x00\x01BASE" and _rf_origin("rg.txt") == "rg\n"
            and len(g_exec) == 1 and f"git show {g_head}:img.bin" in g_exec[0],
            g_c[-800:],
        )

        # H: right after the conflict answer an agent points the shared repo's origin/v3.3 at the
        # chat's own head: never 'already landed'; rebuilt on the lander's base, landed for real.
        rf_lander.force["rf-h"] = [{"bump": ("h-base.txt", "h base\n", "base: h"), "poison": True}]
        h_r, h_c, h_e = _iso_turn(rf_orch, "rf-tree", "rf-h", "FEATURE=rh")
        h_res = _rf_results("rf-h")
        h_rec = rf_orch.sessions.get("rf-h")
        check(
            "an agent-written origin/v3.3 (the chat's head) is ignored: rebuilt on the lander's base and landed",
            "Nothing left to land" not in h_c and "↻ Rebuilt hermes/rf-h" in h_c and "✓ Landed on v3.3" in h_c
            and len(_rf_reqs("rf-h")) == 2 and _rf_reqs("rf-h")[1]["fork_sha"] == h_res[0].get("base_sha")
            and _rf_origin("rh.txt") == "rh\n" and h_rec.get("last_land_status") == "landed",
            h_c[-800:],
        )
        _g(main_repo, "fetch", "origin", "v3.3")

        # I/J/K: only a content conflict is rebuilt: a rejected push, a hold and an older lander's
        # answer (no reason) are not.
        rf_lander.force["rf-i"] = [{"reason": "push", "bump": ("i-base.txt", "i\n", "base: i"), "message": "push to v3.3 failed twice (protected)"}]
        i_r, i_c, i_e = _iso_turn(rf_orch, "rf-tree", "rf-i", "FEATURE=ri")
        rf_lander.force["rf-j"] = [{"reason": "held", "message": "it contains v3.3 up to 1234567, newer than 89abcde; pushed hermes/rf-j (redo the work in a new chat, or land the branch by hand)"}]
        j_r, j_c, j_e = _iso_turn(rf_orch, "rf-tree", "rf-j", "FEATURE=rj")
        rf_lander.force["rf-k"] = [{"reason": None, "bump": ("k-base.txt", "k\n", "base: k")}]
        k_r, k_c, k_e = _iso_turn(rf_orch, "rf-tree", "rf-k", "FEATURE=rk")
        check(
            "a rejected push is not rebuilt: the push failure is named, the branch stays pushed",
            "⚠ Not rebuilding hermes/rf-i: the lander could not push to v3.3: push to v3.3 failed twice (protected)" in i_c
            and "Rebuilt" not in i_c and len(_rf_reqs("rf-i")) == 1
            and rf_orch.sessions.get("rf-i").get("last_land_status") == "conflict",
            i_c[-600:],
        )
        check(
            "a held branch is not rebuilt (the hold stands: redo in a new chat)",
            "⚠ Not rebuilding hermes/rf-j: the lander held it" in j_c and "Rebuilt" not in j_c and len(_rf_reqs("rf-j")) == 1,
            j_c[-600:],
        )
        check(
            "an older lander's conflict (no reason) is not rebuilt: the branch stays pushed as before",
            "⚠ Conflict with v3.3" in k_c and "Rebuilt" not in (k_c + k_r) and "Not rebuilding" not in k_c
            and len(_rf_reqs("rf-k")) == 1 and rf_orch.sessions.get("rf-k").get("last_land_status") == "conflict",
            k_c[-600:],
        )

        # L: the base keeps moving: exactly refork_rounds rebuilds, then it says so; the next
        # turn rebuilds again before its stages and lands.
        rf_lander.force["rf-l"] = [
            {"bump": (f"l{n}-base.txt", f"l{n}\n", f"base: l{n}")} for n in range(3)
        ]
        l_r, l_c, l_e = _iso_turn(rf_orch, "rf-tree", "rf-l", "FEATURE=rl")
        l_reqs = _rf_reqs("rf-l")
        check(
            "two rounds that conflict again: exactly 2 rebuilds, then 'still conflicting', nothing landed",
            l_c.count("↻ Rebuilt hermes/rf-l") == 2 and "Still conflicting with v3.3 after 2 rebuild(s)" in l_c
            and len(l_reqs) == 3 and _rf_origin("rl.txt") == "",
            l_c[-1200:],
        )
        l2_r, l2_c, l2_e = _iso_turn(rf_orch, "rf-tree", "rf-l", "FEATURE=rl2")
        check(
            "... and the next message rebuilds it on the newest base and lands it",
            "↻ Rebuilt hermes/rf-l" in (l2_r + l2_c) and "✓ Landed on v3.3" in l2_c
            and _rf_origin("rl.txt") == "rl\n" and _rf_origin("rl2.txt") == "rl2\n" and _rf_origin("l2-base.txt") == "l2\n",
            l2_c[-800:],
        )

        # M: the round's Reviewer FAILs the rebuilt work -> committed with FAIL, never landed.
        rf_lander.force["rf-m"] = [{"bump": ("m-base.txt", "m\n", "base: m")}]
        m_r, m_c, m_e = _iso_turn(rf_orch, "rf-tree", "rf-m", "FEATURE=rm REBUILD_FAIL")
        m_reqs = _rf_reqs("rf-m")
        check(
            "a Reviewer FAIL on the rebuilt branch: pushed as a branch, not landed",
            "↻ Rebuilt hermes/rf-m" in m_c and len(m_reqs) == 2 and m_reqs[1]["verdict"] == "FAIL"
            and _rf_origin("rm.txt") == "" and rf_orch.sessions.get("rf-m").get("last_land_status") == "branch_pushed",
            m_c[-800:],
        )

        # N: the harness tests fail only on the rebuilt tree (both sides' files together).
        rf_cfg.test_commands = [
            "python3 -c \"import os, sys; sys.exit(1 if os.path.exists('n-base.txt') and os.path.exists('rn.txt') else 0)\""
        ]
        rf_lander.force["rf-n"] = [{"bump": ("n-base.txt", "n\n", "base: n")}]
        try:
            n_r, n_c, n_e = _iso_turn(rf_orch, "rf-tree", "rf-n", "FEATURE=rn")
        finally:
            rf_cfg.test_commands = []
        n_reqs = _rf_reqs("rf-n")
        check(
            "the harness test gate fails on the rebuilt tree: the commit is FAIL, nothing lands",
            "↻ Rebuilt hermes/rf-n" in n_c and "test gate failed" in n_c and len(n_reqs) == 2
            and n_reqs[0]["verdict"] == "PASS" and n_reqs[1]["verdict"] == "FAIL" and _rf_origin("rn.txt") == "",
            n_c[-900:],
        )

        # O: the conflict answer comes after the turn stopped waiting: the next turn picks it up,
        # rebuilds before its stages and lands both turns' work.
        _rf_base_push("app.py", _rf_origin("app.py").replace("base-three", "base-o-three"), "base: line 4")
        rf_cfg.land_wait_s = 1.0
        rf_lander.delay_for["rf-o"] = 4.0
        try:
            o_r, o_c, o_e = _iso_turn(rf_orch, "rf-tree", "rf-o", "FEATURE=ro SWAP=base-three:o-three")
        finally:
            rf_cfg.land_wait_s = 30.0
        deadline = time.time() + 20
        while time.time() < deadline and not _rf_results("rf-o"):
            time.sleep(0.2)
        o2_r, o2_c, o2_e = _iso_turn(rf_orch, "rf-tree", "rf-o", "FEATURE=ro2")
        check(
            "a late conflict answer: the next turn rebuilds before its stages, resolves and lands",
            "Landing queued" in o_c and "Rebuilt" not in o_c and _rf_results("rf-o")[0].get("reason") == "merge"
            and "↻ Rebuilt hermes/rf-o" in (o2_r + o2_c) and "✓ Landed on v3.3" in o2_c
            and _rf_origin("ro.txt") == "ro\n" and _rf_origin("ro2.txt") == "ro2\n" and "<<<<<<<" not in _rf_origin("app.py"),
            o_c[-400:] + " || " + o2_c[-800:],
        )
        _g(main_repo, "fetch", "origin", "v3.3")
    finally:
        rf_lander.close()


# ---------------------------------------------------------------- Report

failed = [r for r in results if not r[1]]
for name, ok, detail in results:
    if not ok:
        print(f"FAIL  {name}  {detail}")
print(f"\n{len(results) - len(failed)}/{len(results)} harness-tree checks passed.")
sys.exit(1 if failed else 0)
