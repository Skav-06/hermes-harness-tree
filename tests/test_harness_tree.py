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
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness_tree.accounts import AccountPool  # noqa: E402
from harness_tree.config import HarnessConfig, StageConfig, load_config  # noqa: E402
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
check("config.example.yaml loads cleanly with 3-stage harness-tree and 6 single models",
      "harness-tree" in ex_cfg.pipelines
      and len(ex_cfg.pipelines["harness-tree"]) == 3
      and len(ex_cfg.single_models) >= 6,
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
        check("/v1/models lists harness-tree and native single models",
              {"harness-tree", "codex-plan", "agy-neon-xhigh", "claude-opus", "claude-fable"}.issubset(mod_ids),
              str(sorted(mod_ids)))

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
                "CLI auth error emits exactly one [Harness Error] without duplicate lines",
                ae_content.count("[Harness Error]") == 1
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


# ---------------------------------------------------------------- Report

failed = [r for r in results if not r[1]]
for name, ok, detail in results:
    if not ok:
        print(f"FAIL  {name}  {detail}")
print(f"\n{len(results) - len(failed)}/{len(results)} harness-tree checks passed.")
sys.exit(1 if failed else 0)
