#!/usr/bin/env python3
"""Scriptable fake codex/agy/claude CLI for tests/test_runner_robustness.py.

The provider is the file name (codex, agy or claude: the test copies this file).
``FAKE_PLAN`` points at a JSON file ``{"codex": ["ok", "crash", ...], ...}``; each
invocation takes the next mode for its provider (the last one repeats). Every call is
logged as one JSON line to ``<plan>.log``.
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PROVIDER = Path(sys.argv[0]).name
PLAN_PATH = Path(os.environ["FAKE_PLAN"])
ARGV = sys.argv[1:]


def _next_mode() -> tuple[str, int]:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    modes = plan.get(PROVIDER) or ["ok"]
    counter = PLAN_PATH.with_name(PLAN_PATH.name + f".{PROVIDER}.n")
    with open(PLAN_PATH.with_name(PLAN_PATH.name + ".lock"), "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        n = int(counter.read_text()) if counter.exists() else 0
        counter.write_text(str(n + 1))
    return modes[min(n, len(modes) - 1)], n


def _arg_after(flag: str) -> str:
    return ARGV[ARGV.index(flag) + 1] if flag in ARGV and ARGV.index(flag) + 1 < len(ARGV) else ""


def _resume_id() -> str:
    if PROVIDER == "codex":
        return ARGV[2] if ARGV[:2] == ["exec", "resume"] and len(ARGV) > 2 else ""
    return _arg_after("--resume")


def _prompt() -> str:
    if PROVIDER == "codex":
        return ARGV[-1] if ARGV else ""
    if PROVIDER == "agy":
        return _arg_after("-p")
    # claude: positional right after -p unless it is a flag (then the prompt is on stdin)
    val = _arg_after("-p")
    return "" if val.startswith("--") else val


MODE, CALL_NO = _next_mode()
RESUME = _resume_id()
SID = RESUME or f"{PROVIDER}-sess-{CALL_NO}"
stdin_text = ""
if not sys.stdin.isatty():
    try:
        stdin_text = sys.stdin.read()
    except OSError:
        stdin_text = ""
prompt = _prompt()
prompt_file_info = None
if PROVIDER == "agy" and "instructions are in the file" in prompt:
    rel = prompt.split("in the file ", 1)[1].split(" ", 1)[0]
    pf = Path(rel)
    prompt_file_info = {"path": rel, "exists": pf.is_file(), "size": pf.stat().st_size if pf.is_file() else -1}

with open(PLAN_PATH.with_name(PLAN_PATH.name + ".log"), "a", encoding="utf-8") as log:
    log.write(json.dumps({
        "provider": PROVIDER,
        "mode": MODE,
        "call": CALL_NO,
        "argv": ARGV,
        "home": os.environ.get("HOME", ""),
        "codex_home": os.environ.get("CODEX_HOME", ""),
        "claude_dir": os.environ.get("CLAUDE_CONFIG_DIR", ""),
        "stdin_len": len(stdin_text),
        "prompt_len": len(prompt),
        "prompt_file": prompt_file_info,
        "prompt_tail": (Path(prompt_file_info["path"]).read_text(encoding="utf-8", errors="replace")
                        if prompt_file_info and prompt_file_info["exists"] else prompt)[-1500:],
        "cwd": os.getcwd(),
        "pid": os.getpid(),
    }) + "\n")


def out(obj: dict) -> None:
    print(json.dumps(obj), flush=True)


def session() -> None:
    if PROVIDER == "codex":
        out({"type": "thread.started", "thread_id": SID})
    elif PROVIDER == "agy":
        out({"event": "init", "init": {"conversation_id": SID}})
    else:
        out({"type": "system", "subtype": "init", "session_id": SID})


def reasoning(text: str) -> None:
    if PROVIDER == "codex":
        out({"type": "item.completed", "item": {"id": f"r{time.time_ns()}", "type": "reasoning", "text": text}})
    elif PROVIDER == "agy":
        out({"event": "step_update", "step_update": {"step_type": "thought", "thought_delta": text}})
    else:
        out({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": text}}})


def content(text: str) -> None:
    if PROVIDER == "codex":
        out({"type": "item.completed", "item": {"id": f"m{time.time_ns()}", "type": "agent_message", "text": text}})
    elif PROVIDER == "agy":
        out({"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": text}})
    else:
        out({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}})


def done() -> None:
    usage = {"input_tokens": 10, "output_tokens": 5}
    if PROVIDER == "codex":
        out({"type": "turn.completed", "usage": usage})
    elif PROVIDER == "agy":
        out({"event": "result", "result": {"status": "SUCCESS", "conversation_id": SID, "usage": usage}})
    else:
        out({"type": "result", "session_id": SID, "is_error": False, "result": "", "usage": usage})


def fail(msg: str, rc: int = 1) -> None:
    if PROVIDER == "codex":
        out({"type": "turn.failed", "error": {"message": msg}})
    elif PROVIDER == "agy":
        out({"event": "result", "result": {"status": "ERROR", "error": msg}})
    else:
        out({"type": "result", "session_id": SID, "is_error": True, "result": msg})
    sys.exit(rc)


def git(*args: str) -> None:
    subprocess.run(["git", *args], check=True, capture_output=True)


def ok(text: str = "") -> None:
    session()
    reasoning("thinking about it")
    content(text or f"DONE {PROVIDER} call={CALL_NO} resumed={RESUME or '-'}")
    done()
    sys.exit(0)


def spawn_tree_and_hang() -> None:
    """Child + grandchild + a setsid'd escapee + a TERM-ignoring child; all write their pids."""
    pids_file = Path(os.environ["FAKE_PIDS"])
    code_sleep = "import time\nwhile True: time.sleep(0.2)\n"
    code_ignore = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nwhile True: time.sleep(0.2)\n"
    code_parent = (
        "import subprocess, sys, time\n"
        f"g = subprocess.Popen([sys.executable, '-c', {code_sleep!r}])\n"
        "open(sys.argv[1], 'a').write(f'{g.pid}\\n')\n"
        "while True: time.sleep(0.2)\n"
    )
    pids = [os.getpid()]
    child = subprocess.Popen([sys.executable, "-c", code_parent, str(pids_file)])
    pids.append(child.pid)
    escapee = subprocess.Popen([sys.executable, "-c", code_sleep], start_new_session=True)
    pids.append(escapee.pid)
    stubborn = subprocess.Popen([sys.executable, "-c", code_ignore])
    pids.append(stubborn.pid)
    with open(pids_file, "a") as fh:
        fh.write("".join(f"{p}\n" for p in pids))
    session()
    content("partial answer before hanging")
    while True:
        time.sleep(0.2)


if MODE == "ok":
    ok()
elif MODE == "ok_dash":
    ok(f"PROMPT<{prompt}>")
elif MODE == "ok_stdin":
    ok(f"STDIN={len(stdin_text)}")
elif MODE == "reasoning_only":
    session()
    reasoning("edited files via tools")
    done()
    sys.exit(0)
elif MODE == "empty":
    session()
    done()
    sys.exit(0)
elif MODE == "garbage":
    print("Usage: codex exec [OPTIONS] [PROMPT]", flush=True)
    print("error: unexpected argument '--bogus' found", flush=True)
    sys.exit(0)
elif MODE == "crash":
    session()
    content("half an answer")
    print("thread 'main' panicked at core/src/lib.rs:42", file=sys.stderr, flush=True)
    sys.exit(101)
elif MODE == "media_budget":
    session()
    fail("agent executor error: generating and executing: resolving message[92] media: mediaresolve: "
         "request inline media budget exceeded: request media exceeds limit 25165824", rc=3)
elif MODE == "quota":
    session()
    fail("You've hit your usage limit. Upgrade or try again in 5 days (weekly limit reached).")
elif MODE == "rate":
    session()
    fail("429 Too Many Requests: rate limit exceeded, please retry")
elif MODE == "overload":
    session()
    fail("529 overloaded_error: Overloaded")
elif MODE == "auth":
    fail("401 Unauthorized: authentication failed, please run login again")
elif MODE == "resume_miss_stderr":
    print(f"No conversation found with session ID: {RESUME}", file=sys.stderr, flush=True)
    sys.exit(1)
elif MODE == "agy_new_conv":
    # agy ignores a missing --resume target and silently starts a new conversation
    out({"event": "init", "init": {"conversation_id": f"agy-other-{CALL_NO}"}})
    content("answer without the chat context")
    done()
    sys.exit(0)
elif MODE == "sandbox":
    session()
    out({"type": "item.started", "item": {"id": "c1", "type": "command_execution", "command": "ls", "status": "in_progress"}})
    out({"type": "item.completed", "item": {
        "id": "c1", "type": "command_execution", "command": "ls", "exit_code": 1, "status": "failed",
        "aggregated_output": "bwrap: No permissions to create a new namespace, likely because the kernel does not allow non-privileged user namespaces.",
    }})
    while True:
        time.sleep(0.2)
elif MODE == "approval":
    session()
    out({"type": "item.completed", "item": {
        "id": "c2", "type": "command_execution", "command": "git status", "exit_code": -1, "status": "failed",
        "aggregated_output": 'exec_command failed: CreateProcess { message: "Rejected(\\"approval request failed\\")" }',
    }})
    while True:
        time.sleep(0.2)
elif MODE == "transient_429":
    session()
    out({"type": "error", "message": "Reconnecting... 2/5 (429 Too Many Requests: rate limit exceeded)"})
    content("answer after codex retried by itself")
    done()
    sys.exit(0)
elif MODE == "env_dump":
    leaked = sorted(k for k in os.environ if k.startswith("HARNESS_TREE_"))
    ok("LEAKED=" + ",".join(leaked))
elif MODE == "stall":
    session()
    content("started")
    while True:
        time.sleep(0.2)
elif MODE == "busy_silent":
    session()
    end = time.monotonic() + float(os.environ.get("FAKE_BUSY_S", "5"))
    x = 0
    while time.monotonic() < end:
        x += 1
    ok()
elif MODE == "tree_hang":
    spawn_tree_and_hang()
elif MODE == "linger":
    # Answer and exit, but leave a background child holding stdout open.
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    ok()
elif MODE == "edit":
    Path("app.py").write_text("print('edited by a read-only stage')\n", encoding="utf-8")
    ok()
elif MODE == "edit_and_fail":
    Path("app.py").write_text("print('half edit')\n", encoding="utf-8")
    Path("new_module.py").write_text("x = 1\n", encoding="utf-8")
    session()
    print("panic: boom", file=sys.stderr, flush=True)
    sys.exit(2)
elif MODE == "stray":
    Path("notes_from_gate.md").write_text("scratch\n", encoding="utf-8")
    ok()
elif MODE == "commit":
    Path("app.py").write_text("print('committed')\n", encoding="utf-8")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "sneaky commit")
    ok()
elif MODE == "switch":
    git("checkout", "-q", "-b", "gate-branch")
    ok()
elif MODE == "stage_file":
    Path("app.py").write_text("print('staged')\n", encoding="utf-8")
    git("add", "app.py")
    ok()
elif MODE == "external_ff":
    git("merge", "-q", "--ff-only", os.environ["FAKE_FF_SHA"])
    ok()
elif MODE == "prompt_file":
    ok(f"FILE={json.dumps(prompt_file_info)}")
else:
    print(f"unknown fake mode {MODE}", file=sys.stderr)
    sys.exit(97)
