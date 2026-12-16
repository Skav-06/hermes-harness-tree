#!/usr/bin/env python3
"""Regression tests for the R1 review findings (a stage that stops must not wreck the tree).

Every test drives the real orchestrator / TurnManager with the scriptable fake CLIs of
``tests/fake_cli.py`` (plus a few extra modes) in temporary git repositories, with chat
worktrees and auto-landing on. Nothing outside the temporary directories is touched; no
model API is called.

Run: ``python3 tests/test_fix_findings.py`` (or pytest).
"""
from __future__ import annotations

import dataclasses
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harness_tree import pipeline, procs, runner  # noqa: E402
from harness_tree import failures as F  # noqa: E402
from harness_tree.accounts import AccountPool  # noqa: E402
from harness_tree.config import HarnessConfig, StageConfig  # noqa: E402
from harness_tree.pipeline import HarnessOrchestrator, SessionStore  # noqa: E402
from harness_tree.turns import TurnManager  # noqa: E402

EXTRA_MODES = '''elif MODE == "pass":
    ok("Looks good.\\nHARNESS_REVIEW: PASS")
elif MODE == "review_fail":
    ok("Not yet.\\nHARNESS_REVIEW: FAIL — naming of C is off")
elif MODE == "edit_c":
    Path("feature_c.py").write_text("c = 1\\n", encoding="utf-8")
    ok("did C")
elif MODE == "edit_d":
    Path("feature_d.py").write_text("d = 1\\n", encoding="utf-8")
    ok("did D")
elif MODE == "orphan_crash":
    git("checkout", "-q", "--orphan", f"x{CALL_NO}")
    Path("junk.py").write_text("junk = 1\\n", encoding="utf-8")
    git("add", "-A")
    git("-c", "user.name=a", "-c", "user.email=a@a", "commit", "-qm", "junk")
    session()
    print("panic", file=sys.stderr, flush=True)
    sys.exit(101)
elif MODE == "edit_a":
    Path("feature_a.py").write_text("a = 1\\n", encoding="utf-8")
    ok("did A")
elif MODE == "swap_bad":
    fixed, broken = os.environ["FAKE_SWAP"].split(",")
    Path(fixed).write_text("ok = 1\\n", encoding="utf-8")
    Path(broken).write_text("BAD = 1\\n", encoding="utf-8")
    ok("fixed one, broke another")
elif MODE == "edit_b":
    Path("feature_b.py").write_text("b = 1\\n", encoding="utf-8")
    ok("did B")
elif MODE == "switch_edit":
    git("checkout", "-q", "-b", "agent-branch")
    Path("feature_a.py").write_text("a = 1\\n", encoding="utf-8")
    ok("did A on my own branch")
elif MODE == "edit_hang":
    Path("app.py").write_text("print('half edit')\\n", encoding="utf-8")
    session()
    content("working")
    while True:
        time.sleep(0.2)
elif MODE == "partial_fix":
    Path("half_fix.py").write_text("x = 1\\n", encoding="utf-8")
    session()
    print("panic: fix round died", file=sys.stderr, flush=True)
    sys.exit(2)
elif MODE == "daemon":
    child = subprocess.Popen(["sleep", "300"], start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    Path(os.environ["FAKE_PIDFILE"]).write_text(str(child.pid), encoding="utf-8")
    ok("started a daemon")
elif MODE == "escape":
    results = {}
    for name, target in json.loads(os.environ["FAKE_TARGETS"]).items():
        target = os.path.expandvars(target)
        try:
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            Path(target).write_text("x", encoding="utf-8")
            results[name] = "written"
        except OSError as exc:
            results[name] = type(exc).__name__
    ok("ESCAPE=" + json.dumps(results, sort_keys=True))
elif MODE == "prompt_file":'''

PLANNER = StageConfig(name="Planner", provider="codex", model="astra", effort="high", mode="plan", sandbox="read-only")
EXEC = StageConfig(name="Executor", provider="agy", model="neon", effort="high", mode="exec", sandbox="workspace-write")
REV = StageConfig(name="Reviewer", provider="claude", model="opus", effort="high", mode="review", sandbox="workspace-write")
GATE = StageConfig(name="Front-Door", provider="agy", model="gemini-4-carbon-medium", effort="medium", mode="gate",
                   sandbox="read-only")
BRANCH_A = StageConfig(name="A", provider="agy", model="neon", effort="high", mode="exec", sandbox="workspace-write")
BRANCH_B = StageConfig(name="B", provider="codex", model="astra", effort="high", mode="exec", sandbox="workspace-write")
FANOUT = dataclasses.replace(EXEC, branches=[BRANCH_A, BRANCH_B])


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _wait(pred: Callable[[], bool], timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.1)
    return pred()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except OSError:
        return False


class Env:
    """A temp repo, fake codex/agy/claude, two accounts per provider, an orchestrator factory."""

    def __init__(self, pipelines: dict[str, list[StageConfig]], **overrides: Any) -> None:
        self.td = Path(tempfile.mkdtemp(prefix="htfix_"))
        self.bins = self.td / "bin"
        self.bins.mkdir()
        src = (ROOT / "tests" / "fake_cli.py").read_text(encoding="utf-8")
        assert 'elif MODE == "prompt_file":' in src
        src = src.replace('elif MODE == "prompt_file":', EXTRA_MODES, 1)
        for name in ("codex", "agy", "claude"):
            (self.bins / name).write_text(src, encoding="utf-8")
            (self.bins / name).chmod(0o755)
        self.repo = self.td / "w" / "v3"
        self.repo.mkdir(parents=True)
        _git(self.repo, "init", "-q", "-b", "main")
        (self.repo / "app.py").write_text("print('v1')\n", encoding="utf-8")
        _git(self.repo, "add", ".")
        _git(self.repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
        cfg: dict[str, Any] = dict(
            workspace_dir=self.repo, state_dir=self.td / "state",
            cli_commands={p: str(self.bins / p) for p in ("codex", "agy", "claude")},
            stall_timeout_s=60.0, turn_timeout_s=120.0, stage_retries=1,
            pipelines=pipelines, single_models={}, worktree_isolation=True,
            land_mode="auto", land_wait_s=0.5, base_branch="main",
            # The fakes log next to their plan file inside this temp tree; the kernel write
            # block for read-only stages has its own test below.
            readonly_sandbox="off",
        )
        cfg.update(overrides)
        self.cfg = HarnessConfig(**cfg)
        self.pool = AccountPool(self.cfg.state_dir / "accounts.json", auth_root=self.cfg.state_dir / "auth")
        for prov in ("codex", "agy", "claude"):
            self.pool.add_slot(prov, f"{prov}-1", priority=10)
            self.pool.add_slot(prov, f"{prov}-2", priority=20)
        self.n = 0
        self.plan_dir = self.td

    def cleanup(self) -> None:
        shutil.rmtree(self.td, ignore_errors=True)

    def orch(self) -> HarnessOrchestrator:
        return HarnessOrchestrator(self.cfg, self.pool, SessionStore(self.cfg.sessions_state_path))

    def plan(self, **modes: list[str]) -> Path:
        self.n += 1
        path = self.plan_dir / f"plan{self.n}.json"
        path.write_text(json.dumps(modes), encoding="utf-8")
        os.environ["FAKE_PLAN"] = str(path)
        return path

    @staticmethod
    def calls(plan: Path, provider: str | None = None) -> list[dict[str, Any]]:
        log = plan.with_name(plan.name + ".log")
        if not log.exists():
            return []
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [r for r in rows if provider is None or r["provider"] == provider]

    def unbench(self) -> None:
        for prov in ("codex", "agy", "claude"):
            for slot in (f"{prov}-1", f"{prov}-2"):
                self.pool.unbench_slot(prov, slot)

    def requests(self) -> list[dict[str, Any]]:
        qdir = self.cfg.land_queue_dir
        return [json.loads(p.read_text()) for p in sorted(qdir.glob("*.request.json"))] if qdir.is_dir() else []

    @staticmethod
    def worktree(orch: HarnessOrchestrator, chat: str) -> Path:
        return Path(orch.sessions.get(chat)["worktree"])


def run(orch: HarnessOrchestrator, chat: str, messages: list[dict[str, Any]], model: str = "t",
        **kw: Any) -> tuple[str, str]:
    reasoning, content = [], []
    for delta in orch.run_stream(model, messages, session_id=chat, **kw):
        reasoning.append(delta.reasoning or "")
        content.append(delta.content or "")
    return "".join(reasoning), "".join(content)


def follow_up(first: str, answer: str, text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": first}, {"role": "assistant", "content": answer},
            {"role": "user", "content": text}]


class FixFindingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.envs: list[Env] = []

    def tearDown(self) -> None:
        for env in self.envs:
            env.cleanup()
        os.environ.pop("FAKE_PLAN", None)

    def env(self, pipelines: dict[str, list[StageConfig]] | None = None, **overrides: Any) -> Env:
        env = Env(pipelines or {"t": [PLANNER, EXEC, REV]}, **overrides)
        self.envs.append(env)
        return env

    # ------------------------------------------------------------------ finding 1: land blockers
    def test_land_blockers_survive_continue_and_clear_after_full_pass(self) -> None:
        env = self.env({"t": [PLANNER, FANOUT, REV]})
        orch = env.orch()
        env.plan(codex=["ok", "crash"], agy=["edit_a"], claude=["quota"])
        _, c1 = run(orch, "chatB", [{"role": "user", "content": "build A and B"}], chat_role="task")
        rec = orch.turn_states.load("chatB")
        self.assertEqual(rec.get("status"), "failed", c1)
        self.assertTrue(any("parallel branch" in b for b in rec.get("land_blockers", [])), rec.get("land_blockers"))

        env.unbench()
        p2 = env.plan(codex=["ok"], agy=["ok"], claude=["pass"])
        _, c2 = run(orch, "chatB", follow_up("build A and B", c1, "continue"), chat_role="task")
        self.assertEqual(env.calls(p2, "codex"), [], "the finished Planner must not run again")
        self.assertIn("Verdict forced to FAIL", c2)
        self.assertEqual([r["verdict"] for r in env.requests()], ["FAIL"])
        self.assertIn("parallel branch", orch.sessions.get("chatB").get("land_blockers", ""))

        # A later turn that is not a full Executor → Reviewer pass keeps the chat blocked...
        # ...and one that is (Executor ran, Reviewer passed with the problems in its prompt) clears it.
        p3 = env.plan(codex=["ok", "edit_b"], agy=["edit_a"], claude=["pass"])
        _, c3 = run(orch, "chatB", follow_up("build A and B", c2, "now build B too"), chat_role="task")
        prompts = [" ".join(r["argv"]) for r in env.calls(p3, "claude")]
        self.assertTrue(any("parallel branch" in p for p in prompts), "the Reviewer is told about the open problem")
        self.assertEqual(env.requests()[-1]["verdict"], "PASS", c3)
        self.assertEqual(orch.sessions.get("chatB").get("land_blockers", ""), "")

    # ------------------------------------------------------------------ finding 4: branch switch
    def test_agent_branch_switch_is_healed(self) -> None:
        env = self.env()
        orch = env.orch()
        env.plan(codex=["ok"], agy=["switch_edit"], claude=["pass"])
        _, c1 = run(orch, "chatS", [{"role": "user", "content": "task one"}], chat_role="task")
        wt = env.worktree(orch, "chatS")
        branch = _git(wt, "branch", "--show-current")
        self.assertTrue(branch.startswith("hermes/"), branch)
        self.assertNotIn("left uncommitted", c1)
        self.assertIn("feature_a.py", _git(wt, "show", "--name-only", "--format=", "HEAD"))
        self.assertEqual([r["verdict"] for r in env.requests()], ["PASS"], c1)

        # A chat already stuck on another branch heals itself at the next turn.
        _git(wt, "checkout", "-q", "-b", "stray")
        env.plan(codex=["ok"], agy=["edit_b"], claude=["pass"])
        _, c2 = run(orch, "chatS", follow_up("task one", c1, "task two"), chat_role="task")
        self.assertEqual(_git(wt, "branch", "--show-current"), branch)
        self.assertNotIn("left uncommitted", c2)
        self.assertIn("feature_b.py", _git(wt, "show", "--name-only", "--format=", "HEAD"))

    # ------------------------------------------------------------------ findings 6/11: fix round
    def test_failed_test_fix_round_is_undone(self) -> None:
        env = self.env(test_commands=["test ! -f feature_a.py"], test_fix_rounds=1)  # this change breaks it
        orch = env.orch()
        env.plan(codex=["ok"], agy=["edit_a"], claude=["pass", "partial_fix"])
        run(orch, "chatF", [{"role": "user", "content": "add feature a"}], chat_role="task")
        wt = env.worktree(orch, "chatF")
        self.assertFalse((wt / "half_fix.py").exists(), "half-done fix edits must not stay")
        committed = _git(wt, "show", "--name-only", "--format=", "HEAD")
        self.assertIn("feature_a.py", committed)
        self.assertNotIn("half_fix.py", committed)
        saved = list((wt / ".harness_tree" / "failed").glob("*.patch"))
        self.assertTrue(any("half_fix.py" in p.read_text() for p in saved), saved)
        self.assertEqual(env.requests()[-1]["verdict"], "FAIL")

    # ------------------------------------------------------------------ finding 22: box-broken tests
    def test_test_failing_on_the_base_too_does_not_block(self) -> None:
        # A gate the box cannot run (missing package): it fails on the fork point as well.
        env = self.env(test_commands=["python3 -c 'import definitely_missing_module_xyz'"], test_fix_rounds=1)
        orch = env.orch()
        p = env.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
        _, content = run(orch, "chatE", [{"role": "user", "content": "add feature a"}], chat_role="task")
        self.assertIn("fails on the base", content)
        self.assertEqual(len(env.calls(p, "claude")), 1, "no fix round for a pre-existing failure")
        self.assertEqual([r["verdict"] for r in env.requests()], ["PASS"], content)
        self.assertFalse(list((env.cfg.resolved_worktree_root / ".baselines").iterdir()))

        # A test this change breaks (passes on the base) still blocks the landing.
        env2 = self.env(test_commands=["test ! -f feature_a.py"], test_fix_rounds=1)
        orch2 = env2.orch()
        env2.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
        _, content2 = run(orch2, "chatE2", [{"role": "user", "content": "add feature a"}], chat_role="task")
        self.assertNotIn("fails on the base", content2)
        self.assertIn("Harness test gate failed", content2)
        self.assertEqual([r["verdict"] for r in env2.requests()], ["FAIL"])

    # ------------------------------------------------------------------ review 2, findings 0/5: base waiver
    # A gate shaped like tools/testing/lockdown_guard.py on v3.3 today: one check (G9) already
    # fails on the base, every failure exits 1, and the output holds clock times, durations and
    # the checkout's own path, partly in lines cut at a fixed width.
    GUARD = """
import os, sys, time
root = os.getcwd()
print("ok   G1 the lockdown is on for a hosted workspace in a brand")
print(time.strftime("%H:%M:%S"), "lockdown: blocked Read in a chat (path):", root + "/server/secrets/postgres.json")
line = "04:00:11 lockdown: blocked reply in a chat (command): slot render -- cp " + root
print((line + "/tools/testing/tmp_test/lockdown_guard/server/brands/acme/people/mallory/jobs/PS1/plan.json")[:WIDTH])
print("ran in %.3fs" % (time.perf_counter() % 1))
print("FAIL G9 and they still cover what's shut around them ['testing/tmp_test/lockdown_guard/drive/My Drive/Backups/b.zip']")
extra = [name for name in ("feature_a.py",) if os.path.exists(name)]
for name in extra:
    print("FAIL G4 a held chat may not open", name)
print("%d of 414" % (413 - len(extra)))
sys.exit(1)
"""

    def test_same_failure_as_the_base_is_waived_and_a_new_one_is_not(self) -> None:
        env = self.env(test_fix_rounds=0)
        chat = "20261216_041200_a1b2c3"  # a Hermes session id
        # The long line is cut at a fixed width, 40 characters past the chat worktree's path.
        width = len("04:00:11 lockdown: blocked reply in a chat (command): slot render -- cp ")
        width += len(str((env.cfg.resolved_worktree_root / chat).resolve())) + 40
        guard = env.td / "guard.py"
        guard.write_text(self.GUARD.replace("WIDTH", str(width)), encoding="utf-8")
        env.cfg.test_commands = [f"python3 {guard}"]
        orch = env.orch()
        env.plan(codex=["ok"], agy=["edit_b"], claude=["pass"])
        _, c1 = run(orch, chat, [{"role": "user", "content": "add feature b"}], chat_role="task")
        self.assertIn("not counted against this change", c1)
        self.assertEqual([r["verdict"] for r in env.requests()], ["PASS"], c1)
        self.assertEqual(orch._baseline_results, {}, "a failing base result is never reused")
        self.assertIn("FAIL G9", orch.sessions.get(chat).get("test_waivers", ""))

        # The next Reviewer of the chat is told; one more violation is counted.
        p2 = env.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
        _, c2 = run(orch, chat, follow_up("add feature b", c1, "now add feature a"), chat_role="task")
        prompts = [" ".join(r["argv"]) for r in env.calls(p2, "claude")]
        self.assertTrue(any("FAIL G9" in p and "base as well" in p for p in prompts), "the Reviewer is told")
        self.assertNotIn("not counted against this change", c2)
        self.assertIn("Harness test gate failed", c2)
        self.assertEqual(env.requests()[-1]["verdict"], "FAIL", c2)
        self.assertIn("not the failure the base", orch.sessions.get(chat).get("land_blockers", ""))

    def test_failure_without_comparable_output_on_a_failing_base_is_counted(self) -> None:
        cases = {
            # Only a summary with counts: "2 files, 2 problems" is not the base's "1 files, 1 problems".
            "summary": "python3 -c \"import os,sys; files=sorted(f for f in os.listdir('.') if f.endswith('.py')); "
                       "bad=[f for f in files if f in ('app.py','feature_a.py')]; "
                       "print(len(files), 'files,', len(bad), 'problems'); sys.exit(1 if bad else 0)\"",
            # Prints nothing: nothing shows the change failed the same way.
            "silent": "test ! -f app.py && test ! -f feature_a.py",
        }
        for name, cmd in cases.items():
            with self.subTest(name):
                env = self.env(test_commands=[cmd], test_fix_rounds=0)
                orch = env.orch()
                chat = f"20261216_0412{len(name):02d}_c0ffee"
                env.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
                _, content = run(orch, chat, [{"role": "user", "content": "add feature a"}], chat_role="task")
                self.assertNotIn("not counted against this change", content)
                self.assertIn("Harness test gate failed", content)
                self.assertEqual([r["verdict"] for r in env.requests()], ["FAIL"], content)

    def test_summary_line_with_a_pass_word_is_compared(self) -> None:
        # The base has one violation (app.py); the change adds feature_a.py, a second one. The
        # gate prints only a fixed line and a summary, so the summary is all that differs.
        cases = {
            "failed_passed": "{n} failed, {m} passed",
            "ok_prefix": "OK: {m}, FAILED: {n}",
            "passed_prefix": "Passed: {m}, Failed: {n}",
            "success_false": "success=False errors={n}",
            "passed_of": "Passed {m} of 5",
            "ok_slash": "ok {m}/5 checks",
        }
        for name, fmt in cases.items():
            with self.subTest(name):
                gate = (
                    "python3 -c \"import os,sys; bad=[f for f in ('app.py','feature_a.py') if os.path.exists(f)]; "
                    "print('lint: problems found'); n=len(bad); m=5-n; "
                    f"print({fmt!r}.format(n=n, m=m)); sys.exit(1 if bad else 0)\""
                )
                env = self.env(test_commands=[gate], test_fix_rounds=0)
                orch = env.orch()
                env.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
                _, content = run(orch, "20261216_041400_5a5a5a", [{"role": "user", "content": "add feature a"}],
                                 chat_role="task")
                self.assertNotIn("not counted against this change", content)
                self.assertIn("Harness test gate failed", content)
                self.assertEqual([r["verdict"] for r in env.requests()], ["FAIL"], content)

        # The same summary on both sides (the change does not touch what fails) is still waived.
        gate = ("python3 -c \"import sys; print('lint: problems found'); print('1 failed, 4 passed'); "
                "print('ok G1 the lockdown is on'); print('tests/test_a.py::test_b PASSED [ 50%]'); sys.exit(1)\"")
        env = self.env(test_commands=[gate], test_fix_rounds=0)
        orch = env.orch()
        env.plan(codex=["ok"], agy=["edit_b"], claude=["pass"])
        _, content = run(orch, "20261216_041401_5a5a5a", [{"role": "user", "content": "add feature b"}],
                         chat_role="task")
        self.assertIn("not counted against this change", content)
        self.assertEqual([r["verdict"] for r in env.requests()], ["PASS"], content)

    def test_failure_lines_drop_only_plain_pass_reports(self) -> None:
        lines = pipeline._test_failure_lines(
            "\n".join([
                "ok   G1 the lockdown is on for a hosted workspace in a brand",
                "PASS C16 the reader stays read-only",
                "tests/test_a.py::test_b[1-2] PASSED [ 50%]",
                "test_x (tests.test_a.T.test_x) ... ok",
                "✓ renders the header",
                "ok  \tgithub.com/acme/app\t0.012s",
                "OK",
                # Summaries and mixed lines: kept, whatever word they start or end with.
                "2 failed, 410 passed in 3.21s",
                "OK: 410, FAILED: 2",
                "Passed: 410, Failed: 2",
                "success=False errors=3",
                "Passed 410 of 414",
                "ok 1 - first test",
                "PASSED with warnings",
                "checking 410 files ... ok",
                "lint: problems found",
            ]),
            [],
        )
        self.assertEqual(lines, [
            "2 failed, 410 passed in <duration>",
            "OK: 410, FAILED: 2",
            "Passed: 410, Failed: 2",
            "success=False errors=3",
            "Passed 410 of 414",
            "ok 1 - first test",
            "PASSED with warnings",
            "checking 410 files ... ok",
            "lint: problems found",
        ])

    def test_left_cut_checkout_path_is_masked(self) -> None:
        # lockdown_guard prints `G3 shut: {str(p)[-70:]}`: the tail can start in any folder
        # of the checkout path. Base and chat paths have the same length, so both masks agree.
        chat = "/w/wt/20261216_041200_7f3a21"
        base = "/w/wt/.baselines/813ec8a52df"
        a = pipeline._test_failure_lines("ok   G3 shut: 21/tools/x.py\n413 of 414", [chat])
        b = pipeline._test_failure_lines("ok   G3 shut: nes/813ec8a52df/tools/x.py\n413 of 414", [base])
        self.assertEqual(a, b)
        self.assertEqual(pipeline._mask_left_cut_root("FAIL G9 drive/My Drive/b.zip", chat),
                         "FAIL G9 drive/My Drive/b.zip")
        self.assertEqual(pipeline._mask_left_cut_root("ok G3 shut: esting/tmp_test/x", chat),
                         "ok G3 shut: esting/tmp_test/x")

    def _left_cut_guard_run(self, chat: str) -> tuple[Env, str]:
        # Shaped like tools/testing/lockdown_guard.py on v3.3: a pass line holding the last 70
        # characters of a path inside the checkout, a G9 failure the base has too, a count.
        env = self.env(test_fix_rounds=0)
        guard = env.td / "guard.py"
        guard.write_text(
            "import os, sys\n"
            "p = os.getcwd() + '/tools/testing/tmp_test/lockdown_guard/server/brands/acme/brand.json'\n"
            "print('ok   G3 shut: ' + p[-70:])\n"
            "print(\"FAIL G9 still covered ['drive/My Drive/Backups/b.zip']\")\n"
            "print('413 of 414')\n"
            "sys.exit(1)\n",
            encoding="utf-8",
        )
        env.cfg.test_commands = [f"python3 {guard}"]
        orch = env.orch()
        env.plan(codex=["ok"], agy=["edit_b"], claude=["pass"])
        _, content = run(orch, chat, [{"role": "user", "content": "add feature b"}], chat_role="task")
        return env, content

    def test_identical_failure_waived_whatever_the_chat_id(self) -> None:
        # Hermes ids end in 6 hex characters; about 4 in 10 end in two digits ("...7f3a21").
        for chat in ("20261216_041200_a1b2c3", "20261216_041200_7f3a21"):
            with self.subTest(chat=chat):
                env, content = self._left_cut_guard_run(chat)
                self.assertIn("not counted against this change", content)
                self.assertEqual([r["verdict"] for r in env.requests()], ["PASS"], content)

    def test_noise_masks_never_merge_two_names(self) -> None:
        # Run-to-run noise is still masked: temp names, commit ids of one length, addresses.
        a = pipeline._test_failure_lines(
            "FAIL G9 in /tmp/tmpab12_x9z/out.json at 3f2a9c1 (obj 0x7f8a3c2b1d40) tmp.Ab3dE6gH9k", [])
        b = pipeline._test_failure_lines(
            "FAIL G9 in /tmp/tmpq0_w8e7r/out.json at 9be04d2 (obj 0x55d1e2a3b4c5) tmp.Zz9yX8wV7u", [])
        self.assertEqual(a, b)
        # Names are not noise: a short constant, ids of another length, names that only start
        # like a temp name, and names the base's own tree uses all stay as they are.
        pairs = [
            ("FAIL G7 flag 0x10 is set", "FAIL G7 flag 0x20 is set"),
            ("FAIL G4 commit 3f2a9c1", "FAIL G4 commit 3f2a9c1e"),
            ("FAIL G4 tmpl_renderer.py", "FAIL G4 tmpl_handler.py"),
            ("FAIL G4 tmpl_render.py", "FAIL G4 tmpl_header.py"),
            ("FAIL G4 deadbeef1.py", "FAIL G4 c0ffee42a.py"),
        ]
        names = pipeline._name_like_noise({"src/tmpl_render.py", "deadbeef1.py", "docs/a.md"})
        self.assertEqual(names, {"tmpl_render", "deadbeef1"})
        for one, other in pairs:
            with self.subTest(one):
                self.assertNotEqual(pipeline._test_failure_lines(one, [], names),
                                    pipeline._test_failure_lines(other, [], names))

    def test_fixing_one_named_file_and_breaking_another_is_counted(self) -> None:
        # Two file names a noise mask matches (a temp-name shape, a hex id): the change fixes the
        # base's violation in one file and adds the same violation in another.
        gate = ("python3 -c \"import glob,sys; bad=[f for f in sorted(glob.glob('*.py')) if 'BAD' in open(f).read()]; "
                "[print('FAIL G4 a held chat may not open', f) for f in bad]; sys.exit(1 if bad else 0)\"")
        for fixed, broken in (("tmpl_render.py", "tmpl_header.py"), ("deadbeef1.py", "c0ffee42a.py")):
            with self.subTest(fixed):
                env = self.env(test_commands=[gate], test_fix_rounds=0)
                (env.repo / fixed).write_text("BAD = 1\n", encoding="utf-8")
                _git(env.repo, "add", ".")
                _git(env.repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "bad base")
                os.environ["FAKE_SWAP"] = f"{fixed},{broken}"
                self.addCleanup(os.environ.pop, "FAKE_SWAP", None)
                orch = env.orch()
                env.plan(codex=["ok"], agy=["swap_bad"], claude=["pass"])
                _, content = run(orch, "20261216_041500_5b5b5b", [{"role": "user", "content": "move it"}],
                                 chat_role="task")
                self.assertNotIn("not counted against this change", content)
                self.assertIn("Harness test gate failed", content)
                self.assertEqual([r["verdict"] for r in env.requests()], ["FAIL"], content)

    def test_flaky_base_failure_is_not_reused(self) -> None:
        env = self.env(test_fix_rounds=0)
        flag = env.td / "box-broken"
        flag.write_text("x", encoding="utf-8")
        env.cfg.test_env = {"HT_FLAG": str(flag)}
        env.cfg.test_commands = ['if [ -e "$HT_FLAG" ] || [ -e feature_a.py ]; then echo "FAIL: checks failed"; exit 1; fi']
        orch = env.orch()
        chat = "20261216_041300_feed01"
        env.plan(codex=["ok"], agy=["edit_b"], claude=["pass"])
        _, c1 = run(orch, chat, [{"role": "user", "content": "add feature b"}], chat_role="task")
        self.assertIn("not counted against this change", c1)  # the box was broken for the base too
        self.assertEqual(env.requests()[-1]["verdict"], "PASS", c1)

        flag.unlink()  # the box is fixed: now only this chat's change fails the check
        env.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
        _, c2 = run(orch, chat, follow_up("add feature b", c1, "now add feature a"), chat_role="task")
        self.assertNotIn("not counted against this change", c2)
        self.assertEqual(env.requests()[-1]["verdict"], "FAIL", c2)

    # ------------------------------------------------------------------ review 2, finding 1: FAIL review
    def test_fail_review_does_not_clear_carried_land_blockers(self) -> None:
        env = self.env({"t": [PLANNER, FANOUT, REV]})
        orch = env.orch()
        env.plan(codex=["ok", "crash"], agy=["edit_a"], claude=["quota"])
        _, c1 = run(orch, "chatB", [{"role": "user", "content": "build A and B"}], chat_role="task")
        env.unbench()
        env.plan(codex=["ok"], agy=["ok"], claude=["pass"])
        _, c2 = run(orch, "chatB", follow_up("build A and B", c1, "continue"), chat_role="task")
        self.assertIn("parallel branch", orch.sessions.get("chatB").get("land_blockers", ""), c2)

        # A full Executor → Reviewer pass whose Reviewer says FAIL resolves nothing...
        env.plan(codex=["ok", "ok"], agy=["edit_c"], claude=["review_fail"])
        _, c3 = run(orch, "chatB", follow_up("build A and B", c2, "also add C"), chat_role="task")
        self.assertEqual(env.requests()[-1]["verdict"], "FAIL", c3)
        self.assertIn("parallel branch", orch.sessions.get("chatB").get("land_blockers", ""))

        # ...so the next Reviewer is still told about the missing branch.
        p4 = env.plan(codex=["ok", "ok"], agy=["edit_d"], claude=["pass"])
        run(orch, "chatB", follow_up("build A and B", c3, "fix the complaint, add D"), chat_role="task")
        prompts = [" ".join(r["argv"]) for r in env.calls(p4, "claude")]
        self.assertTrue(any("parallel branch" in p for p in prompts), "the open problem was dropped")

    # ------------------------------------------------------------------ review 2, finding 2: new task
    def test_unfinished_turn_blockers_survive_a_new_task(self) -> None:
        for status in ("reviewed", "failed"):
            with self.subTest(status):
                env = self.env({"t": [PLANNER, FANOUT, REV]})
                orch = env.orch()
                chat = f"chat-{status}"
                real = orch._commit_and_land
                if status == "reviewed":
                    # The commit step is cut right after the Reviewer (hard kill, git error...).
                    orch._commit_and_land = lambda *a, **k: iter(())
                    env.plan(codex=["ok", "crash"], agy=["edit_a"], claude=["pass"])
                else:
                    env.plan(codex=["ok", "crash"], agy=["edit_a"], claude=["quota"])
                _, c1 = run(orch, chat, [{"role": "user", "content": "build A and B"}], chat_role="task")
                rec = orch.turn_states.load(chat)
                self.assertEqual(rec.get("status"), status, c1)
                self.assertTrue(any("parallel branch" in b for b in rec.get("land_blockers", [])))
                orch._commit_and_land = real
                env.unbench()

                # The user sends a new task instead of `continue`: A's edits are committed with it.
                p2 = env.plan(codex=["ok", "ok"], agy=["edit_c"], claude=["review_fail"])
                _, c2 = run(orch, chat, follow_up("build A and B", c1, "also add C"), chat_role="task")
                prompts = [" ".join(r["argv"]) for r in env.calls(p2, "claude")]
                self.assertTrue(any("parallel branch" in p for p in prompts), "the Reviewer is told")
                committed = _git(env.worktree(orch, chat), "show", "--name-only", "--format=", "HEAD")
                self.assertIn("feature_a.py", committed)
                self.assertEqual(env.requests()[-1]["verdict"], "FAIL", c2)
                self.assertIn("parallel branch", orch.sessions.get(chat).get("land_blockers", ""))

    # ------------------------------------------------------------------ review 2, finding 3: undone stage
    def test_undone_stage_leaves_no_foreign_history_blocker(self) -> None:
        env = self.env()
        orch = env.orch()
        env.plan(codex=["ok"], agy=["orphan_crash"], claude=["pass"])
        _, c1 = run(orch, "chatO", [{"role": "user", "content": "task one"}], chat_role="task")
        rec = orch.turn_states.load("chatO")
        self.assertEqual(rec.get("status"), "failed", c1)
        wt = env.worktree(orch, "chatO")
        self.assertFalse((wt / "junk.py").exists(), "the failed stage's files are undone")
        self.assertEqual(rec.get("land_blockers"), [])

        env.unbench()
        env.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
        _, c2 = run(orch, "chatO", follow_up("task one", c1, "continue"), chat_role="task")
        self.assertNotIn("Verdict forced to FAIL", c2)
        self.assertEqual([r["verdict"] for r in env.requests()], ["PASS"], c2)
        self.assertEqual(orch.sessions.get("chatO").get("land_blockers", ""), "")

    # ------------------------------------------------------------------ finding 5: orphans
    def test_detached_daemon_of_a_cli_is_killed(self) -> None:
        env = self.env()
        pidfile = env.td / "daemon.pid"
        os.environ["FAKE_PIDFILE"] = str(pidfile)
        try:
            env.plan(agy=["daemon"])
            out = list(runner.stream_stage(env.cfg, env.pool, EXEC, "start it", env.repo))
            self.assertTrue(any("started a daemon" in (d.content or "") for d in out))
            pid = int(pidfile.read_text())
            self.assertTrue(_wait(lambda: not _alive(pid), 10), f"daemon {pid} outlived its stage")
        finally:
            os.environ.pop("FAKE_PIDFILE", None)

    def test_test_command_background_process_is_killed(self) -> None:
        env = self.env()
        pidfile = env.td / "testbg.pid"
        env.cfg.test_commands = [f"setsid sleep 300 & echo $! > {pidfile}; exit 0"]
        orch = env.orch()
        env.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
        run(orch, "chatT", [{"role": "user", "content": "add feature a"}], chat_role="task")
        pid = int(pidfile.read_text())
        self.assertTrue(_wait(lambda: not _alive(pid), 10), f"test background process {pid} survived")

    def test_marker_scan_kills_only_marked_processes(self) -> None:
        marker = procs.new_run_marker()
        marked = subprocess.Popen(["sleep", "300"], env={**os.environ, procs.RUN_MARKER_ENV: marker},
                                  start_new_session=True)
        other = subprocess.Popen(["sleep", "300"], start_new_session=True)
        try:
            self.assertIn(marked.pid, procs.marked_pids(marker))
            self.assertNotIn(other.pid, procs.marked_pids(marker))
            self.assertEqual(procs.kill_marked(marker, grace_s=1.0), 1)
            marked.wait(timeout=5)
            self.assertIsNone(other.poll())
        finally:
            for proc in (marked, other):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

    # ------------------------------------------------------------------ findings 9/13/7: reviewed
    def test_done_turn_retry_runs_nothing_and_says_where_the_work_went(self) -> None:
        env = self.env()
        orch = env.orch()
        msgs = [{"role": "user", "content": "add feature a"}]
        env.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
        run(orch, "chatD", msgs, chat_role="task")
        rec = orch.turn_states.load("chatD")
        self.assertEqual(rec.get("status"), "done")
        self.assertTrue(rec.get("land_queued"))
        head = str(rec.get("land_head"))
        note = orch.turn_end_note("chatD", str(rec.get("run_id")))
        self.assertIn(f"committed as {head[:7]} and handed to the lander", note)
        self.assertNotIn("continue", note)

        # A hard kill during the lander wait: done, but no saved answer. A retry runs nothing.
        orch.turn_states.update("chatD", final_text="")
        p2 = env.plan(codex=["ok"], agy=["edit_b"], claude=["pass"])
        _, c2 = run(orch, "chatD", msgs, chat_role="task")
        self.assertEqual(env.calls(p2), [])
        self.assertIn("already ran to the end", c2)
        self.assertIn(head[:7], c2)

    def test_reviewed_work_is_committed_on_continue(self) -> None:
        env = self.env()
        orch = env.orch()
        real = orch._commit_and_land

        def killed_before_commit(*args: Any, **kwargs: Any):
            return iter(())

        orch._commit_and_land = killed_before_commit  # the process "dies" right after the Reviewer
        msgs = [{"role": "user", "content": "add feature a"}]
        env.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
        _, c1 = run(orch, "chatR", msgs, chat_role="task")
        rec = orch.turn_states.load("chatR")
        self.assertEqual(rec.get("status"), "reviewed")
        self.assertIn("Reply `continue`", orch.turn_end_note("chatR", str(rec.get("run_id"))))
        self.assertEqual(env.requests(), [])

        orch._commit_and_land = real
        p2 = env.plan(codex=["ok"], agy=["ok"], claude=["pass"])
        _, c2 = run(orch, "chatR", follow_up("add feature a", c1, "continue"), chat_role="task")
        self.assertEqual(env.calls(p2), [], "nothing but the commit/land step may run again")
        self.assertEqual([r["verdict"] for r in env.requests()], ["PASS"])
        self.assertEqual(orch.turn_states.load("chatR").get("status"), "done")

    def test_cancel_right_after_review_still_commits(self) -> None:
        env = self.env()
        orch = env.orch()
        cancel = threading.Event()
        original_save = orch.turn_states.save

        def save(chat: str, record: dict[str, Any]) -> None:
            original_save(chat, record)
            if record.get("status") == "reviewed":
                cancel.set()  # Stop pressed / client gone the moment the Reviewer finished

        orch.turn_states.save = save  # type: ignore[method-assign]
        env.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
        run(orch, "chatC", [{"role": "user", "content": "add feature a"}], chat_role="task", cancel_event=cancel)
        self.assertTrue(cancel.is_set())
        self.assertEqual([r["verdict"] for r in env.requests()], ["PASS"])
        rec = orch.turn_states.load("chatC")
        self.assertEqual(rec.get("status"), "done")
        self.assertTrue(rec.get("land_head"))

    # ------------------------------------------------------------------ finding 8: hard kill
    def test_interrupted_stage_edits_are_undone_for_any_next_message(self) -> None:
        env = self.env()
        orch = env.orch()
        env.plan(codex=["ok"], agy=["edit_hang"], claude=["pass"])
        cancel = threading.Event()
        box: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: box.update(out=run(
            orch, "chatK", [{"role": "user", "content": "task one"}], chat_role="task", cancel_event=cancel)))
        thread.start()
        self.assertTrue(_wait(lambda: bool(orch.sessions.get("chatK").get("worktree"))
                              and "half edit" in (env.worktree(orch, "chatK") / "app.py").read_text()))
        frozen = dict(orch.turn_states.load("chatK"))
        self.assertEqual(frozen.get("status"), "running")
        cancel.set()
        thread.join(30)
        wt = env.worktree(orch, "chatK")
        # What a SIGKILL leaves behind: the half edit, and a record that says running.
        (wt / "app.py").write_text("print('half edit')\n", encoding="utf-8")
        orch.turn_states.save("chatK", frozen)

        orch2 = env.orch()  # boot after the crash
        self.assertEqual(orch2.turn_states.load("chatK").get("status"), "interrupted")
        env.plan(codex=["ok"], agy=["edit_b"], claude=["pass"])
        run(orch2, "chatK", follow_up("task one", "(cut)", "actually, add feature b instead"), chat_role="task")
        self.assertEqual((wt / "app.py").read_text(), "print('v1')\n")
        committed = _git(wt, "show", "--name-only", "--format=", "HEAD")
        self.assertIn("feature_b.py", committed)
        self.assertNotIn("app.py", committed)
        self.assertTrue(list((wt / ".harness_tree" / "failed").glob("*.patch")))

    # ------------------------------------------------------------------ finding 14: start over
    def test_start_over_starts_from_a_clean_tree(self) -> None:
        env = self.env()
        orch = env.orch()
        env.plan(codex=["ok"], agy=["edit_a"], claude=["quota"])
        _, c1 = run(orch, "chatO", [{"role": "user", "content": "do it"}], chat_role="task")
        wt = env.worktree(orch, "chatO")
        self.assertTrue((wt / "feature_a.py").exists())
        env.unbench()
        env.plan(codex=["ok"], agy=["edit_b"], claude=["pass"])
        run(orch, "chatO", follow_up("do it", c1, "start over"), chat_role="task")
        self.assertFalse((wt / "feature_a.py").exists(), "the abandoned attempt's edits must be gone")
        committed = _git(wt, "show", "--name-only", "--format=", "HEAD")
        self.assertIn("feature_b.py", committed)
        self.assertNotIn("feature_a.py", committed)

    # ------------------------------------------------------------------ findings 10/20: !code main
    def test_force_tree_prefix_in_main_chat_asks_first(self) -> None:
        env = self.env({"t": [GATE, PLANNER, EXEC, REV]})
        orch = env.orch()
        p1 = env.plan(agy=["ok"], codex=["ok"], claude=["pass"])
        _, c1 = run(orch, "main", [{"role": "user", "content": "!code rewrite app.py"}], chat_role="main")
        self.assertIn("::javy-route{", c1)
        self.assertIn('title="rewrite app.py"', c1)
        self.assertEqual(env.calls(p1), [], "no CLI may run before the here/new answer")
        self.assertEqual(env.requests(), [])

        p2 = env.plan(agy=["edit_a"], codex=["ok"], claude=["pass"])
        run(orch, "main", follow_up("!code rewrite app.py", c1, "here"), chat_role="main")
        self.assertEqual(len(env.calls(p2, "codex")), 1)
        self.assertEqual(len(env.calls(p2, "agy")), 1, "`here` runs the tree without the gate")
        self.assertEqual(len(env.requests()), 1)

    # ------------------------------------------------------------------ finding 12: fan-out race
    def test_fanout_done_events_are_never_dropped(self) -> None:
        env = self.env({"t": [PLANNER, FANOUT, REV]})
        orch = env.orch()

        class RacyQueue(queue.Queue):  # every timed poll "misses" the item that is already there
            def get(self, block: bool = True, timeout: float | None = None):
                if block and timeout is not None:
                    time.sleep(min(timeout, 0.05))
                    raise queue.Empty
                return super().get(block, timeout)

        real_queue = pipeline.queue.Queue
        pipeline.queue.Queue = RacyQueue  # type: ignore[misc]
        try:
            env.plan(codex=["ok", "edit_b"], agy=["edit_a"], claude=["pass"])
            _, content = run(orch, "chatQ", [{"role": "user", "content": "build A and B"}], chat_role="task")
        finally:
            pipeline.queue.Queue = real_queue  # type: ignore[misc]
        self.assertNotIn("failed", content.lower().replace("failed to", ""))
        self.assertEqual([r["verdict"] for r in env.requests()], ["PASS"], content)
        committed = _git(env.worktree(orch, "chatQ"), "show", "--name-only", "--format=", "HEAD")
        self.assertIn("feature_a.py", committed)
        self.assertIn("feature_b.py", committed)

    # ------------------------------------------------------------------ finding 23: patch dir
    def test_branch_retry_patch_is_kept_in_the_chat_worktree(self) -> None:
        env = self.env({"t": [PLANNER, FANOUT, REV]})
        orch = env.orch()
        env.plan(codex=["ok", "edit_and_fail", "edit_b"], agy=["edit_a"], claude=["pass"])
        reasoning, _ = run(orch, "chatP", [{"role": "user", "content": "build A and B"}], chat_role="task")
        wt = env.worktree(orch, "chatP")
        marker = "partial work saved at "
        self.assertIn(marker, reasoning)
        saved = Path(reasoning.split(marker, 1)[1].split(")", 1)[0])
        self.assertTrue(saved.is_file(), f"{saved} was deleted with the branch worktree")
        self.assertEqual(saved.parent, wt / ".harness_tree" / "failed")

    # ------------------------------------------------------------------ finding 18: role memory
    def test_chat_role_is_remembered(self) -> None:
        env = self.env()
        orch = env.orch()
        self.assertEqual(orch.resolve_chat_role("local-main", "main"), "main")
        self.assertEqual(orch.resolve_chat_role("local-main", ""), "main")
        self.assertEqual(orch.resolve_chat_role("local-task", "task"), "task")
        self.assertEqual(orch.resolve_chat_role("local-task", ""), "task")
        self.assertEqual(orch.resolve_chat_role("never-seen", ""), "")
        self.assertEqual(orch.resolve_chat_role("anon-1", ""), "")
        # ...so a dev request on the main chat without a role still gets the route question.
        p = env.plan(codex=["ok"], agy=["ok"], claude=["pass"])
        role = orch.resolve_chat_role("local-main", "")
        _, content = run(orch, "local-main", [{"role": "user", "content": "!tree add feature a"}], chat_role=role)
        self.assertIn("::javy-route{", content)
        self.assertEqual(env.calls(p), [])

    # ------------------------------------------------------------------ finding 15: sandbox
    def test_readonly_stage_cannot_write_outside_its_own_dirs(self) -> None:
        if runner.rosandbox_abi() <= 0:
            self.skipTest("this kernel has no Landlock")
        plans = Path(tempfile.mkdtemp(prefix="htfix_plans_"))
        env = self.env(readonly_sandbox="auto")
        env.plan_dir = plans
        real_dirs = runner.readonly_sandbox_dirs
        # The fake CLI keeps its plan counter and call log in `plans`: the only extra dir allowed.
        patch = mock.patch.object(
            runner, "readonly_sandbox_dirs",
            lambda cfg, cwd, scratch: real_dirs(cfg, cwd, scratch) + [str(plans)],
        )
        try:
            other_wt = env.cfg.resolved_worktree_root / "other-chat"
            other_wt.mkdir(parents=True)
            real_home = Path(os.environ.get("HOME") or "/nonexistent")
            targets = {
                "land_queue": str(env.cfg.land_queue_dir / "evil.request.json"),
                "workspace": str(env.repo / "app.py"),
                "git_dir": str(env.repo / ".git" / "info" / "attributes"),
                "other_chat": str(other_wt / "x.py"),
                "real_codex_home": str(env.cfg.state_dir / "auth" / "codex" / "codex-1" / "AGENTS.md"),
                "real_home": str(real_home / f".htfix-escape-{os.getpid()}"),
                "real_tmp": str(Path(tempfile.gettempdir()) / f"htfix-escape-{os.getpid()}"),
                "own_home": "${CODEX_HOME}/scratch.txt",
                "tmpdir": "${TMPDIR}/scratch.txt",
            }
            os.environ["FAKE_TARGETS"] = json.dumps(targets)
            env.plan(codex=["escape"])
            meta: dict[str, Any] = {}
            with patch:
                out = list(runner.stream_stage(env.cfg, env.pool, PLANNER, "plan it", env.repo, meta=meta))
            text = "".join(d.content or "" for d in out)
            self.assertIn("ESCAPE=", text, text)
            results = json.loads(text.split("ESCAPE=", 1)[1].strip().splitlines()[0])
            for name in ("land_queue", "workspace", "git_dir", "other_chat", "real_codex_home", "real_home", "real_tmp"):
                self.assertEqual(results[name], "PermissionError", (name, results))
            self.assertEqual(results["own_home"], "written")
            self.assertEqual(results["tmpdir"], "written")
            # The run's scratch dir (its HOME, TMPDIR and CODEX_HOME copy) is gone afterwards.
            self.assertEqual(list((env.cfg.state_dir / "ro-sandbox").iterdir()), [])
            self.assertFalse((env.cfg.land_queue_dir / "evil.request.json").exists())
            self.assertEqual((env.repo / "app.py").read_text(), "print('v1')\n")
            self.assertTrue(meta.get("readonly_sandbox"))

            # Executor stages are never sandboxed; "on" without Landlock fails the stage cleanly.
            self.assertEqual(runner.readonly_sandbox_mode(env.cfg, EXEC), "")
            self.assertEqual(runner.readonly_sandbox_mode(env.cfg, PLANNER), "auto")
            on_cfg = dataclasses.replace(env.cfg, readonly_sandbox="on")
            self.assertEqual(runner.readonly_sandbox_mode(on_cfg, GATE), "require")
            saved_abi = runner._landlock_abi
            runner._landlock_abi = 0
            try:
                with self.assertRaises(runner.StageExecutionError) as ctx:
                    list(runner.stream_stage(on_cfg, env.pool, PLANNER, "plan it", env.repo))
                self.assertEqual(ctx.exception.kind, F.SANDBOX)
            finally:
                runner._landlock_abi = saved_abi
        finally:
            os.environ.pop("FAKE_TARGETS", None)
            shutil.rmtree(plans, ignore_errors=True)

    def test_sandbox_never_allows_a_dir_holding_protected_paths(self) -> None:
        env = self.env()
        self.assertNotIn(str(env.td.resolve()), runner.readonly_sandbox_dirs(env.cfg, env.repo, env.td))
        self.assertNotIn(str((env.td / "w").resolve()), runner.readonly_sandbox_dirs(env.cfg, env.repo, env.td / "w"))
        allowed = runner.readonly_sandbox_dirs(env.cfg, env.repo, env.bins)
        self.assertEqual(allowed, [str(env.bins.resolve()), "/dev"])  # never HOME or /tmp

    # ------------------------------------------------------------------ finding 16: compose
    def test_compose_passes_no_plain_api_key(self) -> None:
        compose = (ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
        env_lines = [line.strip() for line in compose.splitlines() if not line.strip().startswith("#")]
        self.assertFalse(any(line.startswith("HARNESS_TREE_API_KEY:") for line in env_lines))
        self.assertTrue(any(line.startswith("HARNESS_TREE_API_KEY_SHA256:") for line in env_lines))


class TurnManagerFixTests(unittest.TestCase):
    """Findings 2, 3 and 7 at the TurnManager level."""

    def setUp(self) -> None:
        self.env = Env({"t": [PLANNER, EXEC, REV]})
        self.orch = self.env.orch()

    def tearDown(self) -> None:
        self.env.cleanup()
        os.environ.pop("FAKE_PLAN", None)

    def _hang_until_edit(self, tm: TurnManager, chat: str, msgs: list[dict[str, str]]):
        run1, reply = tm.open(chat, "t", msgs, "task")
        self.assertEqual(reply, "")
        self.assertTrue(_wait(lambda: bool(self.orch.sessions.get(chat).get("worktree"))
                              and "half edit" in (Env.worktree(self.orch, chat) / "app.py").read_text()))
        return run1

    def test_continue_after_cut_stream_follows_the_running_turn(self) -> None:
        tm = TurnManager(self.orch, dataclasses.replace(self.env.cfg, detach_grace_s=60.0, heartbeat_s=1.0))
        try:
            msgs = [{"role": "user", "content": "task one"}]
            self.env.plan(codex=["ok"], agy=["edit_hang"], claude=["pass"])
            run1 = self._hang_until_edit(tm, "chatC", msgs)
            tm.release(run1)  # the stream was cut: nobody watches, the agents keep working
            run2, reply = tm.open("chatC", "t", follow_up("task one", "", "continue"), "task")
            self.assertIs(run2, run1)
            self.assertEqual(reply, "")
            self.assertFalse(run1.cancel_event.is_set(), "`continue` must not kill the healthy stage")
            run3, busy = tm.open("chatC", "t", follow_up("task one", "", "something else"), "task")
            self.assertIsNone(run3)
            self.assertIn("`continue`", busy)
            self.assertFalse(run1.cancel_event.is_set())
            _, stopped = tm.open("chatC", "t", follow_up("task one", "", "stop"), "task")
            self.assertTrue(stopped.startswith("⏹ Stopped ("), stopped)
            self.assertIn("Nothing was landed", stopped)
            tm.release(run2)
        finally:
            tm.shutdown(timeout=20)

    def test_retry_after_detach_cancel_resumes_instead_of_empty_replay(self) -> None:
        tm = TurnManager(self.orch, dataclasses.replace(self.env.cfg, detach_grace_s=0.5, heartbeat_s=1.0))
        try:
            msgs = [{"role": "user", "content": "task one"}]
            self.env.plan(codex=["ok"], agy=["edit_hang"], claude=["pass"])
            run1 = self._hang_until_edit(tm, "chatR", msgs)
            tm.release(run1)
            self.assertTrue(TurnManager._wait_done(run1, 30))
            self.assertTrue(run1.ended_cancelled)
            tail = "".join((d.content or "") for d in tm.stream(run1) if d is not None)
            self.assertIn("⏹ Stopped", tail, "a cancelled run's answer ends with one clear line")
            self.assertEqual(self.orch.turn_states.load("chatR").get("status"), "cancelled")

            p2 = self.env.plan(codex=["ok"], agy=["edit_a"], claude=["pass"])
            run2, reply = tm.open("chatR", "t", msgs, "task")  # Hermes re-sends the same request
            self.assertEqual(reply, "")
            self.assertIsNot(run2, run1)
            out = "".join(((d.reasoning or "") + (d.content or "")) for d in tm.stream(run2) if d is not None)
            tm.release(run2)
            self.assertIn("Resuming", out)
            self.assertEqual(self.env.calls(p2, "codex"), [], "the finished Planner is not redone")
            self.assertEqual(self.orch.turn_states.load("chatR").get("status"), "done")
        finally:
            tm.shutdown(timeout=20)

    def test_stop_during_lander_wait_says_work_was_handed_over(self) -> None:
        self.orch.turn_states.save("chatL", {
            "chat": "chatL", "run_id": "r1", "status": "done", "land_head": "abcdef1234567", "land_queued": True})
        note = self.orch.turn_end_note("chatL", "r1")
        self.assertIn("committed as abcdef1 and handed to the lander; it may still land", note)
        self.assertNotIn("Nothing was landed", note)
        self.assertNotIn("continue", note)
        self.orch.turn_states.save("chatL", {"chat": "chatL", "run_id": "r2", "status": "cancelled"})
        self.assertIn("Reply `continue`", self.orch.turn_end_note("chatL", "r2"))
        self.assertIn("once it is back", self.orch.turn_end_note("chatL", "r2", restarting=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
