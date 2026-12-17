"""Host lander stand-in for the harness tests (real git, no network).

It answers ``<slug>.request.json`` the way ``javy_harness_lander.sh`` does (landing contract
version 1), so the harness is tested against the decisions and result fields the real lander
makes and writes:

* FAIL verdict or mode ``branch``: the branch is pushed, ``branch_pushed``.
* ``fork_sha`` not an ancestor of ``head_sha``: pushed and held (``conflict``, reason ``held``).
* ``from`` is the fork, or the chat's last landed head for a cumulative request whose first part
  already landed (``refs/landed/<session>``); a head that already landed is answered again
  without landing.
* The hold rule: a branch that holds base commits newer than ``from`` (merge-base of
  origin/<base> and head is neither ``from`` nor older) is pushed and held.
* The squash is ``git merge-tree --write-tree --merge-base=<from> <base_sha> <head>``: a content
  conflict answers reason ``merge``; a squash that adds nothing is ``landed`` on the base as it
  is ("already on <base>"); otherwise ``commit-tree`` on the base with the head's message,
  pushed to the base, two attempts (both rejected: reason ``push``).
* Every ``conflict`` answer carries ``reason``, ``base_sha`` (the base the squash was computed
  against; for held the base after a fetch), ``from_sha`` (``""`` for held) and ``refreshed``
  (a JSON boolean: the shared repo got origin/<base>). Other statuses carry only the eight
  original fields.

The shared repository (``repo``) stands in for the lander's mirror too: ``git fetch origin``
there is both the lander's fetch and its refresh of the shared repo.
"""

from __future__ import annotations

import os
import stat
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LANDER_ID = {
    "GIT_AUTHOR_NAME": "Fake Lander",
    "GIT_AUTHOR_EMAIL": "lander@example.com",
    "GIT_COMMITTER_NAME": "Fake Lander",
    "GIT_COMMITTER_EMAIL": "lander@example.com",
}

# The keys of every answer; a conflict answer adds CONFLICT_KEYS (as the real lander's finish op).
RESULT_KEYS = ("version", "session", "head_sha", "status", "landed_sha", "pushed_ref", "message", "finished")
CONFLICT_KEYS = ("reason", "base_sha", "from_sha", "refreshed")


def git(cwd: Path, *args: str, input_text: str | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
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
    except (FileNotFoundError, NotADirectoryError) as exc:
        return subprocess.CompletedProcess(["git", *args], 127, "", str(exc))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ContractLander:
    """Answers land requests like the real lander. Subclasses may force answers (``_process``)."""

    def __init__(self, queue_dir: Path, repo: Path, tmp_root: Path | None = None, delay: float = 0.0) -> None:
        self.queue_dir = Path(queue_dir)
        self.repo = Path(repo)
        self.tmp_root = tmp_root
        self.delay = delay  # seconds to "work" on each request before answering
        self.seen: list[dict] = []
        self.modes: list[int] = []
        self.results: list[dict] = []
        # The lander's refs/landed/<session> and refs/landed-heads/<session>/<head> (mirror refs).
        self.landed: dict[str, str] = {}
        self.landed_heads: dict[tuple[str, str], str] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    # ------------------------------------------------------------ queue
    def start(self) -> "ContractLander":
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def _read(self, path: Path) -> dict | None:
        import json

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _write(self, path: Path, doc: dict) -> None:
        import json

        tmp = path.with_name(f".{path.name}.{os.urandom(4).hex()}.tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False) + "\n", encoding="utf-8")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)

    def _loop(self) -> None:
        while not self._stop.is_set():
            for req_path in sorted(self.queue_dir.glob("*.request.json")) if self.queue_dir.is_dir() else []:
                req = self._read(req_path)
                if req is None:
                    continue
                self.seen.append(req)
                try:
                    self.modes.append(stat.S_IMODE(req_path.stat().st_mode))
                except OSError:
                    pass
                if self.delay:
                    time.sleep(self.delay)
                result = self._process(req)
                self.results.append(result)
                self._write(self.queue_dir / f"{req['session']}.result.json", result)
                current = self._read(req_path)
                if current is not None and current.get("head_sha") == req.get("head_sha"):
                    req_path.unlink()
            time.sleep(0.05)

    # ------------------------------------------------------------ git helpers
    def _rev(self, rev: str) -> str:
        proc = git(self.repo, "rev-parse", "-q", "--verify", f"{rev}^{{commit}}")
        return proc.stdout.strip() if proc.returncode == 0 else ""

    def _anc(self, older: str, newer: str) -> bool:
        return git(self.repo, "merge-base", "--is-ancestor", older, newer).returncode == 0

    def fetch_base(self, base: str) -> str:
        """The lander's mirror fetch (and the shared repo's refresh): origin/<base>'s sha."""
        git(self.repo, "fetch", "--quiet", "origin", f"+refs/heads/{base}:refs/remotes/origin/{base}")
        return self._rev(f"refs/remotes/origin/{base}")

    def push_branch(self, req: dict) -> str:
        ref = f"refs/heads/hermes/{req['session']}"
        git(self.repo, "push", "--quiet", "--force", "origin", f"{req['head_sha']}:{ref}")
        return ref

    def cumulative_from(self, req: dict) -> tuple[str, bool]:
        """(``from``, already): the lander's refs/landed rule for a cumulative request."""
        session, fork, head = req["session"], req["fork_sha"], req["head_sha"]
        last = self.landed.get(session, "")
        if last and (last == head or self._anc(head, last)):
            return fork, True
        if last and last not in (fork, head) and self._anc(fork, last) and self._anc(last, head):
            return last, False
        return fork, False

    # ------------------------------------------------------------ answers
    def answer(self, req: dict, status: str, *, landed: str = "", pushed: str = "", message: str = "") -> dict:
        return {
            "version": 1,
            "session": req["session"],
            "head_sha": req["head_sha"],
            "status": status,
            "landed_sha": landed,
            "pushed_ref": pushed,
            "message": message[:500],
            "finished": _now(),
        }

    def conflict(self, req: dict, reason: str, message: str, *, base_sha: str = "", from_sha: str = "") -> dict:
        """A ``conflict`` answer with the contract fields; the branch is pushed, the shared repo refreshed."""
        pushed = self.push_branch(req)
        if reason == "held":
            base_sha = self.fetch_base(req["base"])
            from_sha = ""
        refreshed = bool(self.fetch_base(req["base"]))
        out = self.answer(req, "conflict", pushed=pushed, message=message)
        out.update(reason=reason, base_sha=base_sha, from_sha=from_sha, refreshed=refreshed)
        return out

    def merge_conflict(self, req: dict, message: str = "") -> dict:
        """A content-conflict answer computed on today's base (for tests that force one)."""
        base_sha = self.fetch_base(req["base"])
        from_sha, _already = self.cumulative_from(req)
        branch = f"hermes/{req['session']}"
        return self.conflict(
            req,
            "merge",
            message or f"does not merge cleanly into {req['base']}; pushed {branch}",
            base_sha=base_sha,
            from_sha=from_sha,
        )

    def _landed(self, req: dict, sha: str, message: str, *, record: bool = True) -> dict:
        if record:
            self.landed[req["session"]] = req["head_sha"]
            self.landed_heads[(req["session"], req["head_sha"])] = sha
        # The refresh: the shared repo gets origin/<base>; the clean main checkout follows.
        self.fetch_base(req["base"])
        if not git(self.repo, "status", "--porcelain").stdout.strip():
            git(self.repo, "merge", "--ff-only", "--quiet", f"refs/remotes/origin/{req['base']}")
        return self.answer(req, "landed", landed=sha, pushed=f"refs/heads/{req['base']}", message=message)

    def _process(self, req: dict) -> dict:
        base = req["base"]
        session, fork, head = req["session"], req["fork_sha"], req["head_sha"]
        branch = f"hermes/{session}"
        if req.get("verdict") != "PASS" or req.get("mode") != "auto":
            why = "review FAIL" if req.get("verdict") != "PASS" else "mode=branch"
            return self.answer(req, "branch_pushed", pushed=self.push_branch(req), message=f"{why}; pushed {branch} (not landed)")
        if not self._anc(fork, head):
            return self.conflict(
                req, "held", f"fork_sha is not an ancestor of head_sha; pushed {branch} for review"
            )
        start, already = self.cumulative_from(req)
        if already:
            sha = self.landed_heads.get((session, head)) or self.fetch_base(base)
            return self._landed(req, sha, f"already landed on {base} as {sha[:7]}", record=False)
        base_tip = self.fetch_base(base)
        mb_proc = git(self.repo, "merge-base", base_tip, head)
        mb = mb_proc.stdout.strip() if mb_proc.returncode == 0 else ""
        if mb and mb == head:
            start = mb
        elif mb and mb != start and not self._anc(mb, start):
            return self.conflict(
                req,
                "held",
                f"it contains {base} up to {mb[:7]}, newer than {start[:7]} (a merge, a fast-forward or a hand "
                f"landing); such branches are not landed automatically; pushed {branch} (redo the work in a new "
                "chat, or land the branch by hand)",
            )
        perr = ""
        base_sha = ""
        for _attempt in (1, 2):
            base_sha = self.fetch_base(base)
            if not base_sha:
                return self.answer(req, "error", message=f"origin/{base} not found after fetch")
            merged = git(
                self.repo, "merge-tree", "--write-tree", "--name-only", "--no-messages",
                f"--merge-base={start}", base_sha, head,
            )
            if merged.returncode not in (0, 1):
                return self.answer(req, "error", message=f"could not build the squash of {start[:7]}..{head[:7]} on {base}")
            lines = merged.stdout.splitlines()
            tree = lines[0].strip() if lines else ""
            if merged.returncode == 1:
                files = ",".join([line for line in lines[1:] if line][:5])
                return self.conflict(
                    req,
                    "merge",
                    f"does not merge cleanly into {base}" + (f" ({files})" if files else "") + f"; pushed {branch}",
                    base_sha=base_sha,
                    from_sha=start,
                )
            if tree == git(self.repo, "rev-parse", f"{base_sha}^{{tree}}").stdout.strip():
                return self._landed(req, base_sha, f"already on {base}, nothing new to land ({base} at {base_sha[:7]})")
            msg = git(self.repo, "log", "-1", "--format=%B", head).stdout
            new = git(self.repo, "commit-tree", tree, "-p", base_sha, "-F", "-", input_text=msg, env=LANDER_ID).stdout.strip()
            if not new:
                return self.answer(req, "error", message="commit-tree failed")
            pushed = git(self.repo, "push", "--quiet", "--no-verify", "origin", f"{new}:refs/heads/{base}")
            if pushed.returncode == 0:
                return self._landed(req, new, f"landed {new[:7]} on {base}")
            perr = (pushed.stderr.strip().splitlines() or [""])[-1][:160]
        return self.conflict(
            req,
            "push",
            f"push to {base} failed twice" + (f" ({perr})" if perr else "") + f"; pushed {branch}",
            base_sha=base_sha,
            from_sha=start,
        )
