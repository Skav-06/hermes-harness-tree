"""Planner-driven Executor fan-out: split one task into parallel work packages.

With ``exec_fanout: auto`` the Planner may end its plan with one fenced block::

    ```harness-packages
    [{"name": "ui", "goal": "...", "files": ["app/ui/**"]},
     {"name": "api", "goal": "...", "files": ["app/api/*.py", "app/api/new_route.py"]}]
    ```

When the block is valid (JSON, 2..``exec_fanout_max`` packages, every package owns
at least one path, and no path belongs to two packages) the orchestrator runs one
Executor per package in parallel, each in its own temporary git worktree, and merges
their patches back. Anything else falls back to the single Executor.

File patterns are repo-relative. ``*`` and ``?`` stay inside one directory, ``**``
crosses directories, and a pattern that names a directory owns everything below it.
Square brackets are literal characters (Next.js / SvelteKit route folders such as
``app/[id]/page.tsx``), never character classes.
Overlap is checked by expanding every pattern against ``git ls-files`` (tracked plus
untracked, non-ignored files) and by treating literal paths of files that do not
exist yet as-is. Two globs are also compared segment by segment and count as
overlapping unless they are provably disjoint (a fixed directory, prefix or suffix that
differs), so ``gen/*.ts`` vs ``gen/**`` and ``src/**/*.test.ts`` vs ``src/components/**``
clash even before any of their files exist.

This module is pure parsing and git listing; ``pipeline.py`` decides when to use it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import landing

FENCE_TAG = "harness-packages"
MAX_PACKAGES_LIMIT = 16
_MAX_NAME_CHARS = 40
_MAX_GOAL_CHARS = 1500
_MAX_PATTERNS_PER_PACKAGE = 100
_GLOB_CHARS = frozenset("*?")

_BLOCK_RE = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*" + re.escape(FENCE_TAG) + r"[ \t]*\n"
    r"(?P<body>.*?)"
    r"^[ \t]*(?P=fence)[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_OPEN_RE = re.compile(
    r"^[ \t]*(?:`{3,}|~{3,})[ \t]*" + re.escape(FENCE_TAG) + r"[ \t]*$",
    re.MULTILINE,
)


def _has_glob(pattern: str) -> bool:
    return any(ch in _GLOB_CHARS for ch in pattern)


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a repo-relative glob; a match on a directory also owns everything below it."""
    out: list[str] = []
    i, n = 0, len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "*":
            j = i
            while j < n and pattern[j] == "*":
                j += 1
            if j - i >= 2:
                if j < n and pattern[j] == "/":
                    out.append("(?:.*/)?")  # `**/` = zero or more directories
                    j += 1
                else:
                    out.append(".*")
            else:
                out.append("[^/]*")
            i = j
            continue
        if ch == "?":
            out.append("[^/]")
            i += 1
            continue
        out.append(re.escape(ch))  # everything else, `[` and `]` included, is literal
        i += 1
    return re.compile("".join(out) + r"(?:/.*)?\Z", re.DOTALL)


def _segment_fixed_ends(segment: str) -> tuple[str, str]:
    """Literal text before the first and after the last wildcard of one path segment."""
    first = min((segment.index(ch) for ch in "*?" if ch in segment), default=len(segment))
    last = max((segment.rindex(ch) for ch in "*?" if ch in segment), default=-1)
    return segment[:first], segment[last + 1 :]


def _segments_disjoint(first: str, second: str) -> bool:
    """True when no single path segment can match both segment patterns (``**`` excluded)."""
    if not _has_glob(first) and not _has_glob(second):
        return first != second
    prefix_a, suffix_a = _segment_fixed_ends(first)
    prefix_b, suffix_b = _segment_fixed_ends(second)
    if not (prefix_a.startswith(prefix_b) or prefix_b.startswith(prefix_a)):
        return True
    if not (suffix_a.endswith(suffix_b) or suffix_b.endswith(suffix_a)):
        return True
    return False


def globs_may_overlap(first: str, second: str) -> bool:
    """Conservative glob-vs-glob check: False only when no path can belong to both.

    A path owned by a pattern has its leading segments matched one by one (a matched
    directory owns everything below it), so comparing the segments before the first ``**``
    position by position is sound. Anything not provably disjoint counts as an overlap.
    """
    for seg_a, seg_b in zip(first.split("/"), second.split("/")):
        if "**" in seg_a or "**" in seg_b:
            return True
        if _segments_disjoint(seg_a, seg_b):
            return False
    return True


@dataclass
class WorkPackage:
    """One independent slice of the plan, owned by exactly one parallel Executor."""

    name: str
    goal: str
    files: tuple[str, ...]
    _matchers: list[re.Pattern[str]] = field(default_factory=list, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._matchers = [_glob_to_regex(pattern) for pattern in self.files]

    def matches(self, path: str) -> bool:
        cleaned = path.strip().strip('"')
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        return any(matcher.match(cleaned) for matcher in self._matchers)

    @property
    def literal_paths(self) -> list[str]:
        return [pattern for pattern in self.files if not _has_glob(pattern)]

    @property
    def glob_patterns(self) -> list[str]:
        return [pattern for pattern in self.files if _has_glob(pattern)]


def extract_block(plan_text: str) -> tuple[str | None, str]:
    """Return ``(body, "")`` for one block, ``(None, "")`` for none, ``(None, why)`` if malformed."""
    text = (plan_text or "").replace("\r\n", "\n")
    blocks = list(_BLOCK_RE.finditer(text))
    if len(blocks) > 1:
        return None, f"found {len(blocks)} {FENCE_TAG} blocks, expected one"
    if blocks:
        return blocks[0].group("body"), ""
    if _OPEN_RE.search(text):
        return None, f"the {FENCE_TAG} block is not closed"
    return None, ""


def _normalize_pattern(raw: object) -> tuple[str, str]:
    if not isinstance(raw, str):
        return "", f"file entries must be strings, got {type(raw).__name__}"
    pattern = raw.strip().replace("\\", "/")
    while pattern.startswith("./"):
        pattern = pattern[2:]
    pattern = re.sub(r"/{2,}", "/", pattern).rstrip("/")
    if pattern in {"", "."}:
        return "**", ""
    if pattern.startswith("/") or re.match(r"^[A-Za-z]:", pattern):
        return "", f"absolute path {raw!r} (use repo-relative paths)"
    parts = pattern.split("/")
    if ".." in parts:
        return "", f"path {raw!r} leaves the repository"
    if parts[0] in {".git", landing.HARNESS_DIR_NAME}:
        return "", f"path {raw!r} is reserved"
    return pattern, ""


def _clean_name(raw: object) -> str:
    text = str(raw or "").strip()
    text = re.sub(r"[^A-Za-z0-9 _.+-]+", "-", text)
    text = re.sub(r"\s+", " ", text).strip(" -.")
    return text[:_MAX_NAME_CHARS].strip(" -.")


def parse_packages(body: str, max_packages: int) -> tuple[list[WorkPackage], str]:
    """Validate the block body; return ``(packages, "")`` or ``([], reason)``."""
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        return [], f"{FENCE_TAG} block is not valid JSON ({exc.msg} at line {exc.lineno} col {exc.colno})"
    if isinstance(data, dict) and isinstance(data.get("packages"), list):
        data = data["packages"]
    if not isinstance(data, list):
        return [], f"{FENCE_TAG} block must be a JSON list of packages"
    limit = max(2, min(int(max_packages), MAX_PACKAGES_LIMIT))
    if not 2 <= len(data) <= limit:
        return [], f"{len(data)} package(s) listed; fan-out needs 2-{limit}"

    packages: list[WorkPackage] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(data):
        label = f"package #{idx + 1}"
        if not isinstance(item, dict):
            return [], f"{label} is not a JSON object"
        name = _clean_name(item.get("name"))
        if not name:
            return [], f"{label} has no name"
        label = f"package '{name}'"
        if name.lower() in seen_names:
            return [], f"two packages are named '{name}'"
        seen_names.add(name.lower())
        goal_raw = item.get("goal")
        goal = " ".join(str(goal_raw).split()) if goal_raw is not None else ""
        if not goal:
            return [], f"{label} has no goal"
        raw_files = item.get("files")
        if isinstance(raw_files, str):
            raw_files = [raw_files]
        if not isinstance(raw_files, list) or not raw_files:
            return [], f"{label} lists no files"
        if len(raw_files) > _MAX_PATTERNS_PER_PACKAGE:
            return [], f"{label} lists more than {_MAX_PATTERNS_PER_PACKAGE} file patterns"
        files: list[str] = []
        for raw in raw_files:
            pattern, err = _normalize_pattern(raw)
            if err:
                return [], f"{label}: {err}"
            if pattern not in files:
                files.append(pattern)
        try:
            packages.append(WorkPackage(name=name, goal=goal[:_MAX_GOAL_CHARS], files=tuple(files)))
        except re.error as exc:
            return [], f"{label}: a file pattern could not be compiled ({exc})"
    return packages, ""


def list_repo_files(cwd: Path) -> list[str] | None:
    """Tracked plus untracked, non-ignored files in ``cwd`` (``None`` if git fails)."""
    proc = landing.run_git(cwd, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if proc.returncode != 0:
        return None
    files = []
    for entry in proc.stdout.split("\0"):
        if entry and not landing._is_harness_path(entry):
            files.append(entry)
    return sorted(set(files))


def find_overlap(packages: list[WorkPackage], repo_files: list[str]) -> str:
    """Return a reason naming the first shared path, or "" when all packages are disjoint."""
    owned: list[set[str]] = []
    for pkg in packages:
        paths = {path for path in repo_files if pkg.matches(path)}
        paths.update(pkg.literal_paths)
        owned.append(paths)

    for i, first in enumerate(packages):
        for j in range(i + 1, len(packages)):
            second = packages[j]
            for path in sorted(owned[i]):
                if second.matches(path):
                    return f"packages '{first.name}' and '{second.name}' overlap on {path}"
            for path in sorted(owned[j]):
                if first.matches(path):
                    return f"packages '{first.name}' and '{second.name}' overlap on {path}"
            for pattern_a in first.glob_patterns:
                for pattern_b in second.glob_patterns:
                    if globs_may_overlap(pattern_a, pattern_b):
                        return f"packages '{first.name}' and '{second.name}' overlap ({pattern_a} vs {pattern_b})"
    return ""


def plan_packages(plan_text: str, cwd: Path, max_packages: int) -> tuple[list[WorkPackage], str]:
    """Packages to fan out to: ``(pkgs, "")``; ``([], "")`` = no block; ``([], why)`` = rejected."""
    body, err = extract_block(plan_text)
    if err:
        return [], err
    if body is None:
        return [], ""
    packages, err = parse_packages(body, max_packages)
    if err:
        return [], err
    if not (cwd / ".git").exists():
        return [], f"{cwd} is not a git repository"
    repo_files = list_repo_files(cwd)
    if repo_files is None:
        return [], f"git ls-files failed in {cwd}"
    err = find_overlap(packages, repo_files)
    if err:
        return [], err
    return packages, ""


def out_of_scope(package: WorkPackage, changed_files: list[str]) -> list[str]:
    return [path for path in changed_files if path and not package.matches(path)]


def planner_instructions(step: int, max_packages: int) -> list[str]:
    limit = max(2, min(int(max_packages), MAX_PACKAGES_LIMIT))
    return [
        f"{step}. Parallel work packages (optional). Only if the work genuinely splits into 2-{limit} "
        "independent parts that touch DISJOINT files (for example UI vs backend vs tests) and can be "
        "built at the same time without seeing each other's changes, end your plan with ONE fenced "
        "block in exactly this form:",
        f"```{FENCE_TAG}",
        '[{"name": "ui", "goal": "Build the settings panel", "files": ["app/ui/settings/**", "app/ui/settings_panel.py"]},',
        ' {"name": "backend", "goal": "Add the settings API", "files": ["app/api/settings.py", "tests/test_settings_api.py"]}]',
        "```",
        "   Each package then gets its own Executor, all running in parallel; each one sees the whole plan "
        "but may only create or edit its own files. Rules: valid JSON (double quotes, no comments, no "
        "trailing commas); short unique names; `files` are repo-relative paths or globs (`*` stays in one "
        "directory, `**` crosses directories, a directory owns everything below it, square brackets are "
        "literal so route folders like `app/[id]/page.tsx` are fine) and new files are "
        "listed by their exact path; no path may belong to two packages, so shared files (configs, "
        "lockfiles, registries, shared types) go to exactly one package. Spell out every interface the "
        "packages share (names, signatures, routes, data shapes) in the plan so each side builds to it. "
        "If the work is small or does not split cleanly, leave the block out and a single Executor "
        "does everything.",
    ]


def branch_preamble(package: WorkPackage, index: int, packages: list[WorkPackage], stage_name: str) -> str:
    total = len(packages)
    lines = [
        f"You are parallel branch '{package.name}' in stage '{stage_name}': the Executor for work "
        f"package {index + 1} of {total}.",
        f"{total} Executors are implementing this plan at the same time, one work package each, every "
        "one in its own temporary git worktree; the harness merges all of them afterwards.",
        "",
        f"Your work package: {package.name}",
        f"Goal: {package.goal}",
        "Your files (create, edit or delete ONLY paths matching these repo-relative paths/globs):",
    ]
    lines.extend(f"- {pattern}" for pattern in package.files)
    lines.append("Owned by the other Executors (do NOT create, edit or delete these):")
    for other in packages:
        if other is not package:
            lines.append(f"- {other.name}: {', '.join(other.files)}")
    lines.extend(
        [
            "Implement only your package; the full plan below is context for how your part fits, "
            "so skip the other packages' steps. You will not see the other Executors' changes: build "
            "to the interfaces the plan defines.",
            "If your part needs a change outside your files, do not make it: name it in your final "
            "summary so the Reviewer can make it.",
        ]
    )
    return "\n".join(lines)


def reviewer_summary_header(
    packages: list[WorkPackage],
    *,
    failed: list[str],
    apply_errors: list[str],
    stray: dict[str, list[str]],
) -> str:
    lines = [
        f"Fan-out: {len(packages)} parallel Executors, one per work package, each in its own temporary "
        "worktree; their patches were merged into this worktree:",
    ]
    for pkg in packages:
        lines.append(f"- {pkg.name}: {pkg.goal} (files: {', '.join(pkg.files)})")
    if failed:
        lines.append(
            "⚠ Package Executors that FAILED (their part is missing; implement it): " + "; ".join(failed)
        )
    if apply_errors:
        lines.append(
            "⚠ Patches that did NOT merge cleanly (look for conflict markers or missing changes): "
            + "; ".join(apply_errors)
        )
    if stray:
        lines.append(
            "⚠ Edits outside a package's own files (check they fit together): "
            + "; ".join(f"{name}: {', '.join(paths)}" for name, paths in stray.items())
        )
    return "\n".join(lines)
