"""Streaming markdown sanitizer for Hermes Desktop output & inline workspace images.

Hermes Desktop's markdown renderer (`apps/desktop/src/lib/media.ts`):
- Converts any non-media local markdown link (`file:///...`, `/workspace/...`, `./...`)
  into a full-width block file-attachment card (`[filename] [Download] [Preview unavailable]`),
  shattering inline prose whenever a CLI emits Antigravity/Codex-style `file://` links.
- Natively renders `data:image/...;base64,...` and `http(s)://...` URLs inline via
  `isInlineMediaSrc` without needing the host gateway to resolve container `/workspace/...` paths.

`MarkdownStreamSanitizer` runs incrementally over SSE content chunks (0ms latency on normal
text, buffering only active `[...](...)` spans) to:
1. Convert non-image local/container file links `[cdp.py](file:///workspace/v3/cdp.py)` into
   clean inline code `` `cdp.py` ``.
2. Inline workspace image embeds `![Logo](file:///workspace/v3/.../icon-512.png)` as
   `![Logo](data:image/png;base64,...)` (strictly confined inside the configured workspace root
   and capped at 4 MiB) so images display live in Hermes Desktop over SSH.
3. Preserve external `https://`/`http://` links, fenced code blocks, and inline code verbatim.
"""

from __future__ import annotations

import base64
import re
import urllib.parse
from pathlib import Path

IMAGE_MIMES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
}

AV_EXTS: frozenset[str] = frozenset(
    {
        ".mp4",
        ".mov",
        ".webm",
        ".mkv",
        ".avi",
        ".mp3",
        ".wav",
        ".ogg",
        ".opus",
        ".m4a",
        ".flac",
    }
)

_LOCAL_TARGET_RE = re.compile(r"^(?:file:|/(?!/)|~[/\\]|\.{1,2}[/\\])", re.IGNORECASE)
_TITLE_SPLIT_RE = re.compile(r'^(.+?)\s+(?:"[^"]*"|\'[^\']*\')\s*$')
_MAX_LINK_BUFFER = 2048


class MarkdownStreamSanitizer:
    """Stateful streaming sanitizer for assistant markdown content."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        host_workspace_map: tuple[str, str] | None = ("/workspace", "/srv/javy-dev/dev"),
        max_inline_image_bytes: int = 4 * 1024 * 1024,
        extra_roots: tuple[Path, ...] | list[Path] = (),
    ) -> None:
        self._workspace_dir = Path(workspace_dir)
        resolved_ws = self._workspace_dir.resolve()
        roots: list[Path] = [resolved_ws]
        if resolved_ws.name == "v3" and resolved_ws.parent != resolved_ws:
            roots.append(resolved_ws.parent)
        # e.g. the per-chat worktree root, where isolated chats save their screenshots
        for extra in extra_roots:
            try:
                roots.append(Path(extra).resolve())
            except OSError:
                continue
        self._allowed_roots: tuple[Path, ...] = tuple(roots)
        self._host_workspace_map = host_workspace_map
        self._max_inline_image_bytes = max(0, int(max_inline_image_bytes))

        # Line / fence / inline-code tracking
        self._at_line_start: bool = True
        self._line_prefix: str = ""
        self._in_fence: bool = False
        self._fence_char: str = ""
        self._fence_len: int = 0
        self._in_inline_code: bool = False

        # Candidate link state: IDLE | BANG | LABEL | AFTER_LABEL | TARGET
        self._state: str = "IDLE"
        self._buf: str = ""
        self._label_end: int = -1
        self._bracket_depth: int = 0
        self._paren_depth: int = 0
        self._escape: bool = False

    def _map_host_path(self, container_path: str) -> str:
        if not self._host_workspace_map:
            return container_path
        src_prefix, dst_prefix = self._host_workspace_map
        src_norm = src_prefix.rstrip("/")
        dst_norm = dst_prefix.rstrip("/")
        if container_path == src_norm:
            return dst_norm
        if container_path.startswith(src_norm + "/"):
            return dst_norm + container_path[len(src_norm) :]
        return container_path

    def _is_within_workspace(self, resolved_path: Path) -> bool:
        if resolved_path.name.startswith(".env"):
            return False
        for root in self._allowed_roots:
            try:
                if resolved_path.is_relative_to(root):
                    return True
            except ValueError:
                continue
        return False

    @staticmethod
    def _clean_code_label(label: str, fallback: str) -> str:
        cleaned = label.strip()
        while len(cleaned) >= 2 and cleaned.startswith("`") and cleaned.endswith("`"):
            cleaned = cleaned[1:-1].strip()
        return cleaned or fallback

    def _transform_link(self, raw_match: str, label_end: int) -> str:
        is_bang = raw_match.startswith("!")
        label_start = 2 if is_bang else 1
        label = raw_match[label_start:label_end]
        raw_target = raw_match[label_end + 2 : -1].strip()
        if not raw_target:
            return raw_match

        if raw_target.startswith("<") and ">" in raw_target:
            url_part = raw_target[1 : raw_target.index(">")].strip()
        else:
            title_m = _TITLE_SPLIT_RE.match(raw_target)
            url_part = title_m.group(1).strip() if title_m else raw_target

        if not url_part or not _LOCAL_TARGET_RE.match(url_part):
            return raw_match

        clean_url = re.split(r"[?#]", url_part, maxsplit=1)[0]
        if clean_url.lower().startswith("file:"):
            parsed = urllib.parse.urlparse(clean_url)
            if parsed.netloc and parsed.netloc.lower() != "localhost":
                clean_lbl = self._clean_code_label(label, Path(parsed.path).name or "file")
                return f"`{clean_lbl}`"
            raw_fs_path = urllib.parse.unquote(parsed.path)
        else:
            raw_fs_path = urllib.parse.unquote(clean_url)

        if not raw_fs_path:
            return raw_match

        candidate_path = Path(raw_fs_path)
        fs_path = candidate_path if candidate_path.is_absolute() else (self._workspace_dir / candidate_path)
        ext = fs_path.suffix.lower()

        if is_bang and ext in IMAGE_MIMES:
            try:
                real = fs_path.resolve()
            except OSError:
                real = None

            if real is not None and self._is_within_workspace(real):
                if real.is_file():
                    try:
                        size = real.stat().st_size
                        if size <= self._max_inline_image_bytes:
                            encoded = base64.b64encode(real.read_bytes()).decode("ascii")
                            return f"![{label}](data:{IMAGE_MIMES[ext]};base64,{encoded})"
                    except OSError:
                        pass
                mapped = self._map_host_path(str(real))
                return f"![{label}](file://{mapped})"

            # Outside workspace root or invalid path: never leak host bytes or emit a broken card.
            clean_lbl = self._clean_code_label(label, fs_path.name or "image")
            return f"`{clean_lbl}`"

        if is_bang and ext in AV_EXTS:
            try:
                real = fs_path.resolve()
            except OSError:
                real = None
            if real is not None and self._is_within_workspace(real):
                mapped = self._map_host_path(str(real))
                return f"![{label}](file://{mapped})"
            clean_lbl = self._clean_code_label(label, fs_path.name or "media")
            return f"`{clean_lbl}`"

        clean_lbl = self._clean_code_label(label, fs_path.name or raw_fs_path)
        return f"`{clean_lbl}`"

    def _emit_fence_check_char(self, ch: str, out: list[str]) -> bool:
        """Handle line-start fence markers. Returns True if char was consumed here."""
        if not self._at_line_start:
            if ch == "\n":
                self._at_line_start = True
                self._in_inline_code = False
            return False

        if not self._line_prefix:
            if ch in (" ", "\t", "`", "~"):
                self._line_prefix = ch
                return True
            self._at_line_start = (ch == "\n")
            if ch == "\n":
                self._in_inline_code = False
            return False

        # We already have a pending line_prefix of leading spaces/tabs and/or fence chars.
        stripped = self._line_prefix.lstrip(" \t")
        lead_len = len(self._line_prefix) - len(stripped)

        if not stripped:
            if ch in (" ", "\t") and lead_len < 3:
                self._line_prefix += ch
                return True
            if ch in ("`", "~"):
                self._line_prefix += ch
                return True
            # Not a fence line; release prefix and let caller handle ch.
            out.append(self._line_prefix)
            self._line_prefix = ""
            self._at_line_start = (ch == "\n")
            if ch == "\n":
                self._in_inline_code = False
            return False

        fch = stripped[0]
        if ch == fch and len(stripped) < 16:
            self._line_prefix += ch
            return True

        # Fence char run ended; decide if it opens or closes a fenced block.
        if len(stripped) >= 3:
            if not self._in_fence:
                self._in_fence = True
                self._fence_char = fch
                self._fence_len = len(stripped)
                self._in_inline_code = False
                out.append(self._line_prefix)
                self._line_prefix = ""
                self._at_line_start = (ch == "\n")
                out.append(ch)
                return True
            if fch == self._fence_char and len(stripped) >= self._fence_len:
                if ch in (" ", "\t", "\r"):
                    self._line_prefix += ch
                    return True
                if ch == "\n":
                    self._in_fence = False
                    self._fence_char = ""
                    self._fence_len = 0
                    out.append(self._line_prefix)
                    self._line_prefix = ""
                    out.append(ch)
                    self._at_line_start = True
                    return True
            # Inside fence, line didn't close the fence.
            out.append(self._line_prefix)
            self._line_prefix = ""
            out.append(ch)
            self._at_line_start = (ch == "\n")
            return True

        # Fewer than 3 fence chars (e.g. inline `code` at start of line).
        prefix = self._line_prefix
        self._line_prefix = ""
        self._at_line_start = False
        if self._in_fence:
            out.append(prefix)
            out.append(ch)
            if ch == "\n":
                self._at_line_start = True
            return True

        # Replay prefix characters through normal IDLE state so inline backticks toggle cleanly.
        for pch in prefix:
            if pch == "`":
                self._in_inline_code = not self._in_inline_code
            out.append(pch)
        return False

    def feed(self, chunk: str) -> str:
        """Process the next content chunk and return sanitized text ready to stream."""
        if not chunk:
            return ""
        out: list[str] = []
        idx = 0
        n = len(chunk)

        while idx < n:
            ch = chunk[idx]
            idx += 1

            if self._state == "IDLE":
                if self._emit_fence_check_char(ch, out):
                    continue

                if self._in_fence:
                    out.append(ch)
                    if ch == "\n":
                        self._at_line_start = True
                    continue

                if ch == "\n":
                    self._at_line_start = True
                    self._in_inline_code = False
                    out.append(ch)
                    continue

                if ch == "`":
                    self._in_inline_code = not self._in_inline_code
                    out.append(ch)
                    continue

                if self._in_inline_code:
                    out.append(ch)
                    continue

                if ch == "!":
                    self._state = "BANG"
                    self._buf = "!"
                    continue

                if ch == "[":
                    self._state = "LABEL"
                    self._buf = "["
                    self._bracket_depth = 1
                    continue

                out.append(ch)
                continue

            if self._state == "BANG":
                if ch == "[":
                    self._state = "LABEL"
                    self._buf = "!["
                    self._bracket_depth = 1
                    continue
                out.append(self._buf)
                self._buf = ""
                self._state = "IDLE"
                idx -= 1
                continue

            if self._state == "LABEL":
                if ch == "\n" or len(self._buf) >= _MAX_LINK_BUFFER:
                    out.append(self._buf)
                    self._buf = ""
                    self._state = "IDLE"
                    idx -= 1
                    continue
                self._buf += ch
                if ch == "[":
                    self._bracket_depth += 1
                elif ch == "]":
                    self._bracket_depth -= 1
                    if self._bracket_depth == 0:
                        self._label_end = len(self._buf) - 1
                        self._state = "AFTER_LABEL"
                continue

            if self._state == "AFTER_LABEL":
                if ch == "(":
                    self._buf += "("
                    self._paren_depth = 1
                    self._escape = False
                    self._state = "TARGET"
                    continue
                out.append(self._buf)
                self._buf = ""
                self._label_end = -1
                self._state = "IDLE"
                idx -= 1
                continue

            if self._state == "TARGET":
                if ch == "\n" or len(self._buf) >= _MAX_LINK_BUFFER:
                    out.append(self._buf)
                    self._buf = ""
                    self._label_end = -1
                    self._state = "IDLE"
                    idx -= 1
                    continue
                self._buf += ch
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == "(":
                    self._paren_depth += 1
                elif ch == ")":
                    self._paren_depth -= 1
                    if self._paren_depth == 0:
                        out.append(self._transform_link(self._buf, self._label_end))
                        self._buf = ""
                        self._label_end = -1
                        self._state = "IDLE"
                continue

        return "".join(out)

    def flush(self) -> str:
        """Flush any buffered partial tokens at end-of-stream."""
        parts: list[str] = []
        if self._line_prefix:
            parts.append(self._line_prefix)
            self._line_prefix = ""
        if self._buf:
            parts.append(self._buf)
            self._buf = ""
        self._label_end = -1
        self._state = "IDLE"
        return "".join(parts)


def sanitize_markdown_text(
    text: str,
    workspace_dir: Path,
    *,
    host_workspace_map: tuple[str, str] | None = ("/workspace", "/srv/javy-dev/dev"),
    max_inline_image_bytes: int = 4 * 1024 * 1024,
) -> str:
    """One-shot helper around `MarkdownStreamSanitizer`."""
    sanitizer = MarkdownStreamSanitizer(
        workspace_dir,
        host_workspace_map=host_workspace_map,
        max_inline_image_bytes=max_inline_image_bytes,
    )
    return sanitizer.feed(text) + sanitizer.flush()


__all__ = [
    "AV_EXTS",
    "IMAGE_MIMES",
    "MarkdownStreamSanitizer",
    "sanitize_markdown_text",
]
