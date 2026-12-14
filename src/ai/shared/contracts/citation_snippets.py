"""Dependency-free citation snippet normalization for contract projections."""

from __future__ import annotations

import re
from typing import Final

_TRAILING_OPEN_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<[a-zA-Z/][^>]*$")
_BR_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<br\s*/?>", re.IGNORECASE)
_INLINE_HTML_RE: Final[re.Pattern[str]] = re.compile(
    r"</?(?:b|i|em|strong|sup|sub|span|p|div|code)\b[^>]*>", re.IGNORECASE
)
_TABLE_SEP_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?::?-{2,}:?\s*\|?)?\s*$"
)
_COL_PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(r"^col\d+$", re.IGNORECASE)
_HEADING_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"^#{1,6}\s+")
_GLUED_SECTION_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:Abstract|Introduction|Background|Objectives?|Methods?|Methodology|Results?|Discussion|Conclusions?)"
    r"(?::\s*|\s+(?=[A-Z]))"
)
_SENTENCE_END_RE: Final[re.Pattern[str]] = re.compile(r"[.!?](?=\s+[A-Z\u00c0-\u1ef90-9])")
_MULTI_SPACE_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]{2,}")


def format_citation_snippet(raw_text: str, *, max_chars: int = 280) -> str:
    """Normalize HTML/table/heading artifacts and truncate at a readable boundary."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""
    text = _TRAILING_OPEN_TAG_RE.sub("", text)
    text = _BR_TAG_RE.sub("; ", text)
    text = _INLINE_HTML_RE.sub("", text)
    cleaned_lines: list[str] = []
    for raw_line in text.split("\n"):
        stripped = raw_line.strip()
        if not stripped or _TABLE_SEP_RE.match(stripped):
            continue
        if "|" in stripped and (stripped.startswith("|") or stripped.endswith("|")):
            cells: list[str] = []
            for cell in stripped.split("|"):
                normalized_cell = _MULTI_SPACE_RE.sub(" ", cell.strip())
                if not normalized_cell or _COL_PLACEHOLDER_RE.match(normalized_cell):
                    continue
                if cells and cells[-1] == normalized_cell:
                    continue
                cells.append(normalized_cell)
            if cells:
                cleaned_lines.append(" · ".join(cells))
            continue
        normalized_line = _MULTI_SPACE_RE.sub(" ", _HEADING_PREFIX_RE.sub("", stripped)).strip()
        if normalized_line:
            cleaned_lines.append(normalized_line)
    cleaned = _GLUED_SECTION_PREFIX_RE.sub("", "\n".join(cleaned_lines).strip()).strip()
    if not cleaned or max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    budget = max(1, max_chars - 1)
    window = cleaned[:budget]
    sentence_ends = [match.end() for match in _SENTENCE_END_RE.finditer(window)]
    if sentence_ends and sentence_ends[-1] >= int(max_chars * 0.55):
        return window[: sentence_ends[-1]].strip()
    cut = max(window.rfind(" "), window.rfind("\n"))
    if cut >= len(window) // 2:
        window = window[:cut]
    last_open = window.rfind("(")
    if last_open > window.rfind(")") and len(window) - last_open <= 40:
        before_paren = window[:last_open].rstrip(".,;:|· \n\t")
        if before_paren:
            window = before_paren
    return window.rstrip(".,;:|·( \n\t") + "…"


__all__ = ["format_citation_snippet"]
