"""Canonical inline citation formatting, prompt rules, and provenance mapping."""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Final

from ai.shared.contracts.agent_spec import CitationItem

CITATION_INSTRUCTIONS: Final[str] = (
    "Cite supporting evidence inline immediately after a claim using the exact marker syntax "
    "[[cite:N]] matching the [cite:N] labels below (for example [[cite:1]] or [[cite:1]][[cite:2]]). "
    "Cite sparingly: place one [[cite:N]] at the end of a paragraph or bullet group that shares "
    "the same source and page rather than repeating the same marker on every consecutive sub-bullet; "
    "only repeat when switching to a different source/page or highlighting an independent metric. "
    "Never use plain [N] brackets for evidence citations, and never group multiple numbers inside "
    "one marker like [[cite:1, 2]]. Never append a separate 'References', 'Sources', or "
    "'Bibliography' section at the end of your response and never paste raw source URLs alongside "
    "[[cite:N]] markers (unless the user explicitly asks for URLs or BibTeX), because [[cite:N]] "
    "already renders interactive source cards inline. Never mention internal passage, chunk, or "
    "reference numbers in your prose (for example never say 'passages [1], [3] only list "
    "references'). Silently ignore irrelevant excerpts; if a detail is missing from the evidence, "
    "state naturally what is not covered without citing passage indices."
)

_CANONICAL_CITE_RE: Final[re.Pattern[str]] = re.compile(
    r"\[{1,2}cite:\s*(\d+(?:\s*,\s*\d+)*)\s*\]{1,2}",
    re.IGNORECASE,
)
_LEGACY_CITE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w\[`\\])\[(\d+)\](?![\(\w\]`])"
)
_CODE_SPAN_RE: Final[re.Pattern[str]] = re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL)
_BIB_LINE_RE: Final[re.Pattern[str]] = re.compile(r"^\s*\[\d+\]\s+\S+", re.MULTILINE)
_TRAILING_OPEN_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<[a-zA-Z/][^>]*$")
_BR_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<br\s*/?>", re.IGNORECASE)
_INLINE_HTML_RE: Final[re.Pattern[str]] = re.compile(
    r"</?(?:b|i|em|strong|sup|sub|span|p|div|code)\b[^>]*>",
    re.IGNORECASE,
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


def format_evidence_tag(index: int) -> str:
    """Format the numbered evidence block prefix injected into synthesis prompts."""
    return f"[cite:{index}]"


def format_citation_snippet(raw_text: str, *, max_chars: int = 280) -> str:
    """Normalize HTML/table/heading artifacts and truncate cleanly at sentence or word boundaries."""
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

        no_heading = _HEADING_PREFIX_RE.sub("", stripped)
        normalized_line = _MULTI_SPACE_RE.sub(" ", no_heading).strip()
        if normalized_line:
            cleaned_lines.append(normalized_line)

    cleaned = "\n".join(cleaned_lines).strip()
    cleaned = _GLUED_SECTION_PREFIX_RE.sub("", cleaned).strip()
    if not cleaned or max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned

    budget = max(1, max_chars - 1)
    window = cleaned[:budget]

    # Prefer ending cleanly at a complete sentence in the second half of the budget.
    sentence_ends = [m.end() for m in _SENTENCE_END_RE.finditer(window)]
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


_DEFAULT_SENTINEL: Final[str] = "\ufffe"
_SENTINEL_COLLAPSE_RE: Final[re.Pattern[str]] = re.compile(
    rf"{_DEFAULT_SENTINEL}(?:[ \t]*{_DEFAULT_SENTINEL})+"
)
_SENTINEL_BEFORE_PUNCT_RE: Final[re.Pattern[str]] = re.compile(
    rf"[ \t]+{_DEFAULT_SENTINEL}(?=[,.;:!?)])"
)
_SENTINEL_BETWEEN_SPACES_RE: Final[re.Pattern[str]] = re.compile(
    rf"[ \t]+{_DEFAULT_SENTINEL}[ \t]+"
)
_SENTINEL_LINE_START_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:(?<=^)|(?<=\n)){_DEFAULT_SENTINEL}[ \t]+"
)


def _collapse_sentinel_spaces(text: str, sentinel: str) -> str:
    if sentinel == _DEFAULT_SENTINEL:
        collapsed = _SENTINEL_COLLAPSE_RE.sub(sentinel, text)
        collapsed = _SENTINEL_BEFORE_PUNCT_RE.sub("", collapsed)
        collapsed = _SENTINEL_BETWEEN_SPACES_RE.sub(" ", collapsed)
        collapsed = _SENTINEL_LINE_START_RE.sub("", collapsed)
        return collapsed.replace(sentinel, "")
    escaped = re.escape(sentinel)
    collapsed = re.sub(rf"{escaped}(?:[ \t]*{escaped})+", sentinel, text)
    collapsed = re.sub(rf"[ \t]+{escaped}(?=[,.;:!?)])", "", collapsed)
    collapsed = re.sub(rf"[ \t]+{escaped}[ \t]+", " ", collapsed)
    collapsed = re.sub(rf"(?:(?<=^)|(?<=\n)){escaped}[ \t]+", "", collapsed)
    return collapsed.replace(sentinel, "")


def _rewrite_citation_markers(
    answer_text: str,
    resolver: Callable[[int], int | None],
) -> str:
    sentinel = "\ufffe"
    while sentinel in answer_text:
        sentinel += "_"
    removed_any = False

    def _replace_match(match: re.Match[str]) -> str:
        nonlocal removed_any
        tags: list[str] = []
        for raw_num in match.group(1).split(","):
            num_str = raw_num.strip()
            if not num_str.isdigit():
                continue
            resolved = resolver(int(num_str))
            if resolved is not None:
                tags.append(f"[[cite:{resolved}]]")
        if tags:
            return "".join(tags)
        removed_any = True
        return sentinel

    rewritten = _CANONICAL_CITE_RE.sub(_replace_match, answer_text)
    return _collapse_sentinel_spaces(rewritten, sentinel) if removed_any else rewritten


def remap_citation_markers(answer_text: str, index_map: Mapping[int, int]) -> str:
    """Rewrite local `[[cite:K]]` markers in `answer_text` to global indices via `index_map`."""
    if not answer_text or not _CANONICAL_CITE_RE.search(answer_text):
        return answer_text
    return _rewrite_citation_markers(answer_text, index_map.get)


def sanitize_citation_markers(
    answer_text: str,
    *,
    valid_indices: frozenset[int],
) -> tuple[str, int, int]:
    """Normalize grouped `[[cite:1, 2]]` tags and strip phantom/out-of-bounds `[[cite:N]]` markers.

    Only collapses horizontal double-spaces at the exact positions where phantom markers were
    removed so code blocks, indentation, and Markdown tables stay byte-for-byte intact.
    Returns `(cleaned_text, valid_marker_count, stripped_phantom_count)`.
    """
    if not answer_text:
        return answer_text, 0, 0

    valid_count = 0
    phantom_count = 0

    def _resolve(idx: int) -> int | None:
        nonlocal valid_count, phantom_count
        if idx in valid_indices:
            valid_count += 1
            return idx
        phantom_count += 1
        return None

    cleaned = _rewrite_citation_markers(answer_text, _resolve)
    return cleaned, valid_count, phantom_count


def extract_cited_indices(
    answer_text: str,
    *,
    max_index: int,
    allow_legacy_fallback: bool = True,
) -> list[int]:
    """Extract unique 1-based cited indices in first-appearance order.

    Prefers canonical ``[[cite:N]]`` markers so paper bibliography numbers such as ``[9]``
    are never misidentified. When ``allow_legacy_fallback`` is True, falls back to standalone
    prose ``[N]`` outside code blocks and bibliography reference lines only if zero canonical
    markers exist anywhere in ``answer_text``.
    """
    if max_index <= 0 or not answer_text:
        return []

    cited: list[int] = []
    seen: set[int] = set()

    canonical_matches = list(_CANONICAL_CITE_RE.finditer(answer_text))
    if canonical_matches:
        for match in canonical_matches:
            for raw_num in match.group(1).split(","):
                idx = int(raw_num.strip())
                if 1 <= idx <= max_index and idx not in seen:
                    seen.add(idx)
                    cited.append(idx)
        return cited

    if not allow_legacy_fallback:
        return []

    prose_only = _BIB_LINE_RE.sub("", _CODE_SPAN_RE.sub(" ", answer_text))
    for match in _LEGACY_CITE_RE.finditer(prose_only):
        idx = int(match.group(1))
        if 1 <= idx <= max_index and idx not in seen:
            seen.add(idx)
            cited.append(idx)
    return cited


def select_indexed_citations(
    answer_text: str,
    candidates: Sequence[CitationItem],
    *,
    allow_legacy_fallback: bool = True,
) -> list[CitationItem]:
    """Map inline citations to canonical indexed ``CitationItem`` entries."""
    if not candidates:
        return []

    cited_indices = extract_cited_indices(
        answer_text,
        max_index=len(candidates),
        allow_legacy_fallback=allow_legacy_fallback,
    )
    if not cited_indices:
        return []

    return [candidates[idx - 1].model_copy(update={"index": idx}) for idx in cited_indices]


_CITE_BOUND_TAG_RE = re.compile(r"\[\[cite:(\d+)\]\]|\[(\d+)\]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def strip_out_of_range_citations(answer: str, max_index: int) -> tuple[str, tuple[int, ...]]:
    """Strip out-of-range citation indices in O(|answer|) time.

    Returns ``(cleaned_answer, sorted_unique_invalid_indices)``.
    """
    if not answer or max_index < 0:
        return answer, ()
    invalid: list[int] = []

    def _check(match: re.Match[str]) -> str:
        raw = match.group(1) or match.group(2)
        idx = int(raw)
        if 1 <= idx <= max_index:
            return match.group(0)
        invalid.append(idx)
        return ""

    cleaned = _CITE_BOUND_TAG_RE.sub(_check, answer)
    if not invalid:
        return answer, ()
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip(), tuple(sorted(set(invalid)))


def sanitize_citation_bounds(answer: str, max_index: int) -> tuple[str, bool]:
    """Strip out-of-range hallucinated citation indices and return ``(cleaned, all_valid)``."""
    cleaned, invalid = strip_out_of_range_citations(answer, max_index)
    return cleaned, not invalid
