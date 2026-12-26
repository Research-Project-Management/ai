"""Canonical inline citation marker protocol and index mapping."""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Final

from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.citation_integrity import sanitize_citation_markers

CITATION_INSTRUCTIONS: Final[str] = (
    "Cite supporting evidence inline right after claims using exact [[cite:N]] markers matching "
    "[cite:N] labels below (e.g., [[cite:1]] or [[cite:1]][[cite:2]]; never group like [[cite:1, 2]] "
    "and never use plain [N] brackets). Cite sparingly—place one [[cite:N]] per paragraph or bullet "
    "group sharing the same source/page, repeating only when changing source/page or citing a "
    "distinct metric. Place [[cite:N]] markers only in prose outside fenced code blocks (inside "
    "LaTeX code blocks, use standard \\cite{...} commands instead). Never append a 'References'/"
    "'Sources'/'Bibliography' section or paste raw URLs next to [[cite:N]] unless explicitly "
    "requested ([[cite:N]] renders inline source cards). Never mention internal passage, chunk, or "
    "reference numbers in prose; ignore irrelevant excerpts and state missing details naturally "
    "without citing passage indices."
)

_CANONICAL_CITE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\[{1,2}|【)cite:\s*(\d+(?:\s*,\s*\d+)*)\s*(?:\]{1,2}|】)", re.IGNORECASE
)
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


def format_evidence_tag(index: int) -> str:
    """Format the numbered evidence block prefix injected into synthesis prompts."""
    return f"[cite:{index}]"


def _collapse_sentinel_spaces(text: str, sentinel: str) -> str:
    escaped = re.escape(sentinel)
    if sentinel == _DEFAULT_SENTINEL:
        collapsed = _SENTINEL_COLLAPSE_RE.sub(sentinel, text)
        collapsed = _SENTINEL_BEFORE_PUNCT_RE.sub("", collapsed)
        collapsed = _SENTINEL_BETWEEN_SPACES_RE.sub(" ", collapsed)
        collapsed = _SENTINEL_LINE_START_RE.sub("", collapsed)
        return collapsed.replace(sentinel, "")
    collapsed = re.sub(rf"{escaped}(?:[ \t]*{escaped})+", sentinel, text)
    collapsed = re.sub(rf"[ \t]+{escaped}(?=[,.;:!?)])", "", collapsed)
    collapsed = re.sub(rf"[ \t]+{escaped}[ \t]+", " ", collapsed)
    collapsed = re.sub(rf"(?:(?<=^)|(?<=\n)){escaped}[ \t]+", "", collapsed)
    return collapsed.replace(sentinel, "")


def _rewrite_citation_markers(answer_text: str, resolver: Callable[[int], int | None]) -> str:
    sentinel = _DEFAULT_SENTINEL
    while sentinel in answer_text:
        sentinel += "_"
    removed_any = False

    def replace_match(match: re.Match[str]) -> str:
        nonlocal removed_any
        tags: list[str] = []
        for raw_num in match.group(1).split(","):
            if raw_num.strip().isdigit():
                resolved = resolver(int(raw_num.strip()))
                if resolved is not None:
                    tags.append(f"[[cite:{resolved}]]")
        if tags:
            return "".join(tags)
        removed_any = True
        return sentinel

    rewritten = _CANONICAL_CITE_RE.sub(replace_match, answer_text)
    return _collapse_sentinel_spaces(rewritten, sentinel) if removed_any else rewritten


def remap_citation_markers(answer_text: str, index_map: Mapping[int, int]) -> str:
    """Rewrite local canonical markers to global indices."""
    if not answer_text or not _CANONICAL_CITE_RE.search(answer_text):
        return answer_text
    return _rewrite_citation_markers(answer_text, index_map.get)


def extract_cited_indices(
    answer_text: str,
    *,
    max_index: int,
) -> list[int]:
    """Extract unique citation indices, preferring the canonical marker protocol."""
    if max_index <= 0 or not answer_text:
        return []
    cited: list[int] = []
    seen: set[int] = set()
    canonical_matches = list(_CANONICAL_CITE_RE.finditer(answer_text))
    if canonical_matches:
        for match in canonical_matches:
            for raw_num in match.group(1).split(","):
                index = int(raw_num.strip())
                if 1 <= index <= max_index and index not in seen:
                    seen.add(index)
                    cited.append(index)
        return cited
    return []


def select_indexed_citations(
    answer_text: str,
    candidates: Sequence[CitationItem],
) -> list[CitationItem]:
    """Map canonical inline markers to indexed citation items."""
    if not candidates:
        return []
    cited_indices = extract_cited_indices(
        answer_text,
        max_index=len(candidates),
    )
    return [candidates[index - 1].model_copy(update={"index": index}) for index in cited_indices]


__all__ = [
    "CITATION_INSTRUCTIONS",
    "extract_cited_indices",
    "format_evidence_tag",
    "remap_citation_markers",
    "sanitize_citation_markers",
    "select_indexed_citations",
]
