"""Contract-layer citation marker sanitization for harness boundaries."""

from __future__ import annotations

import re
from typing import Final

_CITE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\[{1,2}|【)cite:\s*(\d+(?:\s*,\s*\d+)*)\s*(?:\]{1,2}|】)", re.IGNORECASE
)
_MALFORMED_RE: Final[re.Pattern[str]] = re.compile(
    r"[ \t]*(?:\[{1,2}|【)cite:\s*(?!\d+\s*(?:\]{1,2}|】))[^\]】]*(?:\]{1,2}|】)",
    re.IGNORECASE,
)
_SENTINEL = "\ufffe"


def sanitize_citation_markers(
    answer_text: str,
    *,
    valid_indices: frozenset[int],
) -> tuple[str, int, int]:
    """Strip malformed or out-of-range citation markers without external dependencies."""
    if not answer_text:
        return answer_text, 0, 0
    valid_count = 0
    phantom_count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal valid_count, phantom_count
        tags: list[str] = []
        for raw_num in match.group(1).split(","):
            index = int(raw_num.strip())
            if index in valid_indices:
                valid_count += 1
                tags.append(f"[[cite:{index}]]")
            else:
                phantom_count += 1
        return "".join(tags) if tags else _SENTINEL

    cleaned = _CITE_RE.sub(replace, answer_text)
    cleaned = re.sub(rf"[ \t]+{re.escape(_SENTINEL)}(?=[,.;:!?)])", "", cleaned)
    cleaned = re.sub(rf"[ \t]+{re.escape(_SENTINEL)}[ \t]+", " ", cleaned)
    cleaned = cleaned.replace(_SENTINEL, "")
    if _MALFORMED_RE.search(cleaned):
        cleaned = _MALFORMED_RE.sub(lambda _match: "", cleaned)
        phantom_count += 1
    return cleaned, valid_count, phantom_count


__all__ = ["sanitize_citation_markers"]
