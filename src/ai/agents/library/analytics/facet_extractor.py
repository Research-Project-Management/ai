"""Deterministic O(N) abstract facet extractor (`goal`, `method`, `finding`) and cue lexicons."""

from __future__ import annotations

import re
from typing import Final

MAX_FACET_TOTAL_CHARS: Final[int] = 240

_SENTENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\bet al)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bcf)(?<!\bFig)(?<!\bEq)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])"
)
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_BOILERPLATE_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:in this (?:paper|work|study|article),?\s*|"
    r"here,?\s*|"
    r"specifically,?\s*|"
    r"to address this(?:\s+(?:gap|challenge|problem|issue))?,?\s*)"
    r"(?:(?:we|this (?:paper|work|study))\s+"
    r"(?:investigate|study|examine|explore|propose|introduce|present|design|develop|show|demonstrate)\s+"
    r"(?:that\s+|a\s+|an\s+)?)?|"
    r"^(?:(?:our\s+)?(?:experiments?|results?|evaluations?)\s+"
    r"(?:show|demonstrate|indicate|confirm|reveal)s?\s+(?:that\s+)?|"
    r"we\s+(?:investigate|study|propose|introduce|present|demonstrate|show)\s+(?:that\s+|a\s+|an\s+)?)",
    re.IGNORECASE,
)

GOAL_CUES: Final[tuple[str, ...]] = (
    "aim",
    "goal",
    "objective",
    "investigate",
    "study",
    "address",
    "tackle",
    "examine",
    "explore",
    "motivat",
    "problem",
    "challenge",
    "bottleneck",
    "however",
    "despite",
    "remain",
)
METHOD_CUES: Final[tuple[str, ...]] = (
    "propose",
    "introduce",
    "present",
    "design",
    "develop",
    "formulate",
    "construct",
    "architecture",
    "framework",
    "algorithm",
    "approach",
    "method",
    "mechanism",
    "pipeline",
    "projector",
    "via ",
    "using ",
    "based on",
)
FINDING_CUES: Final[tuple[str, ...]] = (
    "show",
    "demonstrat",
    "achiev",
    "outperform",
    "improv",
    "reduc",
    "yield",
    "result",
    "experiment",
    "evaluat",
    "accuracy",
    "speedup",
    "latency",
    "surpass",
    "state-of-the-art",
    "sota",
    "%",
)


def collapse_ws(text: str) -> str:
    """Collapse contiguous whitespace into single spaces."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def truncate_clean(text: str, max_chars: int) -> str:
    """Truncate text cleanly near a word boundary within `max_chars`."""
    cleaned = collapse_ws(text)
    if max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    cut = cleaned[: max_chars - 1]
    space_idx = cut.rfind(" ")
    if space_idx >= max(12, (max_chars * 3) // 5):
        cut = cut[:space_idx].rstrip(",;:-")
    return f"{cut}…"


def extract_abstract_facets(
    abstract: str,
    *,
    max_total_chars: int = MAX_FACET_TOTAL_CHARS,
) -> dict[str, str]:
    """Single-pass deterministic extractor for `goal`, `method`, and `finding`."""
    cleaned = collapse_ws(abstract)
    if not cleaned or max_total_chars <= 0:
        return {"goal": "", "method": "", "finding": ""}

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    if not sentences:
        return {"goal": "", "method": "", "finding": ""}

    goal_idx: int | None = None
    method_idx: int | None = None
    finding_idx: int | None = None

    for idx, sent in enumerate(sentences):
        lower = sent.lower()
        if goal_idx is None and any(cue in lower for cue in GOAL_CUES):
            goal_idx = idx
        elif method_idx is None and any(cue in lower for cue in METHOD_CUES):
            method_idx = idx
        elif finding_idx is None and any(cue in lower for cue in FINDING_CUES):
            finding_idx = idx
        if goal_idx is not None and method_idx is not None and finding_idx is not None:
            break

    used = {i for i in (goal_idx, method_idx, finding_idx) if i is not None}
    if goal_idx is None and 0 not in used:
        goal_idx = 0
        used.add(0)
    if finding_idx is None and len(sentences) >= 2 and (len(sentences) - 1) not in used:
        finding_idx = len(sentences) - 1
        used.add(finding_idx)
    if method_idx is None and len(sentences) >= 3:
        for idx in range(1, len(sentences) - 1):
            if idx not in used:
                method_idx = idx
                break

    raw_facets = {
        "goal": _BOILERPLATE_PREFIX_RE.sub("", sentences[goal_idx]).strip()
        if goal_idx is not None
        else "",
        "method": _BOILERPLATE_PREFIX_RE.sub("", sentences[method_idx]).strip()
        if method_idx is not None
        else "",
        "finding": _BOILERPLATE_PREFIX_RE.sub("", sentences[finding_idx]).strip()
        if finding_idx is not None
        else "",
    }
    non_empty_keys = [k for k, v in raw_facets.items() if v]
    if not non_empty_keys:
        return {"goal": "", "method": "", "finding": ""}

    remaining = max_total_chars
    out = {"goal": "", "method": "", "finding": ""}
    for pos, key in enumerate(non_empty_keys):
        slot_cap = remaining // (len(non_empty_keys) - pos)
        trimmed = truncate_clean(raw_facets[key], slot_cap)
        out[key] = trimmed
        remaining -= len(trimmed)
    return out


__all__ = [
    "FINDING_CUES",
    "GOAL_CUES",
    "MAX_FACET_TOTAL_CHARS",
    "METHOD_CUES",
    "collapse_ws",
    "extract_abstract_facets",
    "truncate_clean",
]
