"""Adaptive-RAG query complexity classifier (Jeong et al., NAACL 2024)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final, Literal

QueryComplexity = Literal["simple", "complex"]

_COMPLEX_CUES: tuple[str, ...] = (
    "so sánh",
    "khác nhau",
    "khác biệt",
    "đối chiếu",
    "tương quan",
    "ảnh hưởng",
    "tại sao",
    "vì sao",
    "nguyên nhân",
    "hệ quả",
    "lịch sử",
    "tiến hóa",
    "xu hướng",
    "tổng hợp",
    "kết hợp",
    "compare",
    "comparison",
    "versus",
    "vs",
    "difference",
    "differ",
    "relationship",
    "impact",
    "why",
    "cause",
    "timeline",
    "evolution",
    "trend",
    "across",
    "synthesize",
    "multi-step",
)

_COMPLEX_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:" + "|".join(re.escape(cue) for cue in _COMPLEX_CUES) + r")\b",
    re.IGNORECASE,
)
_MULTI_CLAUSE_RE: Final[re.Pattern[str]] = re.compile(r"[?;]|\b(?:and also|và đồng thời)\b", re.I)


def classify_complexity(
    *,
    query: str,
    source_ids: Sequence[str] = (),
    long_query_words: int = 22,
) -> QueryComplexity:
    """O(|query|) zero-latency classifier routing single-hop vs multi-hop queries."""
    if len(source_ids) > 1:
        return "complex"
    text = query.strip()
    if not text:
        return "simple"
    if _COMPLEX_RE.search(text):
        return "complex"
    if len(_MULTI_CLAUSE_RE.findall(text)) >= 2:
        return "complex"
    if len(text.split()) >= max(8, long_query_words):
        return "complex"
    return "simple"
