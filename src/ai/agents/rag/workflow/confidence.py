"""Deterministic 3-band CRAG confidence scoring and Self-RAG faithfulness risk signals."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from ai.agents.rag.retrieval.contracts import RankedPassage
from ai.agents.rag.workflow.contracts import CragConfidence
from ai.shared.contracts.citations import extract_cited_indices

_WORD_RE: Final[re.Pattern[str]] = re.compile(r"\w+")
_HEADER_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"^\[(?:Document|Section):[^\n]*\]\n")
_CITATION_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"\[\[?\s*cite\s*:\s*\d+(?:\s*,\s*\d+)*\s*\]?\]|\[\d+(?:\s*,\s*\d+)*\]",
    re.IGNORECASE,
)
_NUMERIC_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z_])\d+(?:[.,]\d+)?%?(?![A-Za-z_\d])"
)
_ABSTENTION_CUES: Final[tuple[str, ...]] = (
    "không có thông tin",
    "không tìm thấy",
    "không đề cập",
    "không ghi nhận",
    "not mentioned",
    "no information",
    "insufficient evidence",
)
_OVERVIEW_QUERY_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:tóm\s+tắt|tổng\s+quan|nội\s+dung\s+chính|ý\s+chính|summarize|summary|overview|outline|key\s+takeaways)\b",
    re.IGNORECASE,
)
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "là",
        "và",
        "của",
        "trong",
        "cho",
        "các",
        "những",
        "một",
        "như",
        "thế",
        "nào",
    }
)


def assess_passage_confidence(
    query: str,
    passages: Sequence[RankedPassage],
    *,
    correct_score: float = 0.45,
    incorrect_score: float = 0.18,
) -> CragConfidence:
    """Classify retrieved passages into 3 CRAG bands (`correct`, `ambiguous`, `incorrect`)."""
    if not passages:
        return "incorrect"

    top_score = max(p.rerank_score for p in passages)
    if top_score >= correct_score:
        return "correct"

    raw_q = _WORD_RE.findall(query.lower())
    q_tokens = {tok for tok in raw_q if tok not in _STOPWORDS and (len(tok) > 1 or tok.isdigit())}
    if not q_tokens:
        return "incorrect" if top_score < incorrect_score else "ambiguous"

    max_body_recall = 0.0
    for passage in passages:
        body = _HEADER_PREFIX_RE.sub("", passage.content, count=1).lower()
        body_tokens = set(_WORD_RE.findall(body))
        recall = len(q_tokens & body_tokens) / len(q_tokens)
        if recall > max_body_recall:
            max_body_recall = recall

    # When 1-2 short scoped documents fit 100% intact in context (`full_context_bypass`),
    # reranking was intentionally bypassed (leaving raw RRF scores ~0.03-0.05). If the intact
    # document matches query terms or answers an overview request, all available chunks are present.
    is_full_context = all(bool(p.metadata.get("full_context_bypass")) for p in passages)
    if is_full_context and (max_body_recall > 0.0 or bool(_OVERVIEW_QUERY_RE.search(query))):
        return "correct"

    if len(q_tokens) >= 2 and max_body_recall >= 0.75 and top_score >= incorrect_score:
        return "correct"

    if top_score < incorrect_score and max_body_recall == 0.0:
        return "incorrect"
    return "ambiguous"


def _normalize_number(raw: str) -> str:
    cleaned = raw.rstrip("%").replace(",", ".")
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned


def _extract_grounded_numbers(text: str) -> set[str]:
    stripped = _CITATION_TAG_RE.sub(" ", text)
    return {
        norm
        for m in _NUMERIC_TOKEN_RE.finditer(stripped)
        if (norm := _normalize_number(m.group(0)))
    }


def detect_faithfulness_risks(
    answer: str,
    passages: Sequence[RankedPassage],
    *,
    phantom_citations_removed: bool = False,
    crag_verdict: CragConfidence = "correct",
) -> tuple[str, ...]:
    """Identify deterministic hallucination risk signals warranting LLM `ISSUP` verification."""
    clean = answer.strip()
    if not clean or not passages:
        return ()
    low = clean.lower()
    if any(cue in low for cue in _ABSTENTION_CUES):
        return ()

    risks: list[str] = []
    if phantom_citations_removed:
        risks.append("phantom_citations_detected")
    if crag_verdict != "correct":
        risks.append(f"crag_{crag_verdict}_evidence")

    answer_numbers = {
        num
        for num in _extract_grounded_numbers(clean)
        # Ignore trivial bullet list ordinals 1..5 unless decimal/multi-digit/year/metric
        if "." in num or len(num) >= 2 or num not in {"1", "2", "3"}
    }
    if answer_numbers:
        corpus_text = "\n".join(p.content for p in passages)
        evidence_numbers = _extract_grounded_numbers(corpus_text)
        # Also allow sub-digits embedded inside alphanumeric model/metric tokens like `4K`, `H100`, `p99`
        inline_digits = {m.group(0) for m in re.finditer(r"\d+(?:\.\d+)?", corpus_text)}
        grounded_pool = evidence_numbers | {_normalize_number(d) for d in inline_digits}
        ungrounded = sorted(num for num in answer_numbers if num not in grounded_pool)
        if ungrounded:
            risks.append("ungrounded_numeric_claim")

    cited = extract_cited_indices(clean, max_index=len(passages), allow_legacy_fallback=True)
    if not cited and len(clean) >= 120:
        risks.append("uncited_substantial_answer")

    return tuple(risks)


__all__ = ["assess_passage_confidence", "detect_faithfulness_risks"]
