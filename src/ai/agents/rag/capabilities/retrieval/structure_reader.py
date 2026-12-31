"""Intra-doc OP-RAG ordering and zero-cost Document Outline / Section-Page lookup."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage, RetrievalBatch
from ai.agents.rag.capabilities.retrieval.hot_cache import SourceChunkCache
from ai.shared.contracts.history.session import estimate_tokens
from ai.shared.contracts.knowledge import KnowledgeHit

_PAGE_RANGE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:trang|\bpages?|\bp\.)\s*(\d{1,4})(?:\s*(?:-|–|đến|tới|to)\s*(\d{1,4}))?\b",
    re.IGNORECASE,
)
_STRUCTURAL_CUE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:mục|phần|chương|section|chapter|appendix|phụ\s+lục)\b",
    re.IGNORECASE,
)
_ACADEMIC_SECTION_INTENT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:giải\s+thích|chi\s+tiết|nội\s+dung|tóm\s+tắt|đọc|explain|describe|detail|summarize)"
    r".*?\b(?:methodology|methods?|phương\s+pháp|experiments?|thực\s+nghiệm|thí\s+nghiệm|"
    r"related\s+work|ablation|limitations?|hạn\s+chế|discussion|conclusion|kết\s+luận|"
    r"introduction|mở\s+đầu)\b",
    re.IGNORECASE,
)
_SECTION_NUM_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:mục|phần|chương|section|chapter)\s+(\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
_LEADING_SEC_NUM_RE: Final[re.Pattern[str]] = re.compile(r"^(\d+(?:\.\d+)*)\b")
_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9\u00c0-\u1ef9]{2,}", re.IGNORECASE)
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "mục",
        "phần",
        "chương",
        "của",
        "trong",
        "bài",
        "này",
        "về",
        "cho",
        "giải",
        "thích",
        "chi",
        "tiết",
        "nội",
        "dung",
        "tóm",
        "tắt",
        "đọc",
        "section",
        "chapter",
        "the",
        "and",
        "for",
        "explain",
        "describe",
        "detail",
        "summarize",
        "what",
        "does",
        "say",
    }
)
_SECTION_ALIAS_GROUPS: Final[tuple[frozenset[str], ...]] = (
    frozenset({"methodology", "method", "methods", "phương", "pháp"}),
    frozenset({"experiment", "experiments", "evaluation", "thực", "nghiệm", "thí"}),
    frozenset({"conclusion", "conclusions", "kết", "luận"}),
    frozenset({"limitation", "limitations", "hạn", "chế"}),
    frozenset({"introduction", "intro", "mở", "đầu", "giới", "thiệu"}),
    frozenset({"appendix", "phụ", "lục"}),
)


@dataclass(frozen=True)
class SectionOutlineItem:
    """Contiguous document section entry derived deterministically from chunk metadata."""

    source_id: str
    title: str
    section: str
    start_chunk: int
    end_chunk: int
    start_page: int | None
    end_page: int | None
    token_count: int


def order_preserving_repack(
    ranked_desc: Sequence[RankedPassage],
    default_repacked: Sequence[RankedPassage],
) -> tuple[RankedPassage, ...]:
    """Keep intra-document reading order (`OP-RAG`) when single-source; preserve U-shape multi-doc."""
    distinct_sources = {p.source_id.strip() for p in ranked_desc if p.source_id.strip()}
    if len(distinct_sources) == 1 and len(ranked_desc) > 1:
        return tuple(sorted(ranked_desc, key=lambda p: p.chunk_index))
    return tuple(default_repacked)


def build_document_outline(chunks: Sequence[KnowledgeHit]) -> tuple[SectionOutlineItem, ...]:
    """Build contiguous hierarchical outline entries from ordered source chunks (0 LLM calls)."""
    if not chunks:
        return ()
    outline: list[SectionOutlineItem] = []
    cur_sid = ""
    cur_title = ""
    cur_sec = ""
    start_chunk = 0
    end_chunk = 0
    start_page: int | None = None
    end_page: int | None = None
    tokens = 0

    for hit in chunks:
        raw_sec = str(hit.metadata.get("section") or "").strip()
        sec = raw_sec or (f"Page {hit.page}" if hit.page is not None else "Body")
        tok = estimate_tokens(hit.content)
        if not cur_sid:
            cur_sid, cur_title, cur_sec = hit.source_id, hit.title, sec
            start_chunk = end_chunk = hit.chunk_index
            start_page = end_page = hit.page
            tokens = tok
            continue

        if hit.source_id == cur_sid and sec == cur_sec and hit.chunk_index == end_chunk + 1:
            end_chunk = hit.chunk_index
            if hit.page is not None:
                start_page = hit.page if start_page is None else min(start_page, hit.page)
                end_page = hit.page if end_page is None else max(end_page, hit.page)
            tokens += tok
        else:
            outline.append(
                SectionOutlineItem(
                    source_id=cur_sid,
                    title=cur_title,
                    section=cur_sec,
                    start_chunk=start_chunk,
                    end_chunk=end_chunk,
                    start_page=start_page,
                    end_page=end_page,
                    token_count=tokens,
                )
            )
            cur_sid, cur_title, cur_sec = hit.source_id, hit.title, sec
            start_chunk = end_chunk = hit.chunk_index
            start_page = end_page = hit.page
            tokens = tok

    if cur_sid:
        outline.append(
            SectionOutlineItem(
                source_id=cur_sid,
                title=cur_title,
                section=cur_sec,
                start_chunk=start_chunk,
                end_chunk=end_chunk,
                start_page=start_page,
                end_page=end_page,
                token_count=tokens,
            )
        )
    return tuple(outline)


def format_outline_header(outline: Sequence[SectionOutlineItem], *, max_items: int = 14) -> str:
    """Format a compact `[Document Outline: ...]` header from section entries."""
    if len(outline) < 2:
        return ""
    parts: list[str] = []
    for item in outline[:max_items]:
        if item.start_page is not None and item.end_page is not None:
            pg = (
                f"p.{item.start_page}"
                if item.start_page == item.end_page
                else f"p.{item.start_page}-{item.end_page}"
            )
            parts.append(f"§{item.section} ({pg})")
        else:
            parts.append(f"§{item.section}")
    suffix = " | ..." if len(outline) > max_items else ""
    return f"[Document Outline: {' | '.join(parts)}{suffix}]\n"


def has_structural_lookup_cue(query: str) -> bool:
    """Return True when query explicitly asks to inspect a specific page, section, or chapter."""
    return bool(
        _PAGE_RANGE_RE.search(query)
        or _STRUCTURAL_CUE_RE.search(query)
        or _ACADEMIC_SECTION_INTENT_RE.search(query)
    )


def detect_page_range_target(query: str) -> tuple[int, int] | None:
    """Extract explicit page or bounded page-range lookup requests from query text."""
    match = _PAGE_RANGE_RE.search(query)
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2)) if match.group(2) else start
    if start < 1 or end > 2000 or end < start or (end - start) > 15:
        return None
    return start, end


def _expand_alias_tokens(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for group in _SECTION_ALIAS_GROUPS:
        if tokens & group:
            expanded |= group
    return expanded


def _meaningful_tokens(text: str) -> set[str]:
    return {
        m.group(0).lower() for m in _WORD_RE.finditer(text) if m.group(0).lower() not in _STOPWORDS
    }


def detect_section_targets(
    query: str,
    outline: Sequence[SectionOutlineItem],
) -> tuple[SectionOutlineItem, ...]:
    """Match explicit structural section requests against `DocumentOutline` entries."""
    if not outline:
        return ()
    if not (_STRUCTURAL_CUE_RE.search(query) or _ACADEMIC_SECTION_INTENT_RE.search(query)):
        return ()

    num_matches = {m.group(1) for m in _SECTION_NUM_RE.finditer(query)}
    q_tokens = _expand_alias_tokens(_meaningful_tokens(query))
    matched_sections: set[tuple[str, str]] = set()

    for item in outline:
        leaf = item.section.split(">")[-1].strip()
        num_hit = _LEADING_SEC_NUM_RE.match(leaf)
        if num_hit and num_hit.group(1) in num_matches:
            matched_sections.add((item.source_id, item.section))
            continue

        sec_tokens = _meaningful_tokens(leaf)
        if not sec_tokens or not q_tokens:
            continue
        sec_expanded = _expand_alias_tokens(sec_tokens)
        overlap = len(sec_expanded & q_tokens) / max(1, len(sec_tokens))
        if overlap >= 0.5:
            matched_sections.add((item.source_id, item.section))

    if not matched_sections:
        return ()

    selected: list[SectionOutlineItem] = []
    for item in outline:
        if any(
            item.source_id == sid and (item.section == sec or item.section.startswith(f"{sec} > "))
            for sid, sec in matched_sections
        ):
            selected.append(item)
    return tuple(selected)


def _interleave_by_source(
    hits: Sequence[KnowledgeHit],
    distinct_sources: Sequence[str],
) -> list[KnowledgeHit]:
    if len(distinct_sources) <= 1:
        return list(hits)
    buckets: dict[str, list[KnowledgeHit]] = {src: [] for src in distinct_sources}
    for hit in hits:
        if hit.source_id in buckets:
            buckets[hit.source_id].append(hit)
    interleaved: list[KnowledgeHit] = []
    idx = 0
    while True:
        added = False
        for src in distinct_sources:
            src_hits = buckets[src]
            if idx < len(src_hits):
                interleaved.append(src_hits[idx])
                added = True
        if not added:
            break
        idx += 1
    return interleaved


def _attach_outline_header(
    passages: Sequence[RankedPassage],
    outline: Sequence[SectionOutlineItem],
) -> tuple[RankedPassage, ...]:
    header = format_outline_header(outline)
    if not header or not passages:
        return tuple(passages)
    first = passages[0]
    if first.content.startswith("[Document Outline:"):
        return tuple(passages)
    raw_body = str(first.metadata.get("raw_content") or first.content)
    updated_first = first.model_copy(
        update={
            "content": f"{header}{first.content}",
            "metadata": {**first.metadata, "raw_content": raw_body},
        }
    )
    return (updated_first, *passages[1:])


def pack_ordered_hits_within_budget(
    hits: Sequence[KnowledgeHit],
    *,
    distinct_sources: Sequence[str],
    token_budget: int,
    mode: str,
    outline: Sequence[SectionOutlineItem],
    total_candidates: int,
) -> RetrievalBatch:
    """Pack hits in natural intra-document reading order within `token_budget` (`OP-RAG`)."""
    if not hits:
        return RetrievalBatch(passages=(), ranked_desc=(), total_candidates=total_candidates)

    source_rank = {sid: idx for idx, sid in enumerate(distinct_sources)}
    chosen: list[KnowledgeHit] = []
    used_tokens = 0
    for hit in _interleave_by_source(hits, distinct_sources):
        tok = estimate_tokens(hit.content)
        if chosen and used_tokens + tok > max(256, token_budget):
            continue
        chosen.append(hit)
        used_tokens += tok

    chosen.sort(key=lambda h: (source_rank.get(h.source_id, len(source_rank)), h.chunk_index))
    passages = [
        RankedPassage.from_hit(
            h.model_copy(
                update={
                    "metadata": {
                        **h.metadata,
                        "full_context_bypass": True,
                        "self_route_mode": mode,
                        "evidence_role": "context",
                        "score_semantics": "retrieval_score",
                    }
                }
            ),
            rerank_score=h.score,
        )
        for h in chosen
    ]
    ordered = _attach_outline_header(passages, outline)
    return RetrievalBatch(passages=ordered, ranked_desc=ordered, total_candidates=total_candidates)


def expand_anchors_to_sections(
    ranked_desc: Sequence[RankedPassage],
    all_source_hits: Sequence[KnowledgeHit],
    *,
    distinct_sources: Sequence[str],
    token_budget: int,
    total_candidates: int,
) -> RetrievalBatch | None:
    """Expand top anchors into full contiguous sections (`SELF-ROUTE` fallback for long docs)."""
    if not ranked_desc or not all_source_hits:
        return None

    outline = build_document_outline(all_source_hits)
    hits_by_src_sec: dict[tuple[str, str], list[KnowledgeHit]] = {}
    hits_by_src: dict[str, list[KnowledgeHit]] = {}
    for hit in all_source_hits:
        sec = str(hit.metadata.get("section") or "").strip()
        hits_by_src_sec.setdefault((hit.source_id, sec), []).append(hit)
        hits_by_src.setdefault(hit.source_id, []).append(hit)

    anchor_scores = {
        (p.source_type, p.source_id, p.chunk_index): p.rerank_score for p in ranked_desc
    }
    selected_hits: list[KnowledgeHit] = []
    seen_keys: set[tuple[str, str, int]] = set()
    used_tokens = 0
    budget = max(512, token_budget)

    for anchor in ranked_desc:
        sec = str(anchor.metadata.get("section") or "").strip()
        candidates = (
            hits_by_src_sec.get((anchor.source_id, sec), [])
            if sec
            else [
                h
                for h in hits_by_src.get(anchor.source_id, ())
                if abs(h.chunk_index - anchor.chunk_index) <= 2
            ]
        )
        for cand in candidates:
            key = (cand.source_type, cand.source_id, cand.chunk_index)
            if key in seen_keys:
                continue
            tok = estimate_tokens(cand.content)
            if selected_hits and used_tokens + tok > budget:
                break
            seen_keys.add(key)
            selected_hits.append(cand)
            used_tokens += tok

    if not selected_hits:
        return None

    source_rank = {sid: idx for idx, sid in enumerate(distinct_sources)}
    ordered_hits = sorted(
        selected_hits,
        key=lambda h: (source_rank.get(h.source_id, len(source_rank)), h.chunk_index),
    )
    floor_score = min(anchor_scores.values()) * 0.9
    ordered_passages = [
        RankedPassage.from_hit(
            h.model_copy(
                update={
                    "metadata": {
                        **h.metadata,
                        "full_context_bypass": True,
                        "self_route_mode": "section_escalation",
                    }
                }
            ),
            rerank_score=anchor_scores.get(
                (h.source_type, h.source_id, h.chunk_index), floor_score
            ),
        )
        for h in ordered_hits
    ]
    desc_passages = tuple(sorted(ordered_passages, key=lambda p: p.rerank_score, reverse=True))
    packed = order_preserving_repack(desc_passages, ordered_passages)
    packed = _attach_outline_header(packed, outline)
    return RetrievalBatch(
        passages=packed, ranked_desc=desc_passages, total_candidates=total_candidates
    )


__all__ = [
    "SectionOutlineItem",
    "SourceChunkCache",
    "build_document_outline",
    "detect_page_range_target",
    "detect_section_targets",
    "expand_anchors_to_sections",
    "format_outline_header",
    "has_structural_lookup_cue",
    "order_preserving_repack",
    "pack_ordered_hits_within_budget",
]
