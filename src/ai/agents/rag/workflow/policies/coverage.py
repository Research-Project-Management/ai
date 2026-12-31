"""Multi-document CRAG coverage-gap formatting and deterministic rescue query generation."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from ai.agent_runtime.workflow.turn import dedupe_str_list
from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage
from ai.agents.rag.capabilities.retrieval.coverage_matrix import RetrievalCoverageMatrix
from ai.agents.rag.workflow.contracts import GradeResult

_FILE_EXT_RE = re.compile(r"\.(?:pdf|docx|md|markdown|txt)$", re.IGNORECASE)


def resolve_source_title_map(
    scoped_source_ids: Sequence[str],
    scoped_source_titles: Sequence[str] = (),
    source_title_map: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build best-effort mapping from scoped `source_id` to human document title."""
    resolved = {
        str(k).strip(): str(v).strip()
        for k, v in (source_title_map or {}).items()
        if str(k).strip() and str(v).strip()
    }
    distinct_ids = tuple(dict.fromkeys(s.strip() for s in scoped_source_ids if s.strip()))
    clean_titles = tuple(t.strip() for t in scoped_source_titles if t.strip())
    if len(distinct_ids) == len(clean_titles):
        for sid, title in zip(distinct_ids, clean_titles, strict=True):
            resolved.setdefault(sid, title)
    return resolved


def format_source_label(source_id: str, title_map: Mapping[str, str]) -> str:
    """Format `source_id (Title)` when a human title is available."""
    title = title_map.get(source_id, "").strip()
    return f"{source_id} ({title})" if title and title != source_id else source_id


def format_missing_coverage_summary(
    matrix: RetrievalCoverageMatrix,
    *,
    title_map: Mapping[str, str],
) -> str:
    """Format concise human/LLM summary of missing and thin scoped sources."""
    parts: list[str] = []
    if matrix.missing_sources:
        labels = ", ".join(format_source_label(s, title_map) for s in matrix.missing_sources)
        parts.append(f"Missing attached sources (0 passages): {labels}")
    if matrix.thin_sources:
        labels = ", ".join(format_source_label(s, title_map) for s in matrix.thin_sources)
        parts.append(f"Thin attached sources: {labels}")
    return "; ".join(parts)


def build_missing_source_queries(
    query: str,
    matrix: RetrievalCoverageMatrix,
    *,
    passages: Sequence[RankedPassage] = (),
    scoped_source_titles: Sequence[str] = (),
    title_map: Mapping[str, str] | None = None,
    max_queries: int = 3,
) -> tuple[str, ...]:
    """Deterministically generate targeted rescue queries for missing attached PDFs."""
    if not matrix.missing_sources:
        return ()
    resolved_titles = title_map or {}
    clean_query = query.strip()
    candidates: list[str] = []

    for sid in matrix.missing_sources:
        raw_title = resolved_titles.get(sid, "").strip()
        if raw_title:
            cleaned_title = _FILE_EXT_RE.sub("", raw_title).replace("_", " ").strip()
            candidates.append(f"{cleaned_title} {clean_query}".strip())

    if not candidates and scoped_source_titles:
        seen_titles = {p.title.strip().lower() for p in passages if p.title.strip()}
        for raw_title in scoped_source_titles:
            t_clean = raw_title.strip()
            if t_clean and t_clean.lower() not in seen_titles:
                cleaned_title = _FILE_EXT_RE.sub("", t_clean).replace("_", " ").strip()
                candidates.append(f"{cleaned_title} {clean_query}".strip())

    for sid in matrix.missing_sources:
        if sid not in resolved_titles:
            label = _FILE_EXT_RE.sub("", sid).replace("_", " ").replace("-", " ").strip()
            candidates.append(f"{label} {clean_query}".strip())

    return tuple(dedupe_str_list(candidates, max_items=max(1, max_queries)))


def enforce_missing_source_rescue(
    verdict: GradeResult,
    *,
    query: str,
    passages: Sequence[RankedPassage],
    matrix: RetrievalCoverageMatrix,
    scoped_titles: Sequence[str],
    title_map: Mapping[str, str],
    max_queries: int,
) -> GradeResult:
    """Ensure Attempt 1 rescues missing attached PDFs when `len(scoped_ids) > 1`."""
    summary = format_missing_coverage_summary(matrix, title_map=title_map)
    rescue_queries = build_missing_source_queries(
        query,
        matrix,
        passages=passages,
        scoped_source_titles=scoped_titles,
        title_map=title_map,
        max_queries=max_queries,
    )
    if verdict.sufficient:
        return GradeResult(
            sufficient=False,
            missing=summary,
            follow_up_queries=rescue_queries,
            usage=verdict.usage,
        )
    merged_missing = f"{verdict.missing}; {summary}" if verdict.missing else summary
    merged_queries = tuple(
        dedupe_str_list([*verdict.follow_up_queries, *rescue_queries], max_items=max_queries)
    )
    return GradeResult(
        sufficient=False,
        missing=merged_missing,
        follow_up_queries=merged_queries,
        usage=verdict.usage,
    )


__all__ = [
    "build_missing_source_queries",
    "enforce_missing_source_rescue",
    "format_missing_coverage_summary",
    "format_source_label",
    "resolve_source_title_map",
]
