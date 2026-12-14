"""Deterministic M x Q retrieval coverage matrix and 2D water-filling quota selection."""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage

SourceCoverageStatus = Literal["covered", "thin", "missing"]

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"[a-z0-9]{2,}|[\u00c0-\u1ef9]{2,}",
    re.IGNORECASE,
)
_CONTEXTUAL_HEADER_RE: Final[re.Pattern[str]] = re.compile(r"^\[(?:Document|Section):[^\n]*\]\n")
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
_AFFINITY_THRESHOLD: Final[float] = 0.12
_PROVENANCE_FLOOR: Final[float] = 0.35


class SourceCoverageRow(BaseModel):
    """Per-source projection across Q sub-queries and retrieved passage count."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    status: SourceCoverageStatus
    chunk_count: int
    query_affinities: tuple[float, ...] = ()
    covered_query_indices: tuple[int, ...] = ()


class RetrievalCoverageMatrix(BaseModel):
    """Deterministic M (scoped docs) x Q (sub-queries) retrieval coverage summary."""

    model_config = ConfigDict(frozen=True)

    scoped_source_ids: tuple[str, ...]
    sub_queries: tuple[str, ...]
    rows: tuple[SourceCoverageRow, ...]
    covered_sources: tuple[str, ...]
    thin_sources: tuple[str, ...]
    missing_sources: tuple[str, ...]

    @classmethod
    def from_passages(
        cls,
        passages: Sequence[RankedPassage],
        *,
        scoped_source_ids: Sequence[str],
        sub_queries: Sequence[str] = (),
        min_chunks_per_scoped_doc: int = 2,
        affinity_threshold: float = _AFFINITY_THRESHOLD,
    ) -> RetrievalCoverageMatrix:
        """Project M x Q coverage (`covered`, `thin`, `missing`) over scoped sources."""
        return build_coverage_matrix(
            passages,
            scoped_source_ids=scoped_source_ids,
            sub_queries=sub_queries,
            min_chunks_per_scoped_doc=min_chunks_per_scoped_doc,
            affinity_threshold=affinity_threshold,
        )


def _dedupe_nonempty(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in values:
        cleaned = raw.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            ordered.append(cleaned)
    return tuple(ordered)


def _dedupe_exact(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(v.strip() for v in values if v.strip()))


def _tokenize_filtered(text: str) -> list[str]:
    tokens = [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]
    filtered = [tok for tok in tokens if tok not in _STOPWORDS]
    return filtered if filtered else tokens


def _prepare_query_features(
    sub_queries: Sequence[str],
) -> list[tuple[str, set[str], set[tuple[str, str]]]]:
    features: list[tuple[str, set[str], set[tuple[str, str]]]] = []
    for q in sub_queries:
        toks = _tokenize_filtered(q)
        features.append((q.lower(), set(toks), set(itertools.pairwise(toks))))
    return features


def _extract_provenance_queries(passage: RankedPassage) -> set[str]:
    provenance: set[str] = set()
    single = passage.metadata.get("matched_query") or passage.metadata.get("query")
    if isinstance(single, str) and single.strip():
        provenance.add(single.strip().lower())
    multi = passage.metadata.get("matched_queries")
    if isinstance(multi, (list, tuple)):
        for item in multi:
            if isinstance(item, str) and item.strip():
                provenance.add(item.strip().lower())
    return provenance


def _passage_query_affinities(
    passage: RankedPassage,
    query_features: Sequence[tuple[str, set[str], set[tuple[str, str]]]],
) -> tuple[float, ...]:
    if not query_features:
        return ()
    body = _CONTEXTUAL_HEADER_RE.sub("", passage.content, count=1)
    section = str(passage.metadata.get("section") or "")
    hay_tokens = [
        m.group(0).lower() for m in _TOKEN_RE.finditer(f"{passage.title} {section} {body}")
    ]
    hay_set = set(hay_tokens)
    hay_bigrams = set(itertools.pairwise(hay_tokens))
    provenance = _extract_provenance_queries(passage)

    scores: list[float] = []
    for q_low, q_set, q_bigrams in query_features:
        if q_set and hay_set:
            unigram = len(q_set & hay_set) / len(q_set)
            bigram = (len(q_bigrams & hay_bigrams) / len(q_bigrams)) if q_bigrams else unigram
            lexical = 0.75 * unigram + 0.25 * bigram
        else:
            lexical = 0.0
        if q_low in provenance:
            lexical = max(lexical, _PROVENANCE_FLOOR + (1.0 - _PROVENANCE_FLOOR) * lexical)
        scores.append(round(min(1.0, lexical), 4))
    return tuple(scores)


def _target_quota_for_scope(scoped_count: int, min_chunks_per_scoped_doc: int) -> int:
    if 1 < scoped_count <= 8:
        return max(2, min_chunks_per_scoped_doc)
    return max(1, min_chunks_per_scoped_doc)


def build_coverage_matrix(
    passages: Sequence[RankedPassage],
    *,
    scoped_source_ids: Sequence[str],
    sub_queries: Sequence[str] = (),
    min_chunks_per_scoped_doc: int = 2,
    affinity_threshold: float = _AFFINITY_THRESHOLD,
) -> RetrievalCoverageMatrix:
    """Compute M x Q coverage matrix across scoped documents and active sub-queries."""
    sources = _dedupe_exact(scoped_source_ids)
    queries = _dedupe_nonempty(sub_queries)
    query_features = _prepare_query_features(queries)
    target_quota = _target_quota_for_scope(len(sources), min_chunks_per_scoped_doc)

    by_source: dict[str, list[RankedPassage]] = {src: [] for src in sources}
    for passage in passages:
        if passage.source_id in by_source:
            by_source[passage.source_id].append(passage)

    rows: list[SourceCoverageRow] = []
    covered: list[str] = []
    thin: list[str] = []
    missing: list[str] = []

    for src in sources:
        src_passages = by_source[src]
        count = len(src_passages)
        if query_features and src_passages:
            per_passage = [_passage_query_affinities(p, query_features) for p in src_passages]
            max_affinities = tuple(
                max(row[q_idx] for row in per_passage) for q_idx in range(len(query_features))
            )
            covered_q = tuple(
                q_idx for q_idx, val in enumerate(max_affinities) if val >= affinity_threshold
            )
        else:
            max_affinities = (0.0,) * len(query_features)
            covered_q = ()

        if count == 0:
            status: SourceCoverageStatus = "missing"
            missing.append(src)
        elif count < target_quota:
            status = "thin"
            thin.append(src)
        else:
            status = "covered"
            covered.append(src)

        rows.append(
            SourceCoverageRow(
                source_id=src,
                status=status,
                chunk_count=count,
                query_affinities=max_affinities,
                covered_query_indices=covered_q,
            )
        )

    return RetrievalCoverageMatrix(
        scoped_source_ids=sources,
        sub_queries=queries,
        rows=tuple(rows),
        covered_sources=tuple(covered),
        thin_sources=tuple(thin),
        missing_sources=tuple(missing),
    )


def _passage_structural_aspect(passage: RankedPassage) -> str:
    section = str(passage.metadata.get("section") or "").strip().lower()
    if section:
        return f"sec:{section}"
    if passage.page is not None:
        return f"page:{passage.page}"
    return f"chunk:{passage.chunk_index}"


def _best_query_aspect(
    affinities: tuple[float, ...],
    *,
    threshold: float = _AFFINITY_THRESHOLD,
) -> int | None:
    if not affinities:
        return None
    best_idx = max(range(len(affinities)), key=lambda idx: affinities[idx])
    return best_idx if affinities[best_idx] >= threshold else None


def select_quota_stratified_passages(
    passages: Sequence[RankedPassage],
    source_ids: Sequence[str],
    *,
    sub_queries: Sequence[str] = (),
    min_score: float = 0.0,
    top_k: int,
    min_chunks_per_scoped_doc: int = 2,
) -> list[RankedPassage]:
    """Select passages via 2D water-filling across scoped sources and section/page/query aspects.

    Guarantees up to `min_chunks_per_scoped_doc` (`>= 2` when `1 < M <= 8` and candidates exist)
    per scoped source in round-robin order while preferring uncovered structural (`section`/`page`)
    and sub-query aspects before filling remaining `top_k` slots by `rerank_score`.
    """
    if top_k <= 0:
        return []

    eligible = sorted(
        (p for p in passages if p.rerank_score >= min_score),
        key=lambda item: item.rerank_score,
        reverse=True,
    )
    distinct_sources = _dedupe_exact(source_ids)
    scoped_count = len(distinct_sources)
    if scoped_count <= 1 or not eligible:
        return eligible[:top_k]

    quota_per_doc = _target_quota_for_scope(scoped_count, min_chunks_per_scoped_doc)
    queries = _dedupe_nonempty(sub_queries)
    query_features = _prepare_query_features(queries)

    affinities_by_id: dict[int, tuple[float, ...]] = {
        id(p): _passage_query_affinities(p, query_features) for p in eligible
    }
    pool_by_source: dict[str, list[RankedPassage]] = {src: [] for src in distinct_sources}
    for passage in eligible:
        if passage.source_id in pool_by_source:
            pool_by_source[passage.source_id].append(passage)

    selected: list[RankedPassage] = []
    selected_ids: set[int] = set()
    seen_struct_by_source: dict[str, set[str]] = {src: set() for src in distinct_sources}
    seen_query_by_source: dict[str, set[int]] = {src: set() for src in distinct_sources}
    global_seen_queries: set[int] = set()

    for _round_idx in range(quota_per_doc):
        if len(selected) >= top_k:
            break
        progressed = False
        for src in distinct_sources:
            candidates = [p for p in pool_by_source[src] if id(p) not in selected_ids]
            if not candidates:
                continue

            chosen = _pick_next_diverse_passage(
                candidates,
                affinities_by_id=affinities_by_id,
                seen_struct=seen_struct_by_source[src],
                seen_queries=seen_query_by_source[src],
                global_seen_queries=global_seen_queries,
            )
            selected.append(chosen)
            selected_ids.add(id(chosen))
            seen_struct_by_source[src].add(_passage_structural_aspect(chosen))
            q_aspect = _best_query_aspect(affinities_by_id[id(chosen)])
            if q_aspect is not None:
                seen_query_by_source[src].add(q_aspect)
                global_seen_queries.add(q_aspect)
            progressed = True
            if len(selected) >= top_k:
                break
        if not progressed:
            break

    if len(selected) < top_k:
        for passage in eligible:
            if id(passage) in selected_ids:
                continue
            selected.append(passage)
            selected_ids.add(id(passage))
            if len(selected) >= top_k:
                break

    selected.sort(key=lambda item: item.rerank_score, reverse=True)
    return selected


def _pick_next_diverse_passage(
    candidates: Sequence[RankedPassage],
    *,
    affinities_by_id: dict[int, tuple[float, ...]],
    seen_struct: set[str],
    seen_queries: set[int],
    global_seen_queries: set[int],
) -> RankedPassage:
    """Pick highest-utility candidate balancing rerank score with uncovered query & section/page."""
    if not seen_struct and not global_seen_queries:
        return candidates[0]

    def _novelty_rank(p: RankedPassage) -> tuple[int, int, int, float]:
        affs = affinities_by_id.get(id(p), ())
        q_idx = _best_query_aspect(affs)
        new_global_q = int(q_idx is not None and q_idx not in global_seen_queries)
        new_source_q = int(q_idx is not None and q_idx not in seen_queries)
        new_struct = int(_passage_structural_aspect(p) not in seen_struct)
        return (new_global_q, new_source_q, new_struct, p.rerank_score)

    return max(candidates, key=_novelty_rank)


__all__ = [
    "RetrievalCoverageMatrix",
    "SourceCoverageRow",
    "SourceCoverageStatus",
    "build_coverage_matrix",
    "select_quota_stratified_passages",
]
