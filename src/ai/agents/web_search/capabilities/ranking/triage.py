"""Fetched evidence enrichment, sub-query/domain quota curation, IPI sanitization & repack."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final
from urllib.parse import urlparse

from ai.agents.web_search.capabilities.fetch.contracts import FetchResult
from ai.agents.web_search.capabilities.fetch.extractor import (
    extract_academic_identifiers,
)
from ai.agents.web_search.capabilities.ranking.contracts import (
    BlockedSourceReport,
    CuratedEvidenceBatch,
    RankedWebEvidence,
)
from ai.agents.web_search.capabilities.ranking.deduplicator import (
    canonicalize_url,
    compute_canonical_id,
    deduplicate_hits,
)
from ai.agents.web_search.capabilities.ranking.sanitizer import (
    sanitize_untrusted_web_text,
)
from ai.agents.web_search.capabilities.ranking.scorer import (
    PreparedQuery,
    _authority_bonus,
    normalize_query_list,
    score_hit_matrix_row,
    tokenize_query,
)
from ai.agents.web_search.capabilities.search.contracts import SearchHit
from ai.shared.citations.snippets import format_citation_snippet
from ai.shared.retrieval.ordering import edge_priority_reorder

_DEFAULT_MAX_PER_DOMAIN: Final[int] = 2
_DIRECT_SNIPPET_MAX_CHARS: Final[int] = 360
_PREVIEW_SNIPPET_MAX_CHARS: Final[int] = 280
_STANDALONE_FETCH_BASE_SCORE: Final[float] = 0.9
_DIRECT_SEED_MIN_SCORE: Final[float] = 0.5

_ScoredCandidate = tuple[SearchHit, float, bool, tuple[float, ...]]


def _index_fetch_results(
    fetch_results: Sequence[FetchResult],
) -> tuple[dict[str, FetchResult], list[BlockedSourceReport]]:
    fetch_by_id: dict[str, FetchResult] = {}
    blocked_reports: list[BlockedSourceReport] = []
    seen_blocked_urls: set[str] = set()
    for res in fetch_results:
        cid = compute_canonical_id(
            url=res.url, doi=res.identifiers.doi, arxiv_id=res.identifiers.arxiv_id
        )
        fetch_by_id[cid] = res
        fetch_by_id[canonicalize_url(res.url)] = res
        if res.is_blocked and res.blocked_reason is not None:
            canon_u = canonicalize_url(res.url) or res.url
            if canon_u not in seen_blocked_urls:
                seen_blocked_urls.add(canon_u)
                blocked_reports.append(
                    BlockedSourceReport(
                        url=res.url,
                        reason=res.blocked_reason,
                        doi=res.identifiers.doi,
                        arxiv_id=res.identifiers.arxiv_id,
                    )
                )
    return fetch_by_id, blocked_reports


def _enrich_hits(
    *,
    prepared_queries: Sequence[PreparedQuery],
    deduped: Sequence[SearchHit],
    fetch_by_id: dict[str, FetchResult],
    seed_keys: set[str],
) -> tuple[list[_ScoredCandidate], set[str]]:
    candidates: list[_ScoredCandidate] = []
    represented_ids: set[str] = set()

    for hit in deduped:
        cid = compute_canonical_id(url=hit.url, doi=hit.doi, arxiv_id=hit.arxiv_id)
        url_key = canonicalize_url(hit.url)
        represented_ids.update((cid, url_key))

        fetched = fetch_by_id.get(cid) or fetch_by_id.get(url_key)
        enriched = hit
        is_direct_seed = url_key in seed_keys
        if fetched is not None and not fetched.is_blocked and fetched.markdown.strip():
            snip = hit.snippet or format_citation_snippet(
                fetched.markdown, max_chars=_DIRECT_SNIPPET_MAX_CHARS
            )
            enriched = SearchHit(
                provider=hit.provider,
                category=hit.category,
                title=fetched.title or hit.title,
                url=fetched.final_url or hit.url,
                snippet=snip,
                content=fetched.markdown,
                doi=hit.doi or fetched.identifiers.doi,
                arxiv_id=hit.arxiv_id or fetched.identifiers.arxiv_id,
                pmid=hit.pmid or fetched.identifiers.pmid,
                authors=hit.authors or fetched.authors,
                published_year=hit.published_year or fetched.published_year,
                citation_count=hit.citation_count,
                open_access_pdf_url=hit.open_access_pdf_url or fetched.open_access_pdf_url,
                score=hit.score,
            )
            if fetched.stage_resolved == "client_supplied":
                is_direct_seed = True

        score, row = score_hit_matrix_row(prepared_queries, enriched)
        candidates.append((enriched, score, is_direct_seed, row))
    return candidates, represented_ids


def _promote_standalone_fetches(
    *,
    prepared_queries: Sequence[PreparedQuery],
    fetch_results: Sequence[FetchResult],
    represented_ids: set[str],
    seed_keys: set[str],
) -> list[_ScoredCandidate]:
    """Promote standalone fetched URLs (direct_url mode or external_sources) absent from hits."""
    promoted: list[_ScoredCandidate] = []
    for res in fetch_results:
        if res.is_blocked or not res.markdown.strip():
            continue
        cid = compute_canonical_id(
            url=res.url, doi=res.identifiers.doi, arxiv_id=res.identifiers.arxiv_id
        )
        url_key = canonicalize_url(res.url)
        if cid in represented_ids or url_key in represented_ids:
            continue
        represented_ids.update((cid, url_key))

        derived = res.identifiers.merge(extract_academic_identifiers(res.url))
        is_scholar = bool(derived.doi or derived.arxiv_id or derived.pmid)
        synthetic = SearchHit(
            provider=res.stage_resolved or "direct_fetch",
            category="scholar" if is_scholar else "web",
            title=res.title or res.url,
            url=res.final_url or res.url,
            snippet=format_citation_snippet(res.markdown, max_chars=_DIRECT_SNIPPET_MAX_CHARS),
            content=res.markdown,
            doi=derived.doi,
            arxiv_id=derived.arxiv_id,
            pmid=derived.pmid,
            authors=res.authors,
            published_year=res.published_year,
            open_access_pdf_url=res.open_access_pdf_url,
            score=_STANDALONE_FETCH_BASE_SCORE,
        )
        min_direct_score = (
            _DIRECT_SEED_MIN_SCORE
            if url_key in seed_keys or res.stage_resolved == "client_supplied"
            else 0.0
        )
        raw_score, row = score_hit_matrix_row(prepared_queries, synthetic)
        promoted.append((synthetic, max(min_direct_score, raw_score), True, row))
    return promoted


def _project_ranked_evidence(
    top_pairs: Sequence[tuple[SearchHit, float]], *, query: str = ""
) -> tuple[RankedWebEvidence, ...]:
    ranked_list: list[RankedWebEvidence] = []
    for hit, score in top_pairs:
        source_id = compute_canonical_id(url=hit.url, doi=hit.doi, arxiv_id=hit.arxiv_id)
        body_raw = hit.content or hit.snippet
        sanitized = (
            sanitize_untrusted_web_text(body_raw, source_url=hit.url, query=query)
            if body_raw
            else ""
        )
        snip = hit.snippet or format_citation_snippet(
            body_raw, max_chars=_PREVIEW_SNIPPET_MAX_CHARS
        )
        ranked_list.append(
            RankedWebEvidence(
                source_id=source_id,
                title=hit.title,
                url=hit.url,
                snippet=snip,
                content=sanitized,
                provider=hit.provider,
                category=hit.category,
                doi=hit.doi,
                arxiv_id=hit.arxiv_id,
                authors=hit.authors,
                published_year=hit.published_year,
                open_access_pdf_url=hit.open_access_pdf_url,
                score=score,
            )
        )
    return tuple(ranked_list)


def _domain_bucket(url: str) -> str:
    return (urlparse(url).hostname or "").strip(".").lower().removeprefix("www.")


def _extract_exempt_domains(
    allowed_domains: Sequence[str], seed_urls: Sequence[str]
) -> tuple[str, ...]:
    exempt = [
        cleaned
        for raw in allowed_domains
        if (cleaned := raw.strip().strip(".").lower().removeprefix("*.").removeprefix("www."))
        and cleaned != "*"
    ]
    exempt.extend(dom for seed_url in seed_urls if (dom := _domain_bucket(seed_url)))
    return tuple(dict.fromkeys(exempt))


def _select_quota_diverse_hits(
    eligible: Sequence[_ScoredCandidate],
    *,
    top_k: int,
    num_queries: int,
    has_sub_queries: bool,
    max_per_domain: int,
    exempt_domains: tuple[str, ...],
) -> list[tuple[SearchHit, float]]:
    """Guarantee top hit per sub-query and enforce `max_per_domain` diversity cap."""
    if top_k <= 0 or not eligible:
        return []

    ordered = sorted(eligible, key=lambda item: item[1], reverse=True)
    chosen_indices: set[int] = set()
    domain_counts: dict[str, int] = {}
    selected: list[tuple[SearchHit, float]] = []

    def _can_take(idx: int) -> bool:
        if idx in chosen_indices:
            return False
        hit, _sc, is_direct, _row = ordered[idx]
        if is_direct or max_per_domain <= 0:
            return True
        dom = _domain_bucket(hit.url)
        if not dom or any(dom == ex or dom.endswith(f".{ex}") for ex in exempt_domains):
            return True
        return domain_counts.get(dom, 0) < max_per_domain

    def _take(idx: int) -> None:
        chosen_indices.add(idx)
        hit, sc, _is_direct, _row = ordered[idx]
        if dom := _domain_bucket(hit.url):
            domain_counts[dom] = domain_counts.get(dom, 0) + 1
        selected.append((hit, sc))

    query_order = (
        [*range(1, num_queries), 0]
        if has_sub_queries and num_queries > 1
        else list(range(num_queries))
    )
    for q_idx in query_order:
        if len(selected) >= top_k:
            break
        matching = [
            idx
            for idx in range(len(ordered))
            if _can_take(idx) and q_idx < len(ordered[idx][3]) and ordered[idx][3][q_idx] > 0.0
        ]
        if matching:
            best_idx = max(
                matching,
                key=lambda idx: (
                    round(
                        0.65 * ordered[idx][3][q_idx]
                        + min(0.2, max(0.0, ordered[idx][0].score) * 0.2)
                        + _authority_bonus(ordered[idx][0]),
                        4,
                    ),
                    ordered[idx][1],
                ),
            )
            _take(best_idx)

    for direct_pass in (True, False):
        for idx in range(len(ordered)):
            if len(selected) >= top_k:
                break
            if (not direct_pass or ordered[idx][2]) and _can_take(idx):
                _take(idx)

    selected.sort(key=lambda pair: pair[1], reverse=True)
    return selected


def curate_evidence_batch(
    *,
    query: str = "",
    queries: Sequence[str] = (),
    hits: Sequence[SearchHit],
    fetch_results: Sequence[FetchResult],
    seed_urls: Sequence[str] = (),
    allowed_domains: Sequence[str] = (),
    max_per_domain: int = _DEFAULT_MAX_PER_DOMAIN,
    top_k: int = 6,
    min_score: float = 0.05,
    already_deduplicated: bool = False,
) -> CuratedEvidenceBatch:
    """Merge fetched pages into hits, filter noise, stratify diversity, sanitize IPI & Repack."""
    deduped = hits if already_deduplicated else deduplicate_hits(hits)
    seed_keys = {c for u in seed_urls if (c := canonicalize_url(u))}
    active_queries = normalize_query_list(query, queries)
    prepared = [tokenize_query(q) for q in active_queries] if active_queries else [([], [])]

    fetch_by_id, blocked_reports = _index_fetch_results(fetch_results)
    candidates, represented_ids = _enrich_hits(
        prepared_queries=prepared, deduped=deduped, fetch_by_id=fetch_by_id, seed_keys=seed_keys
    )
    candidates.extend(
        _promote_standalone_fetches(
            prepared_queries=prepared,
            fetch_results=fetch_results,
            represented_ids=represented_ids,
            seed_keys=seed_keys,
        )
    )
    eligible = [
        c
        for c in candidates
        if c[1] >= min_score or (c[2] and bool((c[0].content or c[0].snippet).strip()))
    ]
    selected_pairs = _select_quota_diverse_hits(
        eligible,
        top_k=max(0, top_k),
        num_queries=len(prepared),
        has_sub_queries=bool(queries),
        max_per_domain=max_per_domain,
        exempt_domains=_extract_exempt_domains(allowed_domains, seed_urls),
    )
    ranked_desc = _project_ranked_evidence(
        selected_pairs, query=" ".join(active_queries) if active_queries else query
    )
    return CuratedEvidenceBatch(
        repacked=edge_priority_reorder(ranked_desc),
        ranked_desc=ranked_desc,
        blocked_sources=tuple(blocked_reports),
    )


__all__ = ["curate_evidence_batch"]
