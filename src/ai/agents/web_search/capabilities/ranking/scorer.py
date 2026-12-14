"""Multi-query lexical matrix scoring, authority bonus, and selective deep-fetch URL triage."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from itertools import pairwise
from typing import Final
from urllib.parse import urlparse

from ai.agents.web_search.capabilities.ranking.deduplicator import (
    canonicalize_url,
    compute_canonical_id,
)
from ai.agents.web_search.capabilities.ranking.sanitizer import tokenize_web_text
from ai.agents.web_search.capabilities.search.contracts import SearchHit

_HIGH_TRUST_DOMAINS: tuple[str, ...] = (
    "arxiv.org",
    "openalex.org",
    "doi.org",
    "acm.org",
    "ieee.org",
    "nature.com",
    "springer.com",
    "sciencedirect.com",
    "ncbi.nlm.nih.gov",
    "github.com",
    "huggingface.co",
    "pytorch.org",
    "python.org",
)
_RECENCY_WINDOW_YEARS: Final[int] = 4

PreparedQuery = tuple[list[str], list[tuple[str, str]]]


def _authority_bonus(hit: SearchHit, *, current_year: int | None = None) -> float:
    """Compute bounded domain-trust, scholarly identifier, recency, and citation bonus."""
    bonus = 0.0
    if hit.category == "scholar" or hit.doi or hit.arxiv_id:
        bonus += 0.12
    host = (urlparse(hit.url).hostname or "").lower()
    if (
        host.endswith((".edu", ".gov"))
        or ".ac." in host
        or ".edu." in host
        or ".gov." in host
        or host.startswith("docs.")
        or any(host == d or host.endswith(f".{d}") for d in _HIGH_TRUST_DOMAINS)
    ):
        bonus += 0.08
    ref_year = current_year if current_year is not None else datetime.now(UTC).year
    if hit.published_year is not None and hit.published_year >= ref_year - _RECENCY_WINDOW_YEARS:
        bonus += 0.05
    if hit.citation_count is not None and hit.citation_count > 0:
        bonus += min(0.08, 0.02 * math.log10(1 + hit.citation_count))
    return bonus


def tokenize_query(query: str) -> PreparedQuery:
    """Tokenize a single query into `(unigrams, bigrams)`."""
    q_tokens = tokenize_web_text(query)
    return q_tokens, list(pairwise(q_tokens))


def normalize_query_list(
    query: str | Sequence[str],
    extra_queries: Sequence[str] = (),
) -> list[str]:
    """Deduplicate non-empty queries preserving first-seen casing and order."""
    raw_items = [query, *extra_queries] if isinstance(query, str) else [*query, *extra_queries]
    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        cleaned = item.strip()
        low = cleaned.lower()
        if cleaned and low not in seen:
            seen.add(low)
            deduped.append(cleaned)
    return deduped


def prepare_queries(
    query: str | Sequence[str],
    extra_queries: Sequence[str] = (),
) -> list[PreparedQuery]:
    """Prepare normalized queries into unigram/bigram feature tuples."""
    normalized = normalize_query_list(query, extra_queries)
    return [tokenize_query(q) for q in normalized] if normalized else [([], [])]


def _lexical_cell(
    haystack_set: set[str],
    haystack_bigrams: set[tuple[str, str]],
    q_tokens: Sequence[str],
    q_bigrams: Sequence[tuple[str, str]],
) -> float:
    if not q_tokens:
        return 0.25
    unigram_recall = sum(1 for tok in q_tokens if tok in haystack_set) / len(q_tokens)
    bigram_recall = (
        sum(1 for bg in q_bigrams if bg in haystack_bigrams) / len(q_bigrams)
        if q_bigrams
        else unigram_recall
    )
    return 0.7 * unigram_recall + 0.3 * bigram_recall


def score_hit_matrix_row(
    prepared_queries: Sequence[PreparedQuery],
    hit: SearchHit,
) -> tuple[float, tuple[float, ...]]:
    """Compute O(Q) lexical row `L[i, :]` and multi-query relevance for `hit`."""
    haystack_tokens = tokenize_web_text(f"{hit.title} {hit.snippet} {hit.content[:1500]}")
    if not haystack_tokens:
        fallback = round(min(1.0, max(0.0, hit.score * 0.25)), 4)
        return fallback, (0.0,) * len(prepared_queries)

    haystack_set = set(haystack_tokens)
    haystack_bigrams = set(pairwise(haystack_tokens))
    row = tuple(
        _lexical_cell(haystack_set, haystack_bigrams, q_toks, q_bgs)
        for q_toks, q_bgs in prepared_queries
    )
    lexical = 0.85 * max(row) + 0.15 * (sum(row) / len(row)) if row else 0.25
    provider_prior = min(0.2, max(0.0, hit.score) * 0.2)
    raw_score = 0.65 * lexical + provider_prior + _authority_bonus(hit)
    return round(min(1.0, max(0.0, raw_score)), 4), row


def score_search_hit(query: str, hit: SearchHit) -> float:
    """Deterministically score a hit in `[0.0, 1.0]` combining lexical match & provenance."""
    return score_hit_matrix_row([tokenize_query(query)], hit)[0]


def score_search_hits(
    query: str | Sequence[str],
    hits: Sequence[SearchHit],
    *,
    queries: Sequence[str] = (),
) -> list[tuple[SearchHit, float]]:
    """Score M hits across Q active queries `[standalone, *sub_queries]` in O(M * Q)."""
    prepared = prepare_queries(query, queries)
    return [(hit, score_hit_matrix_row(prepared, hit)[0]) for hit in hits]


def select_urls_for_deep_fetch(
    scored_hits: Sequence[tuple[SearchHit, float]],
    *,
    max_deep_fetch: int,
    seed_urls: Sequence[str] = (),
    min_existing_content_chars: int = 320,
) -> list[SearchHit]:
    """Select only Top-K URLs that actually lack full body text or were user-seeded."""
    if max_deep_fetch <= 0:
        return []

    seed_canon = {c for url in seed_urls if (c := canonicalize_url(url))}
    indexed = [
        (hit, score, compute_canonical_id(url=hit.url, doi=hit.doi, arxiv_id=hit.arxiv_id))
        for hit, score in scored_hits
    ]
    selected: list[SearchHit] = []
    seen_ids: set[str] = set()

    for hit, _score, cid in indexed:
        if canonicalize_url(hit.url) in seed_canon and cid not in seen_ids:
            seen_ids.add(cid)
            selected.append(hit)
            if len(selected) >= max_deep_fetch:
                return selected

    ordered = sorted(indexed, key=lambda item: item[1], reverse=True)
    for hit, _score, cid in ordered:
        if cid in seen_ids or len(hit.content.strip()) >= min_existing_content_chars:
            continue
        seen_ids.add(cid)
        selected.append(hit)
        if len(selected) >= max_deep_fetch:
            break

    return selected


__all__ = [
    "PreparedQuery",
    "_authority_bonus",
    "normalize_query_list",
    "prepare_queries",
    "score_hit_matrix_row",
    "score_search_hit",
    "score_search_hits",
    "select_urls_for_deep_fetch",
    "tokenize_query",
]
