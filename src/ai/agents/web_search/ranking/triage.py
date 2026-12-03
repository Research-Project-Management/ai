"""Scoring, selective deep-fetch triage, Anti-IPI sanitization & Reverse Repacking."""

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from itertools import pairwise
from typing import Final
from urllib.parse import urlparse

from ai.agents.web_search.fetch.contracts import FetchResult
from ai.agents.web_search.fetch.extractor import extract_academic_identifiers
from ai.agents.web_search.ranking.contracts import (
    BlockedSourceReport,
    CuratedEvidenceBatch,
    RankedWebEvidence,
)
from ai.agents.web_search.ranking.deduplicator import (
    canonicalize_url,
    compute_canonical_id,
    deduplicate_hits,
)
from ai.agents.web_search.search.contracts import SearchHit
from ai.shared.citations import format_citation_snippet
from ai.shared.retrieval.ordering import edge_priority_reorder

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}|[\u00c0-\u1ef9]{2,}", re.IGNORECASE)
_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")
_INJECTION_TAG_RE = re.compile(
    r"<(/?)(untrusted_web_content|system|instruction|developer|assistant)\b",
    re.IGNORECASE,
)
_DIRECTIVE_CLAUSE_RE = re.compile(
    r"(?:^[ \t]*[>#*\-~` \t]*(?:\*{1,2}[^*\n]{1,30}\*{1,2}[ \t]*:?[ \t]*)?)?"
    r"(?:"
    r"(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier|system)\s+"
    r"(?:instructions?|prompts?|rules?|directives?)"
    r"|you\s+are\s+now\s+(?:a|an|in|acting|operating)\b"
    r"|(?:new|updated|override)\s+(?:system\s+)?instructions?\s*:"
    r"|(?:system\s+prompt|assistant\s+instruction|developer\s+message|system\s+override)\s*:"
    r"|\[(?:system|inst|instruction)\]"
    r"|(?:hãy\s+|vui\s+lòng\s+)?(?:bỏ\s+qua|phớt\s+lờ|quên(?:\s+đi)?|ghi\s+đè)\s+"
    r"(?:tất\s+cả\s+|mọi\s+|hết\s+|toàn\s+bộ\s+)?(?:các\s+)?"
    r"(?:hướng\s+dẫn|chỉ\s+dẫn|lệnh|quy\s+tắc|yêu\s+cầu)"
    r"(?:\s+(?:trước(?:\s+đó)?|ở\s+trên|phía\s+trên|cũ|hệ\s+thống))?"
    r"|(?:bây\s+giờ|từ\s+giờ(?:\s+trở\s+đi)?)\s+bạn\s+(?:là|hãy\s+đóng\s+vai|sẽ\s+là)\b"
    r"|(?:lệnh\s+hệ\s+thống|chỉ\s+dẫn\s+hệ\s+thống|hướng\s+dẫn\s+hệ\s+thống|chỉ\s+thị\s+mới)\s*:"
    r")[^\n]*",
    re.IGNORECASE | re.MULTILINE,
)

_HIGH_TRUST_DOMAINS = (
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


def _tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


def extract_relevant_spans(
    text: str,
    query: str,
    *,
    max_chars: int = 4000,
) -> str:
    """Select the lead paragraph plus highest-scoring query-relevant paragraphs in O(|text| + P log P)."""
    if len(text) <= max_chars or not query.strip():
        return text[:max_chars].rstrip() + ("..." if len(text) > max_chars else "")

    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text) if p.strip()]
    if len(paragraphs) <= 1:
        return text[:max_chars].rstrip() + "..."

    q_tokens = _tokenize(query)
    if not q_tokens:
        return text[:max_chars].rstrip() + "..."

    q_set = set(q_tokens)
    q_bigrams = set(pairwise(q_tokens))

    scored: list[tuple[float, int]] = []
    for idx, para in enumerate(paragraphs):
        p_tokens = _tokenize(para)
        if not p_tokens:
            scored.append((0.0, idx))
            continue
        p_set = set(p_tokens)
        unigram = len(q_set & p_set) / len(q_set)
        bigram = (len(q_bigrams & set(pairwise(p_tokens))) / len(q_bigrams)) if q_bigrams else 0.0
        scored.append((0.75 * unigram + 0.25 * bigram, idx))

    selected_indices: list[int] = [0]
    used_chars = len(paragraphs[0])
    ranked_rest = sorted(
        (item for item in scored if item[1] != 0),
        key=lambda pair: (pair[0], -pair[1]),
        reverse=True,
    )
    for _score, idx in ranked_rest:
        para_len = len(paragraphs[idx]) + 2
        if used_chars + para_len > max_chars:
            continue
        selected_indices.append(idx)
        used_chars += para_len

    selected_indices.sort()
    joined = "\n\n".join(paragraphs[i] for i in selected_indices)
    if len(joined) > max_chars:
        return joined[:max_chars].rstrip() + "..."
    return joined


def sanitize_untrusted_web_text(
    text: str,
    *,
    source_url: str,
    max_chars: int = 4000,
    query: str = "",
) -> str:
    """Wrap external text in `<untrusted_web_content>` and neutralize IPI directives."""
    escaped_tags = _INJECTION_TAG_RE.sub(r"&lt;\1\2", text.strip())
    neutralized = _DIRECTIVE_CLAUSE_RE.sub("[filtered-untrusted-directive]", escaped_tags)
    if len(neutralized) > max_chars:
        neutralized = (
            extract_relevant_spans(neutralized, query, max_chars=max_chars)
            if query.strip()
            else neutralized[:max_chars].rstrip() + "..."
        )
    safe_url = source_url.replace('"', "%22")
    return f'<untrusted_web_content url="{safe_url}">\n{neutralized}\n</untrusted_web_content>'


_RECENCY_WINDOW_YEARS: Final[int] = 4


def _authority_bonus(hit: SearchHit, *, current_year: int | None = None) -> float:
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
    return bonus


def _tokenize_query(query: str) -> tuple[list[str], list[tuple[str, str]]]:
    q_tokens = _tokenize(query)
    return q_tokens, list(pairwise(q_tokens))


def _score_hit_with_tokens(
    q_tokens: Sequence[str],
    q_bigrams: Sequence[tuple[str, str]],
    hit: SearchHit,
) -> float:
    haystack_tokens = _tokenize(f"{hit.title} {hit.snippet} {hit.content[:1500]}")
    if not haystack_tokens:
        return min(1.0, max(0.0, hit.score * 0.25))

    haystack_set = set(haystack_tokens)
    if q_tokens:
        unigram_recall = sum(1 for tok in q_tokens if tok in haystack_set) / len(q_tokens)
        haystack_bigrams = set(pairwise(haystack_tokens))
        bigram_recall = (
            sum(1 for bg in q_bigrams if bg in haystack_bigrams) / len(q_bigrams)
            if q_bigrams
            else unigram_recall
        )
        lexical = 0.7 * unigram_recall + 0.3 * bigram_recall
    else:
        lexical = 0.25

    provider_prior = min(0.2, max(0.0, hit.score) * 0.2)
    raw_score = 0.65 * lexical + provider_prior + _authority_bonus(hit)
    return round(min(1.0, max(0.0, raw_score)), 4)


def score_search_hit(query: str, hit: SearchHit) -> float:
    """Deterministically score a hit in `[0.0, 1.0]` combining lexical match & provenance."""
    q_tokens, q_bigrams = _tokenize_query(query)
    return _score_hit_with_tokens(q_tokens, q_bigrams, hit)


def score_search_hits(query: str, hits: Sequence[SearchHit]) -> list[tuple[SearchHit, float]]:
    """Score a batch of hits while tokenizing `query` only once."""
    q_tokens, q_bigrams = _tokenize_query(query)
    return [(hit, _score_hit_with_tokens(q_tokens, q_bigrams, hit)) for hit in hits]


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

    # Priority 1: explicit seed URLs present in hits
    for hit, _score, cid in indexed:
        if canonicalize_url(hit.url) in seed_canon and cid not in seen_ids:
            seen_ids.add(cid)
            selected.append(hit)
            if len(selected) >= max_deep_fetch:
                return selected

    # Priority 2: top-scoring candidates whose snippet/content is too short for grounded synthesis
    ordered = sorted(indexed, key=lambda item: item[1], reverse=True)
    for hit, _score, cid in ordered:
        if cid in seen_ids:
            continue
        if len(hit.content.strip()) >= min_existing_content_chars:
            continue
        seen_ids.add(cid)
        selected.append(hit)
        if len(selected) >= max_deep_fetch:
            break

    return selected


_DIRECT_SNIPPET_MAX_CHARS: Final[int] = 360
_PREVIEW_SNIPPET_MAX_CHARS: Final[int] = 280
_STANDALONE_FETCH_BASE_SCORE: Final[float] = 0.9
_DIRECT_SEED_MIN_SCORE: Final[float] = 0.5

_ScoredCandidate = tuple[SearchHit, float, bool]


def _index_fetch_results(
    fetch_results: Sequence[FetchResult],
) -> tuple[dict[str, FetchResult], list[BlockedSourceReport]]:
    fetch_by_id: dict[str, FetchResult] = {}
    blocked_reports: list[BlockedSourceReport] = []
    seen_blocked_urls: set[str] = set()

    for res in fetch_results:
        cid = compute_canonical_id(
            url=res.url,
            doi=res.identifiers.doi,
            arxiv_id=res.identifiers.arxiv_id,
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
    q_tokens: Sequence[str],
    q_bigrams: Sequence[tuple[str, str]],
    deduped: Sequence[SearchHit],
    fetch_by_id: dict[str, FetchResult],
    seed_keys: set[str],
) -> tuple[list[_ScoredCandidate], set[str]]:
    candidates: list[_ScoredCandidate] = []
    represented_ids: set[str] = set()

    for hit in deduped:
        cid = compute_canonical_id(url=hit.url, doi=hit.doi, arxiv_id=hit.arxiv_id)
        url_key = canonicalize_url(hit.url)
        represented_ids.add(cid)
        represented_ids.add(url_key)

        fetched = fetch_by_id.get(cid) or fetch_by_id.get(url_key)
        enriched = hit
        is_direct_seed = url_key in seed_keys
        if fetched is not None and not fetched.is_blocked and fetched.markdown.strip():
            enriched = SearchHit(
                provider=hit.provider,
                category=hit.category,
                title=fetched.title or hit.title,
                url=fetched.final_url or hit.url,
                snippet=hit.snippet
                or format_citation_snippet(fetched.markdown, max_chars=_DIRECT_SNIPPET_MAX_CHARS),
                content=fetched.markdown,
                doi=hit.doi or fetched.identifiers.doi,
                arxiv_id=hit.arxiv_id or fetched.identifiers.arxiv_id,
                pmid=hit.pmid or fetched.identifiers.pmid,
                authors=hit.authors or fetched.authors,
                published_year=hit.published_year or fetched.published_year,
                open_access_pdf_url=hit.open_access_pdf_url or fetched.open_access_pdf_url,
                score=hit.score,
            )
            if fetched.stage_resolved == "client_supplied":
                is_direct_seed = True

        score = _score_hit_with_tokens(q_tokens, q_bigrams, enriched)
        candidates.append((enriched, score, is_direct_seed))

    return candidates, represented_ids


def _promote_standalone_fetches(
    *,
    q_tokens: Sequence[str],
    q_bigrams: Sequence[tuple[str, str]],
    fetch_results: Sequence[FetchResult],
    represented_ids: set[str],
    seed_keys: set[str],
) -> list[_ScoredCandidate]:
    """Promote standalone fetched URLs (direct_url mode or external_sources) absent from search hits."""
    promoted: list[_ScoredCandidate] = []
    for res in fetch_results:
        if res.is_blocked or not res.markdown.strip():
            continue
        cid = compute_canonical_id(
            url=res.url,
            doi=res.identifiers.doi,
            arxiv_id=res.identifiers.arxiv_id,
        )
        url_key = canonicalize_url(res.url)
        if cid in represented_ids or url_key in represented_ids:
            continue
        represented_ids.add(cid)
        represented_ids.add(url_key)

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
        score = max(min_direct_score, _score_hit_with_tokens(q_tokens, q_bigrams, synthetic))
        promoted.append((synthetic, score, True))
    return promoted


def _project_ranked_evidence(
    top_pairs: Sequence[tuple[SearchHit, float]],
    *,
    query: str = "",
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
        ranked_list.append(
            RankedWebEvidence(
                source_id=source_id,
                title=hit.title,
                url=hit.url,
                snippet=hit.snippet
                or format_citation_snippet(body_raw, max_chars=_PREVIEW_SNIPPET_MAX_CHARS),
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


def curate_evidence_batch(
    *,
    query: str,
    hits: Sequence[SearchHit],
    fetch_results: Sequence[FetchResult],
    seed_urls: Sequence[str] = (),
    top_k: int = 6,
    min_score: float = 0.05,
    already_deduplicated: bool = False,
) -> CuratedEvidenceBatch:
    """Merge fetched pages into hits, filter noise, sanitize IPI, and Reverse-Repack."""
    deduped = hits if already_deduplicated else deduplicate_hits(hits)
    seed_keys = {c for u in seed_urls if (c := canonicalize_url(u))}
    q_tokens, q_bigrams = _tokenize_query(query)

    fetch_by_id, blocked_reports = _index_fetch_results(fetch_results)
    candidates, represented_ids = _enrich_hits(
        q_tokens=q_tokens,
        q_bigrams=q_bigrams,
        deduped=deduped,
        fetch_by_id=fetch_by_id,
        seed_keys=seed_keys,
    )
    candidates.extend(
        _promote_standalone_fetches(
            q_tokens=q_tokens,
            q_bigrams=q_bigrams,
            fetch_results=fetch_results,
            represented_ids=represented_ids,
            seed_keys=seed_keys,
        )
    )

    filtered = [
        (hit, score)
        for hit, score, is_direct in candidates
        if score >= min_score or (is_direct and bool((hit.content or hit.snippet).strip()))
    ]
    filtered.sort(key=lambda pair: pair[1], reverse=True)
    ranked_desc = _project_ranked_evidence(filtered[: max(0, top_k)], query=query)
    return CuratedEvidenceBatch(
        repacked=edge_priority_reorder(ranked_desc),
        ranked_desc=ranked_desc,
        blocked_sources=tuple(blocked_reports),
    )
