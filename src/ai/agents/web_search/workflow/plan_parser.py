"""Structured search-plan parsing and deduplicated fetch-request assembly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from ai.agent_runtime.workflow.turn import dedupe_str_list
from ai.agents.web_search.capabilities.fetch.contracts import (
    AcademicIdentifiers,
    FetchRequest,
)
from ai.agents.web_search.capabilities.fetch.extractor import (
    extract_academic_identifiers,
)
from ai.agents.web_search.capabilities.ranking.deduplicator import (
    canonicalize_url,
    compute_canonical_id,
)
from ai.agents.web_search.capabilities.search.contracts import SearchHit
from ai.agents.web_search.capabilities.search.scope import is_url_in_scope
from ai.agents.web_search.workflow.contracts import VALID_MODES, SearchMode, SearchPlan
from ai.shared.llm.output import parse_json_object


def parse_search_plan(
    raw_text: str,
    *,
    fallback_query: str,
    max_sub_queries: int,
    has_seed_urls: bool,
    mode_override: SearchMode | None,
) -> SearchPlan:
    """Parse planner JSON response into a bounded, mode-validated `SearchPlan`."""
    default_mode: SearchMode = (
        mode_override
        if mode_override is not None
        else ("direct_url" if has_seed_urls else "hybrid")
    )
    payload = parse_json_object(raw_text)
    if payload is None:
        return SearchPlan(
            standalone_query=fallback_query,
            mode=default_mode,
            sub_queries=() if default_mode == "direct_url" else (fallback_query,),
        )

    standalone = str(payload.get("standalone_query") or fallback_query).strip() or fallback_query
    raw_mode = str(payload.get("mode") or default_mode).strip().lower()
    if mode_override is not None:
        resolved_mode: SearchMode = mode_override
    elif raw_mode in VALID_MODES:
        resolved_mode = cast(SearchMode, raw_mode)
    else:
        resolved_mode = default_mode

    if resolved_mode == "direct_url" and not has_seed_urls:
        resolved_mode = "hybrid"

    queries = dedupe_str_list(payload.get("sub_queries"), max_items=max_sub_queries)
    if resolved_mode != "direct_url" and not queries:
        queries = [standalone]

    return SearchPlan(
        standalone_query=standalone,
        mode=resolved_mode,
        sub_queries=tuple(queries),
    )


def build_fetch_requests(
    *,
    seed_urls: tuple[str, ...],
    client_sources: tuple[Any, ...],
    to_fetch_hits: Sequence[SearchHit],
    allowed_domains: tuple[str, ...],
    blocked_domains: tuple[str, ...],
) -> list[FetchRequest]:
    """Deduplicate fetch requests across seed URLs, caller-supplied sources, and search hits."""
    fetch_requests: list[FetchRequest] = []
    queued_keys: set[str] = set()

    scoped_client_sources = tuple(
        src
        for src in client_sources
        if is_url_in_scope(
            src.url,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
    )

    def _enqueue(url: str, *, identifiers_hint: AcademicIdentifiers | None = None) -> None:
        canon_url = canonicalize_url(url) or url.strip()
        derived = extract_academic_identifiers(url)
        merged_ids = derived.merge(identifiers_hint) if identifiers_hint is not None else derived
        cid = compute_canonical_id(url=url, doi=merged_ids.doi, arxiv_id=merged_ids.arxiv_id)
        if cid in queued_keys or canon_url in queued_keys:
            return
        queued_keys.add(cid)
        queued_keys.add(canon_url)
        fetch_requests.append(
            FetchRequest(
                url=url,
                identifiers=merged_ids,
                client_sources=scoped_client_sources,
                allowed_domains=allowed_domains,
                blocked_domains=blocked_domains,
            )
        )

    for url in seed_urls:
        _enqueue(url)
    for src in scoped_client_sources:
        _enqueue(src.url)
    for hit in to_fetch_hits:
        if not is_url_in_scope(
            hit.url,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        ):
            continue
        _enqueue(
            hit.url,
            identifiers_hint=AcademicIdentifiers(
                doi=hit.doi,
                arxiv_id=hit.arxiv_id,
                pmid=hit.pmid,
            ),
        )

    return fetch_requests


__all__ = ["build_fetch_requests", "parse_search_plan"]
