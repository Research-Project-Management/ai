"""Retrieve node for `web_search_agent`: multi-provider search, ranking, and safe URL fetch."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agent_runtime.workflow.turn import dedupe_str_list
from ai.agents.web_search.capabilities.fetch.ladder import UrlFetchLadder
from ai.agents.web_search.capabilities.ranking.deduplicator import deduplicate_hits
from ai.agents.web_search.capabilities.ranking.scorer import (
    score_search_hits,
    select_urls_for_deep_fetch,
)
from ai.agents.web_search.capabilities.ranking.triage import curate_evidence_batch
from ai.agents.web_search.capabilities.search.contracts import SearchHit, SearchQuery
from ai.agents.web_search.capabilities.search.registry import SearchProviderRegistry
from ai.agents.web_search.capabilities.search.scope import is_url_in_scope
from ai.agents.web_search.workflow.contracts import SearchMode, WebSearchAgentConfig
from ai.agents.web_search.workflow.plan_parser import build_fetch_requests
from ai.agents.web_search.workflow.state import WebSearchState


async def run_retrieve(
    state: WebSearchState,
    config: RunnableConfig,
    *,
    search_registry: SearchProviderRegistry,
    fetch_ladder: UrlFetchLadder,
    agent_config: WebSearchAgentConfig,
) -> dict[str, Any]:
    """Run multi-provider search, deduplicate candidates, fetch URLs, and rank evidence."""
    del config
    base_query = str(state.get("query") or "")
    standalone = str(state.get("standalone_query") or base_query).strip()
    mode: SearchMode = state.get("planned_mode") or "hybrid"
    sub_queries = list(state.get("sub_queries") or ([standalone] if standalone else []))
    seed_urls = tuple(state.get("seed_urls") or ())
    allowed_domains = tuple(state.get("allowed_domains") or ())
    blocked_domains = tuple(state.get("blocked_domains") or ())
    client_sources = tuple(state.get("client_sources") or ())

    round_hits: tuple[SearchHit, ...] = ()
    search_status: str = "not_applicable"
    provider_failures: list[str] = []
    if mode != "direct_url" and sub_queries:
        category = "scholar" if mode == "scholar" else "web" if mode == "web" else "hybrid"
        queries = [
            SearchQuery(
                query=q,
                category=category,
                max_results=agent_config.max_results_per_provider,
                allowed_domains=allowed_domains,
                blocked_domains=blocked_domains,
            )
            for q in sub_queries
        ]
        search_execution = await search_registry.search_many_detailed(
            queries, timeout_seconds=agent_config.search_timeout_seconds
        )
        round_hits = search_execution.hits
        provider_failures = list(search_execution.failed_providers)
        if round_hits:
            search_status = "results"
        elif provider_failures:
            search_status = "provider_unavailable"
        else:
            search_status = "no_results"

    all_hits = [
        hit
        for hit in deduplicate_hits([*(state.get("raw_hits") or []), *round_hits])
        if is_url_in_scope(
            hit.url, allowed_domains=allowed_domains, blocked_domains=blocked_domains
        )
    ]
    executed_queries = dedupe_str_list(
        [*(state.get("executed_queries") or []), *sub_queries], max_items=12
    )
    active_queries = dedupe_str_list(
        [standalone, *executed_queries] if standalone else [base_query, *executed_queries],
        max_items=13,
    )
    scored = score_search_hits(active_queries or [base_query], all_hits)
    to_fetch_hits = select_urls_for_deep_fetch(
        scored, max_deep_fetch=agent_config.max_deep_fetch_urls, seed_urls=seed_urls
    )
    fetch_requests = build_fetch_requests(
        seed_urls=seed_urls,
        client_sources=client_sources,
        to_fetch_hits=to_fetch_hits,
        allowed_domains=allowed_domains,
        blocked_domains=blocked_domains,
    )
    fetch_results = await fetch_ladder.fetch_many(fetch_requests)
    batch = curate_evidence_batch(
        query=standalone or base_query,
        queries=active_queries,
        hits=all_hits,
        fetch_results=fetch_results,
        seed_urls=seed_urls,
        allowed_domains=allowed_domains,
        top_k=agent_config.top_k_evidence,
        min_score=agent_config.min_relevance_score,
        already_deduplicated=True,
    )
    prior_blocked = list(state.get("blocked_sources") or [])
    seen_blocked = {(item.url, item.reason) for item in prior_blocked}
    merged_blocked = list(prior_blocked)
    for item in batch.blocked_sources:
        if (item.url, item.reason) not in seen_blocked:
            seen_blocked.add((item.url, item.reason))
            merged_blocked.append(item)
    return {
        "raw_hits": all_hits,
        "executed_queries": executed_queries,
        "repacked_evidence": list(batch.repacked),
        "ranked_desc": list(batch.ranked_desc),
        "blocked_sources": merged_blocked,
        "search_status": search_status,
        "search_provider_failures": provider_failures,
    }


__all__ = ["run_retrieve"]
