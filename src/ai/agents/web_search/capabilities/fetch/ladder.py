"""Ordered URL fetch escalation ladder (Client IP -> Open Mirror -> Safe HTTP)."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Sequence

import httpx

from ai.agents.web_search.capabilities.fetch.client_stage import (
    ClientSuppliedFetchStage,
)
from ai.agents.web_search.capabilities.fetch.contracts import (
    TERMINAL_SECURITY_BLOCKS,
    AcademicIdentifiers,
    ClientSourcePayload,
    FetchRequest,
    FetchResult,
    UrlFetchStage,
)
from ai.agents.web_search.capabilities.fetch.extractor import (
    extract_academic_identifiers,
)
from ai.agents.web_search.capabilities.fetch.http_stage import SafeHttpFetchStage
from ai.agents.web_search.capabilities.fetch.mirror_stage import OpenAcademicMirrorStage
from ai.agents.web_search.capabilities.fetch.reader_stage import ReaderApiFetchStage
from ai.agents.web_search.capabilities.fetch.security import (
    DnsResolver,
)
from ai.agents.web_search.capabilities.search.contracts import SearchCache
from ai.agents.web_search.capabilities.search.scope import (
    canonicalize_url,
    is_url_in_scope,
)
from ai.shared.config.web_search import WebSearchConfig
from ai.shared.resilience.complexity import WEB_SEARCH_CONTRACT
from ai.shared.resilience.concurrency import bounded_gather

logger = logging.getLogger(__name__)


def _fetch_cache_key(request: FetchRequest) -> str:
    payload = {
        "url": canonicalize_url(request.url),
        "identifiers": {
            "doi": request.identifiers.doi,
            "arxiv_id": request.identifiers.arxiv_id,
            "pmid": request.identifiers.pmid,
            "pmcid": request.identifiers.pmcid,
        },
        "allowed": list(request.allowed_domains),
        "blocked": list(request.blocked_domains),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return f"ai:ws:fetch:{digest}"


class UrlFetchLadder:
    """Orchestrates pluggable `UrlFetchStage` adapters in escalating order."""

    def __init__(
        self,
        stages: Sequence[UrlFetchStage] = (),
        *,
        cache: SearchCache | None = None,
        cache_ttl_seconds: int = 1800,
        per_url_timeout_seconds: float = 20.0,
    ) -> None:
        self._stages: list[UrlFetchStage] = list(stages)
        self._cache = cache
        self._cache_ttl_seconds = cache_ttl_seconds
        self._per_url_timeout_seconds = per_url_timeout_seconds

    async def _fetch_with_timeout(self, request: FetchRequest) -> FetchResult:
        try:
            return await asyncio.wait_for(
                self._fetch_request(request),
                timeout=self._per_url_timeout_seconds,
            )
        except TimeoutError:
            logger.warning(
                "URL fetch timed out after %.2fs for %s",
                self._per_url_timeout_seconds,
                request.url,
            )
            return FetchResult.blocked(
                request,
                reason="network_error",
                stage="timeout",
            )

    async def fetch_one(
        self,
        url: str,
        *,
        identifiers: AcademicIdentifiers | None = None,
        client_sources: Sequence[ClientSourcePayload] = (),
        allowed_domains: tuple[str, ...] = (),
        blocked_domains: tuple[str, ...] = (),
    ) -> FetchResult:
        derived = extract_academic_identifiers(url)
        merged_ids = derived.merge(identifiers) if identifiers is not None else derived
        request = FetchRequest(
            url=url,
            identifiers=merged_ids,
            client_sources=tuple(client_sources),
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
        return await self._fetch_with_timeout(request)

    async def _fetch_request(self, request: FetchRequest) -> FetchResult:
        if not is_url_in_scope(
            request.url,
            allowed_domains=request.allowed_domains,
            blocked_domains=request.blocked_domains,
        ):
            return FetchResult.blocked(
                request,
                reason="domain_blocked",
                stage="scope_guard",
            )

        # Client-supplied payloads bypass shared L2 cache because they reflect caller-scoped state.
        use_cache = (
            self._cache is not None and self._cache_ttl_seconds > 0 and not request.client_sources
        )
        cache_key = _fetch_cache_key(request)
        if use_cache and self._cache is not None:
            cached = await self._cache.get_json(cache_key)
            if cached is not None:
                try:
                    return FetchResult.model_validate(cached)
                except ValueError:
                    # Treat corrupt or stale-schema cached entries as a cache miss.
                    pass

        last_blocked: FetchResult | None = None
        for stage in self._stages:
            result = await stage.try_fetch(request)
            if result is None:
                continue
            if result.is_blocked:
                if result.blocked_reason in TERMINAL_SECURITY_BLOCKS:
                    return result
                last_blocked = result
                continue
            if result.markdown.strip():
                if use_cache and self._cache is not None:
                    await self._cache.set_json(
                        cache_key,
                        result.model_dump(),
                        ttl_seconds=self._cache_ttl_seconds,
                    )
                return result

        if last_blocked is not None:
            return last_blocked
        return FetchResult.blocked(request, reason="network_error", stage="")

    async def fetch_many(
        self,
        requests: Sequence[FetchRequest],
        *,
        concurrency: int = 3,
    ) -> tuple[FetchResult, ...]:
        if not requests:
            return ()
        async def _guarded(req: FetchRequest) -> FetchResult:
            merged_ids = (
                req.identifiers if req.identifiers.has_any else extract_academic_identifiers(req.url)
            )
            normalized = (
                req if merged_ids == req.identifiers else req.model_copy(update={"identifiers": merged_ids})
            )
            return await self._fetch_with_timeout(normalized)

        bounded = min(max(1, concurrency), WEB_SEARCH_CONTRACT.max_concurrency)
        return tuple(await bounded_gather(requests, _guarded, limit=bounded))


def build_default_fetch_ladder(
    config: WebSearchConfig,
    *,
    cache: SearchCache | None = None,
    allow_remote: bool = True,
    dns_resolver: DnsResolver | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> UrlFetchLadder:
    """Assemble default Escalation Ladder (Client IP -> Open Mirror -> Safe HTTP)."""
    stages: list[UrlFetchStage] = [ClientSuppliedFetchStage()]
    if allow_remote:
        stages.extend(
            (
                OpenAcademicMirrorStage(
                    openalex_base_url=config.openalex_base_url,
                    openalex_api_key=config.openalex_api_key.get_secret_value(),
                    arxiv_base_url=config.arxiv_base_url,
                    europepmc_base_url=config.europepmc_base_url,
                    crossref_base_url=config.crossref_base_url,
                    timeout_seconds=config.search_timeout_seconds,
                    user_agent=config.user_agent,
                    http_client=http_client,
                ),
                SafeHttpFetchStage(
                    timeout_seconds=config.fetch_timeout_seconds,
                    max_fetch_bytes=config.max_fetch_bytes,
                    user_agent=config.user_agent,
                    dns_resolver=dns_resolver,
                    http_client=http_client,
                ),
            )
        )
        if config.has_reader:
            stages.append(
                ReaderApiFetchStage(
                    base_url=config.reader_base_url,
                    api_key=config.reader_api_key.get_secret_value(),
                    timeout_seconds=config.reader_timeout_seconds,
                    max_fetch_bytes=config.max_fetch_bytes,
                    user_agent=config.user_agent,
                    dns_resolver=dns_resolver,
                    http_client=http_client,
                )
            )
    return UrlFetchLadder(
        stages,
        cache=cache,
        cache_ttl_seconds=config.cache_ttl_seconds,
        per_url_timeout_seconds=config.fetch_timeout_seconds,
    )
