"""Scholarly `SearchProvider` adapters: OpenAlex, arXiv, and Crossref."""

import asyncio
import logging
from collections.abc import Iterable
from typing import Any
from xml.etree.ElementTree import ParseError

import httpx
from defusedxml import ElementTree as DefusedET
from defusedxml.common import DefusedXmlException

from ai.agents.web_search.capabilities.search.contracts import (
    ProviderCategory,
    SearchHit,
    SearchQuery,
)
from ai.agents.web_search.capabilities.search.http import http_request
from ai.agents.web_search.capabilities.search.scholar_parsers import (
    ATOM_NS,
    ParsedScholarWork,
    extract_crossref_work,
    extract_openalex_work,
    parse_arxiv_entry,
)
from ai.agents.web_search.capabilities.search.scope import url_matches_domain_scope
from ai.shared.citations.snippets import format_citation_snippet

logger = logging.getLogger(__name__)


def _project_scholar_hits(
    works: Iterable[ParsedScholarWork | None],
    *,
    provider: str,
    category: ProviderCategory,
    query: SearchQuery,
    score_with_abstract: float = 0.75,
    score_without_abstract: float = 0.55,
) -> tuple[SearchHit, ...]:
    """Filter parsed scholarly works by domain scope and project them into `SearchHit`s."""
    enforce_scope = bool(query.allowed_domains or query.blocked_domains)
    hits: list[SearchHit] = []
    for work in works:
        if work is None or not work.url:
            continue
        if enforce_scope and not url_matches_domain_scope(
            work.url,
            allowed_domains=query.allowed_domains,
            blocked_domains=query.blocked_domains,
        ):
            continue
        hits.append(
            SearchHit(
                provider=provider,
                category=category,
                title=work.title,
                url=work.url,
                snippet=format_citation_snippet(work.abstract, max_chars=400),
                content=work.abstract,
                doi=work.doi,
                arxiv_id=work.arxiv_id,
                pmid=work.pmid,
                authors=work.authors,
                published_year=work.published_year,
                citation_count=work.citation_count,
                open_access_pdf_url=work.open_access_pdf_url,
                score=score_with_abstract if work.abstract else score_without_abstract,
            )
        )
    return tuple(hits)


class _BaseScholarSearchProvider:
    """Shared HTTP, concurrency semaphore, and timeout plumbing for scholarly providers."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = 10.0,
        user_agent: str = "FluxResearchAI/0.1",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.strip().rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._user_agent = user_agent
        self._http_client = http_client
        self._sem = asyncio.Semaphore(4)

    @property
    def category(self) -> ProviderCategory:
        return "scholar"

    async def _get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        params: dict[str, Any],
    ) -> httpx.Response:
        async with self._sem:
            response = await asyncio.wait_for(
                http_request(
                    method="GET",
                    url=url,
                    http_client=self._http_client,
                    timeout_seconds=self._timeout_seconds,
                    headers=headers,
                    params=params,
                ),
                timeout=self._timeout_seconds,
            )
        response.raise_for_status()
        return response


class OpenAlexSearchProvider(_BaseScholarSearchProvider):
    """OpenAlex scholarly graph search returning structured DOI, authors, abstract & OA PDFs."""

    _SELECT_FIELDS = (
        "id,doi,title,publication_year,authorships,primary_location,open_access,"
        "abstract_inverted_index,ids,cited_by_count"
    )

    def __init__(
        self,
        *,
        base_url: str = "https://api.openalex.org",
        api_key: str = "",
        timeout_seconds: float = 10.0,
        user_agent: str = "FluxResearchAI/0.1",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            user_agent=user_agent,
            http_client=http_client,
        )
        self._api_key = api_key.strip()

    @property
    def name(self) -> str:
        return "openalex"

    async def search(self, query: SearchQuery) -> tuple[SearchHit, ...]:
        params: dict[str, Any] = {
            "search": query.query,
            "per-page": query.max_results,
            "select": self._SELECT_FIELDS,
        }
        if self._api_key:
            params["api_key"] = self._api_key

        response = await self._get(
            f"{self._base_url}/works",
            headers={"User-Agent": self._user_agent, "Accept": "application/json"},
            params=params,
        )
        payload = response.json()
        results = payload.get("results") if isinstance(payload, dict) else []
        if not isinstance(results, list):
            return ()

        return _project_scholar_hits(
            (extract_openalex_work(item) for item in results if isinstance(item, dict)),
            provider=self.name,
            category=self.category,
            query=query,
        )


class ArxivSearchProvider(_BaseScholarSearchProvider):
    """arXiv Atom XML search adapter returning preprints with clean abstracts and PDF URLs."""

    def __init__(
        self,
        *,
        base_url: str = "https://export.arxiv.org/api/query",
        timeout_seconds: float = 10.0,
        user_agent: str = "FluxResearchAI/0.1",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            user_agent=user_agent,
            http_client=http_client,
        )

    @property
    def name(self) -> str:
        return "arxiv"

    async def search(self, query: SearchQuery) -> tuple[SearchHit, ...]:
        response = await self._get(
            self._base_url,
            headers={"User-Agent": self._user_agent},
            params={
                "search_query": f"all:{query.query}",
                "start": 0,
                "max_results": query.max_results,
            },
        )
        try:
            root = DefusedET.fromstring(response.text)
        except (ParseError, DefusedXmlException) as exc:
            # Malformed upstream Atom XML feed; degrade gracefully with empty hits.
            logger.debug("Failed to parse arXiv Atom XML for query %r: %s", query.query, exc)
            return ()

        return _project_scholar_hits(
            (parse_arxiv_entry(entry) for entry in root.findall("atom:entry", ATOM_NS)),
            provider=self.name,
            category=self.category,
            query=query,
        )


class CrossrefSearchProvider(_BaseScholarSearchProvider):
    """Crossref Works REST API adapter for publisher DOI & journal bibliographic records."""

    def __init__(
        self,
        *,
        base_url: str = "https://api.crossref.org",
        timeout_seconds: float = 10.0,
        user_agent: str = "FluxResearchAI/0.1",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            user_agent=user_agent,
            http_client=http_client,
        )

    @property
    def name(self) -> str:
        return "crossref"

    async def search(self, query: SearchQuery) -> tuple[SearchHit, ...]:
        response = await self._get(
            f"{self._base_url}/works",
            headers={"User-Agent": self._user_agent, "Accept": "application/json"},
            params={"query": query.query, "rows": query.max_results},
        )
        payload = response.json()
        message = payload.get("message") if isinstance(payload, dict) else {}
        items = message.get("items") if isinstance(message, dict) else []
        if not isinstance(items, list):
            return ()

        return _project_scholar_hits(
            (extract_crossref_work(item) for item in items if isinstance(item, dict)),
            provider=self.name,
            category=self.category,
            query=query,
            score_with_abstract=0.65,
            score_without_abstract=0.5,
        )
