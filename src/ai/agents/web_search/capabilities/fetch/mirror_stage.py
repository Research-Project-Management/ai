"""Fetch stage resolving open-access copies from arXiv, Europe PMC, OpenAlex, and Crossref."""

import logging
from collections.abc import Awaitable, Callable
from typing import Any
from xml.etree.ElementTree import ParseError

import httpx
from defusedxml import ElementTree as DefusedET
from defusedxml.common import DefusedXmlException

from ai.agents.web_search.capabilities.fetch.contracts import (
    AcademicIdentifiers,
    FetchRequest,
    FetchResult,
)
from ai.agents.web_search.capabilities.search.http import http_request
from ai.agents.web_search.capabilities.search.scholar_parsers import (
    ATOM_NS,
    extract_crossref_work,
    extract_openalex_work,
    parse_arxiv_entry,
    strip_html_tags,
)
from ai.agents.web_search.capabilities.search.scope import is_url_in_scope

logger = logging.getLogger(__name__)


class OpenAcademicMirrorStage:
    """Stage 2: Resolve DOI / arXiv / PMID via public scholarly APIs, bypassing publisher WAFs."""

    def __init__(
        self,
        *,
        openalex_base_url: str = "https://api.openalex.org",
        openalex_api_key: str = "",
        arxiv_base_url: str = "https://export.arxiv.org/api/query",
        europepmc_base_url: str = "https://www.ebi.ac.uk/europepmc/webservices/rest",
        crossref_base_url: str = "https://api.crossref.org",
        timeout_seconds: float = 8.0,
        user_agent: str = "FluxResearchAI/0.1",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._openalex_base_url = openalex_base_url.strip().rstrip("/")
        self._openalex_api_key = openalex_api_key.strip()
        self._arxiv_base_url = arxiv_base_url.strip().rstrip("/")
        self._europepmc_base_url = europepmc_base_url.strip().rstrip("/")
        self._crossref_base_url = crossref_base_url.strip().rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._user_agent = user_agent
        self._http_client = http_client

    @property
    def name(self) -> str:
        return "open_mirror"

    async def _get(self, url: str, *, params: dict[str, Any] | None = None) -> httpx.Response:
        return await http_request(
            method="GET",
            url=url,
            http_client=self._http_client,
            timeout_seconds=self._timeout_seconds,
            headers={"User-Agent": self._user_agent, "Accept": "application/json,application/xml"},
            params=params,
        )

    def _finalize_scoped_result(
        self,
        request: FetchRequest,
        result: FetchResult | None,
    ) -> FetchResult | None:
        if result is None:
            return None
        if not is_url_in_scope(
            result.final_url,
            allowed_domains=(),
            blocked_domains=request.blocked_domains,
        ):
            return FetchResult.blocked(
                request,
                reason="domain_blocked",
                stage=self.name,
                final_url=result.final_url,
                identifiers=result.identifiers,
            )
        if request.allowed_domains and not is_url_in_scope(
            result.final_url,
            allowed_domains=request.allowed_domains,
            blocked_domains=request.blocked_domains,
        ):
            return result.model_copy(update={"final_url": request.url})
        return result

    async def try_fetch(self, request: FetchRequest) -> FetchResult | None:
        if not is_url_in_scope(
            request.url,
            allowed_domains=request.allowed_domains,
            blocked_domains=request.blocked_domains,
        ):
            return FetchResult.blocked(request, reason="domain_blocked", stage=self.name)

        ids = request.identifiers
        if not ids.has_any:
            return None

        has_biomedical_id = bool(ids.pmid or ids.pmcid)
        resolvers: tuple[
            tuple[bool, Callable[[str, AcademicIdentifiers], Awaitable[FetchResult | None]]],
            ...,
        ] = (
            (bool(ids.arxiv_id), self._resolve_arxiv),
            (has_biomedical_id, self._resolve_europepmc),
            (bool(ids.doi), self._resolve_openalex_doi),
            (bool(ids.doi), self._resolve_crossref_doi),
            (bool(ids.doi) and not has_biomedical_id, self._resolve_europepmc),
        )
        for enabled, resolver in resolvers:
            if not enabled:
                continue
            result = self._finalize_scoped_result(request, await resolver(request.url, ids))
            if result is not None:
                return result

        return None

    async def _resolve_arxiv(
        self, original_url: str, ids: AcademicIdentifiers
    ) -> FetchResult | None:
        if not ids.arxiv_id:
            return None
        try:
            resp = await self._get(self._arxiv_base_url, params={"id_list": ids.arxiv_id})
            if resp.status_code != 200:
                return None
            root = DefusedET.fromstring(resp.text)
        except (httpx.HTTPError, ParseError, DefusedXmlException, ValueError) as exc:
            # Best-effort mirror probe; fall through to remaining resolvers or HTTP fetch.
            logger.debug("arXiv mirror lookup failed for %s: %s", ids.arxiv_id, exc)
            return None

        entry = root.find("atom:entry", ATOM_NS)
        if entry is None:
            return None
        work = parse_arxiv_entry(entry, fallback_arxiv_id=ids.arxiv_id)
        if work is None or not work.abstract:
            return None

        arxiv_url = f"https://arxiv.org/abs/{ids.arxiv_id}"
        pdf_url = work.open_access_pdf_url or f"https://arxiv.org/pdf/{ids.arxiv_id}"
        markdown = (
            f"# {work.title}\n\nAuthors: {', '.join(work.authors)}\n\n## Abstract\n{work.abstract}"
        )
        return FetchResult(
            url=original_url,
            final_url=arxiv_url,
            title=work.title,
            markdown=markdown,
            stage_resolved=self.name,
            identifiers=ids,
            authors=work.authors,
            published_year=work.published_year,
            open_access_pdf_url=pdf_url,
        )

    async def _resolve_europepmc(
        self, original_url: str, ids: AcademicIdentifiers
    ) -> FetchResult | None:
        raw_query = (
            f'DOI:"{ids.doi}"'
            if ids.doi
            else f"EXT_ID:{ids.pmid}"
            if ids.pmid
            else f"PMC:{ids.pmcid}"
        )
        try:
            resp = await self._get(
                f"{self._europepmc_base_url}/search",
                params={"query": raw_query, "format": "json", "resultType": "core"},
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            # Best-effort mirror probe; fall through to next resolver stage.
            logger.debug("Europe PMC mirror lookup failed for %s: %s", original_url, exc)
            return None

        records = (data.get("resultList") or {}).get("result") if isinstance(data, dict) else None
        if not isinstance(records, list) or not records or not isinstance(records[0], dict):
            return None
        rec = records[0]
        title = str(rec.get("title") or "").strip()
        abstract = strip_html_tags(str(rec.get("abstractText") or ""))
        if not title or not abstract:
            return None

        author_str = str(rec.get("authorString") or "").strip()
        authors = tuple(a.strip() for a in author_str.split(",")[:10] if a.strip())
        pub_year_str = str(rec.get("pubYear") or "").strip()
        year = int(pub_year_str) if pub_year_str.isdigit() else None
        doi_val = str(rec.get("doi") or ids.doi or "").strip().lower() or None
        markdown = f"# {title}\n\n## Abstract\n{abstract}"
        return FetchResult(
            url=original_url,
            final_url=f"https://doi.org/{doi_val}" if doi_val else original_url,
            title=title,
            markdown=markdown,
            stage_resolved=self.name,
            identifiers=ids.merge(AcademicIdentifiers(doi=doi_val)),
            authors=authors,
            published_year=year,
        )

    async def _resolve_openalex_doi(
        self, original_url: str, ids: AcademicIdentifiers
    ) -> FetchResult | None:
        if not ids.doi:
            return None
        params: dict[str, Any] = {}
        if self._openalex_api_key:
            params["api_key"] = self._openalex_api_key
        try:
            resp = await self._get(
                f"{self._openalex_base_url}/works/https://doi.org/{ids.doi}",
                params=params or None,
            )
            if resp.status_code != 200:
                return None
            rec = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            # Best-effort mirror probe; fall through to Crossref or direct HTTP fetch.
            logger.debug("OpenAlex DOI mirror lookup failed for %s: %s", ids.doi, exc)
            return None

        if not isinstance(rec, dict):
            return None
        work = extract_openalex_work(rec)
        if work is None or not work.abstract:
            return None

        markdown = f"# {work.title}\n\n## Abstract\n{work.abstract}"
        return FetchResult(
            url=original_url,
            final_url=f"https://doi.org/{ids.doi}",
            title=work.title,
            markdown=markdown,
            stage_resolved=self.name,
            identifiers=ids,
            authors=work.authors,
            published_year=work.published_year,
            open_access_pdf_url=work.open_access_pdf_url,
        )

    async def _resolve_crossref_doi(
        self, original_url: str, ids: AcademicIdentifiers
    ) -> FetchResult | None:
        if not ids.doi:
            return None
        try:
            resp = await self._get(f"{self._crossref_base_url}/works/{ids.doi}")
            if resp.status_code != 200:
                return None
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            # Best-effort mirror probe; fall through to next resolver stage.
            logger.debug("Crossref DOI mirror lookup failed for %s: %s", ids.doi, exc)
            return None

        msg = payload.get("message") if isinstance(payload, dict) else None
        if not isinstance(msg, dict):
            return None
        work = extract_crossref_work(msg)
        if work is None or not work.abstract:
            return None

        markdown = f"# {work.title}\n\n## Abstract\n{work.abstract}"
        return FetchResult(
            url=original_url,
            final_url=work.url or f"https://doi.org/{ids.doi}",
            title=work.title,
            markdown=markdown,
            stage_resolved=self.name,
            identifiers=ids,
            authors=work.authors,
            published_year=work.published_year,
        )
