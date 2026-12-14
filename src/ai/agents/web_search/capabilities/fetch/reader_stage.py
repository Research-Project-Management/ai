"""JS/SPA Reader API fallback stage (Jina Reader / Crawl4AI / Reader proxy) with SSRF guard."""

from __future__ import annotations

import logging

import httpx

from ai.agents.web_search.capabilities.fetch.contracts import FetchRequest, FetchResult
from ai.agents.web_search.capabilities.fetch.security import (
    DnsResolver,
    SsrfBlockedError,
    validate_safe_public_url,
)
from ai.agents.web_search.capabilities.search.http import http_request

logger = logging.getLogger(__name__)


class ReaderApiFetchStage:
    """Fallback `UrlFetchStage` rendering JS-heavy pages into clean Markdown via a Reader API."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        timeout_seconds: float = 15.0,
        max_fetch_bytes: int = 2 * 1024 * 1024,
        user_agent: str = "FluxResearchAI/0.1",
        dns_resolver: DnsResolver | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key.strip()
        self._timeout = timeout_seconds
        self._max_bytes = max(4096, max_fetch_bytes)
        self._user_agent = user_agent
        self._dns_resolver = dns_resolver
        self._client = http_client

    @property
    def name(self) -> str:
        return "reader_api"

    async def try_fetch(self, request: FetchRequest) -> FetchResult | None:
        if not self._base_url:
            return None

        try:
            safe_url = await validate_safe_public_url(
                request.url,
                dns_resolver=self._dns_resolver,
            )
        except SsrfBlockedError:
            # Return structured terminal SSRF block so UrlFetchLadder halts immediately.
            return FetchResult.blocked(request, reason="ssrf_blocked", stage=self.name)

        endpoint = f"{self._base_url}/{safe_url}"
        headers: dict[str, str] = {
            "User-Agent": self._user_agent,
            "Accept": "text/markdown, text/plain;q=0.9",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        try:
            if self._client is not None:
                async with self._client.stream(
                    "GET", endpoint, headers=headers, timeout=self._timeout
                ) as resp:
                    if resp.status_code >= 400:
                        return None
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in resp.aiter_bytes():
                        chunks.append(chunk)
                        total += len(chunk)
                        if total >= self._max_bytes:
                            break
                    raw_bytes = b"".join(chunks)[: self._max_bytes]
            else:
                resp = await http_request(
                    method="GET",
                    url=endpoint,
                    http_client=None,
                    timeout_seconds=self._timeout,
                    headers=headers,
                )
                if resp.status_code >= 400:
                    return None
                raw_bytes = resp.content[: self._max_bytes]
            text = raw_bytes.decode("utf-8", errors="replace").strip()
            if not text:
                return None
            return FetchResult(
                url=request.url,
                final_url=safe_url,
                markdown=text,
                stage_resolved=self.name,
                identifiers=request.identifiers,
            )
        except (httpx.HTTPError, TimeoutError, OSError, ValueError) as exc:
            logger.warning("Reader API fetch failed (%s) for %s", type(exc).__name__, request.url)
            return None
