"""Backend binary file fetcher with SSRF-validated redirects and RFC5987 filename parsing."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable
from urllib.parse import quote, unquote, urljoin, urlparse

import httpx

from ai.shared.contracts.auth import get_delegation_token
from ai.shared.net.ssrf import validate_public_http_url

_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_FILENAME_STAR_RE = re.compile(r"filename\*\s*=\s*(?:UTF-8''|utf-8'')?([^;\s]+)", re.IGNORECASE)
_FILENAME_RE = re.compile(r'filename\s*=\s*"([^"]+)"|filename\s*=\s*([^;\s]+)', re.IGNORECASE)


@runtime_checkable
class FileContentFetcher(Protocol):
    """Port interface for downloading raw attached file bytes by Backend file ID."""

    async def fetch_bytes(self, file_id: str) -> tuple[bytes, str, str]:
        """Return `(raw_bytes, filename, mime_type)` for `file_id`."""
        ...


def _extract_filename(content_disposition: str | None, *, fallback: str) -> str:
    if not content_disposition:
        return fallback
    star_match = _FILENAME_STAR_RE.search(content_disposition)
    if star_match:
        decoded = Path(unquote(star_match.group(1)).strip().strip('"')).name
        if decoded:
            return decoded
    basic_match = _FILENAME_RE.search(content_disposition)
    if basic_match:
        candidate = basic_match.group(1) or basic_match.group(2) or ""
        cleaned = Path(candidate.strip().strip('"')).name
        if cleaned:
            return cleaned
    return fallback


class HttpFileContentFetcher:
    """Downloads file bytes from Backend `/api/v1/files/{id}/content` with safe redirects."""

    def __init__(
        self,
        *,
        backend_url: str,
        timeout_seconds: float = 20.0,
        max_bytes: int = 50 * 1024 * 1024,
        http_client: httpx.AsyncClient | None = None,
        internal_api_key: str = "",
        dns_resolver: Callable[[str], Sequence[str]] | None = None,
    ) -> None:
        self._backend_url = backend_url.strip().rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._max_bytes = max_bytes
        self._http_client = http_client
        self._internal_api_key = internal_api_key.strip()
        self._dns_resolver = dns_resolver

    async def fetch_bytes(self, file_id: str) -> tuple[bytes, str, str]:
        """Download binary bytes using active delegation token; strip auth on cross-origin redirects."""
        clean_id = file_id.strip()
        if not clean_id:
            raise ValueError("file_id must not be empty")
        if not self._backend_url:
            raise RuntimeError("LIBRARY_BACKEND_URL is not configured for file download")

        token = get_delegation_token()
        if not token:
            raise RuntimeError("Missing user delegation token for file download")

        if self._http_client is not None:
            return await self._download(self._http_client, clean_id, token)

        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            return await self._download(client, clean_id, token)

    async def _download(
        self,
        client: httpx.AsyncClient,
        file_id: str,
        token: str,
    ) -> tuple[bytes, str, str]:
        base_parsed = urlparse(self._backend_url)
        url = f"{self._backend_url}/api/v1/files/{quote(file_id, safe='')}/content"
        same_origin_headers: dict[str, str] = {"Authorization": f"Bearer {token}"}
        if self._internal_api_key:
            same_origin_headers["X-Internal-Key"] = self._internal_api_key
        headers: dict[str, str] = dict(same_origin_headers)
        async_resolver = None
        if self._dns_resolver is not None:
            sync_resolver = self._dns_resolver

            async def _resolve_sync(host: str) -> list[str]:
                return list(await asyncio.to_thread(sync_resolver, host))

            async_resolver = _resolve_sync

        for _ in range(5):
            async with client.stream(
                "GET",
                url,
                headers=headers,
                follow_redirects=False,
            ) as resp:
                if resp.status_code in _REDIRECT_STATUSES:
                    location = (resp.headers.get("location") or "").strip()
                    if not location:
                        raise RuntimeError(f"Redirect without Location header for file {file_id}")
                    next_url = urljoin(url, location)
                    next_parsed = urlparse(next_url)
                    same_origin = (next_parsed.scheme, next_parsed.netloc) == (
                        base_parsed.scheme,
                        base_parsed.netloc,
                    )
                    if not same_origin:
                        next_url = await validate_public_http_url(
                            next_url,
                            dns_resolver=async_resolver,
                        )
                    # Never forward Flux Bearer or internal keys to external presigned S3/R2 URLs.
                    headers = dict(same_origin_headers) if same_origin else {}
                    url = next_url
                    continue

                if resp.status_code != 200:
                    raise RuntimeError(f"Failed to download file {file_id}: HTTP {resp.status_code}")

                raw_len = resp.headers.get("content-length")
                if raw_len:
                    try:
                        declared_len = int(raw_len)
                    except ValueError:
                        declared_len = None
                    if declared_len is not None and declared_len > self._max_bytes:
                        raise ValueError(
                            f"File size {raw_len} exceeds max_bytes={self._max_bytes}"
                        )

                chunks: list[bytes] = []
                total_bytes = 0
                async for chunk in resp.aiter_bytes():
                    total_bytes += len(chunk)
                    if total_bytes > self._max_bytes:
                        raise ValueError(
                            f"File size {total_bytes} exceeds max_bytes={self._max_bytes}"
                        )
                    chunks.append(chunk)

                raw_bytes = b"".join(chunks)
                if not raw_bytes:
                    raise ValueError(f"Downloaded file {file_id} is empty")

                filename = _extract_filename(
                    resp.headers.get("content-disposition"),
                    fallback=f"{file_id}.pdf",
                )
                mime_raw = resp.headers.get("content-type") or "application/pdf"
                mime_type = mime_raw.split(";", 1)[0].strip().lower() or "application/pdf"
                return raw_bytes, filename, mime_type

        raise RuntimeError(f"Too many redirects downloading file {file_id}")


__all__ = ["FileContentFetcher", "HttpFileContentFetcher"]
