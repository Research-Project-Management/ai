"""On-demand Cache-Aside PDF fetcher and indexer for attached Library papers."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import quote, unquote, urljoin, urlparse

import httpx
from redis.exceptions import RedisError

from ai.agents.rag.ingestion.contracts import IngestDocumentRequest
from ai.agents.rag.ingestion.pipeline import IngestionPipeline
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.contracts.knowledge import KnowledgeStore
from ai.shared.contracts.sources import AttachedSource
from ai.shared.net.ssrf import validate_public_http_url
from ai.shared.persistence.redis import await_redis

logger = logging.getLogger(__name__)

_UNLOCK_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""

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


@dataclass(frozen=True)
class LazyIndexReport:
    """Outcome summary of Cache-Aside vector availability checks for attached sources."""

    ready_source_ids: tuple[str, ...] = ()
    newly_indexed: tuple[str, ...] = ()
    skipped_metadata_only: tuple[str, ...] = ()
    failed: tuple[dict[str, str], ...] = ()

    def resolve_source_ids(
        self,
        attached: Sequence[AttachedSource],
        raw_doc_ids: Sequence[str],
    ) -> tuple[str, ...]:
        """Combine ready source IDs with non-failed, non-metadata-only fallback IDs."""
        metadata_only_items = {
            s.item_id for s in attached if s.item_id and not s.effective_source_id
        }
        failed_ids = {f["source_id"] for f in self.failed if f.get("source_id")}
        ready_set = set(self.ready_source_ids)
        extra_fallbacks = tuple(
            doc_id
            for doc_id in raw_doc_ids
            if doc_id not in metadata_only_items
            and doc_id not in failed_ids
            and doc_id not in ready_set
        )
        return (*self.ready_source_ids, *extra_fallbacks)

    def to_artifacts(self) -> dict[str, Any]:
        """Build artifact telemetry when lazy indexing took action or had skips/failures."""
        if not (self.skipped_metadata_only or self.failed or self.newly_indexed):
            return {}
        return {
            "lazy_indexed_count": len(self.newly_indexed),
            "skipped_metadata_only": list(self.skipped_metadata_only),
            "lazy_index_failed": list(self.failed),
        }


@dataclass(frozen=True)
class _FileIndexOutcome:
    """Typed per-source outcome produced during lazy PDF indexing."""

    status: Literal["ready", "indexed", "failed"]
    source_id: str
    title: str = ""
    error: str | None = None

    def to_failure_dict(self) -> dict[str, str]:
        return {
            "source_id": self.source_id,
            "title": self.title,
            "error": self.error or "",
        }


class LazyPdfIndexer:
    """Ensures attached Library PDFs are indexed into Qdrant before RAG retrieval."""

    def __init__(
        self,
        *,
        ingestion_pipeline: IngestionPipeline,
        knowledge_store: KnowledgeStore,
        file_fetcher: FileContentFetcher,
        max_per_turn: int = 8,
        per_file_timeout_seconds: float = 45.0,
        max_concurrency: int = 3,
        redis_client: Any | None = None,
    ) -> None:
        self._ingestion_pipeline = ingestion_pipeline
        self._knowledge_store = knowledge_store
        self._file_fetcher = file_fetcher
        self._max_per_turn = max(1, max_per_turn)
        self._per_file_timeout_seconds = per_file_timeout_seconds
        self._max_concurrency = max(1, max_concurrency)
        self._redis = redis_client
        self._locks: OrderedDict[tuple[str, str], asyncio.Lock] = OrderedDict()

    @asynccontextmanager
    async def _distributed_lock(self, space_id: str, source_id: str) -> AsyncIterator[None]:
        if self._redis is None:
            yield
            return
        key = f"ai:lock:lazy_index:{space_id}:{source_id}"
        token = uuid.uuid4().hex
        ttl = int(max(60.0, self._per_file_timeout_seconds * 2.0))
        deadline = time.monotonic() + self._per_file_timeout_seconds
        acquired = False
        already_indexed = False
        try:
            while time.monotonic() < deadline:
                ok = await await_redis(self._redis.set(key, token, nx=True, ex=ttl))
                if ok:
                    acquired = True
                    break
                if await self._knowledge_store.has_source(space_id=space_id, source_id=source_id):
                    already_indexed = True
                    break
                await asyncio.sleep(0.25)
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Distributed lazy-index lock failed (%s); proceeding locally", exc)
            acquired = False
            already_indexed = True
        if not acquired and not already_indexed:
            raise TimeoutError(
                f"Timed out waiting for distributed lazy-index lock for source '{source_id}'"
            )
        try:
            yield
        finally:
            if acquired:
                try:
                    await await_redis(self._redis.eval(_UNLOCK_LUA, 1, key, token))
                except (RedisError, OSError, TimeoutError) as exc:
                    logger.warning("Distributed lazy-index unlock failed (%s)", exc)

    def _lock_for(self, space_id: str, source_id: str) -> asyncio.Lock:
        key = (space_id, source_id)
        lock = self._locks.get(key)
        if lock is not None:
            self._locks.move_to_end(key)
            return lock
        lock = asyncio.Lock()
        self._locks[key] = lock
        if len(self._locks) > 512:
            for candidate_key, candidate_lock in list(self._locks.items()):
                if len(self._locks) <= 512:
                    break
                if candidate_key != key and not candidate_lock.locked():
                    del self._locks[candidate_key]
        return lock

    async def _index_one(
        self,
        *,
        space_id: str,
        order_idx: int,
        source_id: str,
        file_id: str,
        source: AttachedSource,
        semaphore: asyncio.Semaphore,
    ) -> tuple[int, _FileIndexOutcome]:
        lock = self._lock_for(space_id, source_id)
        try:
            async with lock, self._distributed_lock(space_id, source_id):
                if await self._knowledge_store.has_source(space_id=space_id, source_id=source_id):
                    return order_idx, _FileIndexOutcome(status="ready", source_id=source_id)

                async with semaphore:
                    raw_bytes, filename, mime_type = await asyncio.wait_for(
                        self._file_fetcher.fetch_bytes(file_id),
                        timeout=self._per_file_timeout_seconds,
                    )
                    meta: dict[str, str] = {"file_id": file_id}
                    if source.item_id:
                        meta["item_id"] = source.item_id

                    await asyncio.wait_for(
                        self._ingestion_pipeline.ingest(
                            IngestDocumentRequest(
                                space_id=space_id,
                                source_type="file",
                                source_id=source_id,
                                title=source.title or filename,
                                filename=filename,
                                mime_type=mime_type,
                                raw_bytes=raw_bytes,
                                metadata=meta,
                            )
                        ),
                        timeout=self._per_file_timeout_seconds,
                    )
                    return order_idx, _FileIndexOutcome(status="indexed", source_id=source_id)
        except Exception as exc:  # noqa: BLE001 - keep turn alive on individual file errors
            logger.warning("Lazy PDF index failed for source_id=%s: %s", source_id, exc)
            return (
                order_idx,
                _FileIndexOutcome(
                    status="failed",
                    source_id=source_id,
                    title=source.title,
                    error=str(exc)[:200],
                ),
            )

    async def ensure_indexed(
        self,
        *,
        space_id: str,
        sources: Sequence[AttachedSource],
    ) -> LazyIndexReport:
        """Index missing PDF-backed sources lazily with bounded concurrency."""
        skipped_metadata: list[str] = []
        outcomes: dict[int, _FileIndexOutcome] = {}
        pending: list[tuple[int, str, str, AttachedSource]] = []
        pending_sids: set[str] = set()

        candidates: list[tuple[int, str, AttachedSource]] = []
        for idx, src in enumerate(sources):
            sid = src.effective_source_id
            if not sid:
                label = src.item_id or src.title or "unknown"
                skipped_metadata.append(label)
                continue
            candidates.append((idx, sid, src))

        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def _check_has_source(sid: str) -> bool | None:
            async with semaphore:
                try:
                    return await self._knowledge_store.has_source(
                        space_id=space_id, source_id=sid
                    )
                except (RuntimeError, OSError, TimeoutError, ValueError, TypeError) as exc:
                    logger.warning("has_source check failed for %s: %s", sid, exc)
                    return None

        unique_sids = list(dict.fromkeys(sid for _, sid, _ in candidates))
        exists_flags = await asyncio.gather(*(_check_has_source(sid) for sid in unique_sids))
        exists_by_sid = dict(zip(unique_sids, exists_flags, strict=True))

        for idx, sid, src in candidates:
            exists = exists_by_sid.get(sid)
            if exists is True:
                outcomes[idx] = _FileIndexOutcome(status="ready", source_id=sid)
                continue
            if exists is None:
                outcomes[idx] = _FileIndexOutcome(
                    status="failed",
                    source_id=sid,
                    title=src.title,
                    error="Knowledge store unavailable during source check",
                )
                continue

            file_id = src.file_id
            if not file_id:
                outcomes[idx] = _FileIndexOutcome(
                    status="failed",
                    source_id=sid,
                    title=src.title,
                    error="not indexed and no file_id",
                )
                continue

            if sid not in pending_sids:
                pending_sids.add(sid)
                pending.append((idx, sid, file_id, src))

        indexed_count = 0
        pos = 0
        while pos < len(pending) and indexed_count < self._max_per_turn:
            budget = self._max_per_turn - indexed_count
            wave = pending[pos : pos + budget]
            pos += len(wave)
            wave_results = await asyncio.gather(
                *(
                    self._index_one(
                        space_id=space_id,
                        order_idx=order_idx,
                        source_id=sid,
                        file_id=file_id,
                        source=src,
                        semaphore=semaphore,
                    )
                    for order_idx, sid, file_id, src in wave
                )
            )
            for order_idx, outcome in wave_results:
                outcomes[order_idx] = outcome
                if outcome.status == "indexed":
                    indexed_count += 1

        for order_idx, sid, _file_id, src in pending[pos:]:
            outcomes[order_idx] = _FileIndexOutcome(
                status="failed",
                source_id=sid,
                title=src.title,
                error="lazy_index_turn_limit_reached",
            )

        ready: list[str] = []
        ready_seen: set[str] = set()
        newly_indexed: list[str] = []
        newly_indexed_seen: set[str] = set()
        failed: list[dict[str, str]] = []

        for idx in sorted(outcomes):
            outcome = outcomes[idx]
            if outcome.status in {"ready", "indexed"}:
                if outcome.source_id not in ready_seen:
                    ready_seen.add(outcome.source_id)
                    ready.append(outcome.source_id)
                if outcome.status == "indexed" and outcome.source_id not in newly_indexed_seen:
                    newly_indexed_seen.add(outcome.source_id)
                    newly_indexed.append(outcome.source_id)
            else:
                failed.append(outcome.to_failure_dict())

        return LazyIndexReport(
            ready_source_ids=tuple(ready),
            newly_indexed=tuple(newly_indexed),
            skipped_metadata_only=tuple(skipped_metadata),
            failed=tuple(failed),
        )
