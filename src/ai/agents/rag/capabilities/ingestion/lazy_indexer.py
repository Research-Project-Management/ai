"""On-demand Cache-Aside PDF indexer with Redis lock coordination for attached Library papers."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal, cast

import httpx
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from redis.exceptions import RedisError

from ai.agents.rag.capabilities.ingestion.file_fetcher import FileContentFetcher
from ai.agents.rag.capabilities.ingestion.pipeline import IngestionPipeline
from ai.agents.rag.capabilities.retrieval.hot_cache import SourceChunkCache
from ai.shared.contracts.knowledge import KnowledgeDocumentInput, KnowledgeStore
from ai.shared.contracts.knowledge_ports import IngestDocumentRequest
from ai.shared.contracts.sources import AttachedSource
from ai.shared.resilience.contracts import await_redis
from ai.shared.resilience.resource_profile import resolve_adaptive_resource_profile
from ai.shared.resilience.task_tracker import BackgroundTaskTracker

logger = logging.getLogger(__name__)

_UNLOCK_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""


@dataclass(frozen=True)
class LazyIndexReport:
    """Outcome summary of Cache-Aside vector availability checks for attached sources."""

    ready_source_ids: tuple[str, ...] = ()
    newly_indexed: tuple[str, ...] = ()
    skipped_metadata_only: tuple[str, ...] = ()
    failed: tuple[dict[str, str], ...] = ()

    def resolve_source_ids(
        self, attached: Sequence[AttachedSource], raw_doc_ids: Sequence[str]
    ) -> tuple[str, ...]:
        """Combine ready source IDs with non-failed, non-metadata-only fallback IDs."""
        metadata_only = {s.item_id for s in attached if s.item_id and not s.effective_source_id}
        excluded = metadata_only | {f["source_id"] for f in self.failed if f.get("source_id")}
        excluded |= set(self.ready_source_ids)
        extra = tuple(doc_id for doc_id in raw_doc_ids if doc_id not in excluded)
        return (*self.ready_source_ids, *extra)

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
        return {"source_id": self.source_id, "title": self.title, "error": self.error or ""}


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
        source_chunk_cache: SourceChunkCache | None = None,
        write_behind: bool = False,
        write_behind_concurrency: int | None = None,
        task_tracker: BackgroundTaskTracker | None = None,
    ) -> None:
        self._ingestion_pipeline = ingestion_pipeline
        self._knowledge_store = knowledge_store
        self._file_fetcher = file_fetcher
        self._max_per_turn = max(1, max_per_turn)
        self._per_file_timeout_seconds = per_file_timeout_seconds
        self._max_concurrency = max(1, max_concurrency)
        self._redis = redis_client
        self._locks: OrderedDict[tuple[str, str], asyncio.Lock] = OrderedDict()
        self._source_chunk_cache = source_chunk_cache
        self._write_behind = bool(write_behind and source_chunk_cache is not None)
        wb_conc = (
            write_behind_concurrency
            if write_behind_concurrency is not None
            else resolve_adaptive_resource_profile().write_behind_concurrency
        )
        self._write_behind_sem = asyncio.Semaphore(max(1, wb_conc))
        self._task_tracker = task_tracker
        self._write_behind_tasks: set[asyncio.Task[None]] = set()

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
                if await await_redis(self._redis.set(key, token, nx=True, ex=ttl)):
                    acquired = True
                    break
                if await self._knowledge_store.has_source(space_id=space_id, source_id=source_id):
                    already_indexed = True
                    break
                await asyncio.sleep(0.25)
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Distributed lazy-index lock failed (%s); proceeding locally", exc)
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
        if (lock := self._locks.get(key)) is not None:
            self._locks.move_to_end(key)
            return lock
        lock = asyncio.Lock()
        self._locks[key] = lock
        if len(self._locks) > 512:
            for cand_key, cand_lock in list(self._locks.items()):
                if len(self._locks) <= 512:
                    break
                if cand_key != key and not cand_lock.locked():
                    del self._locks[cand_key]
        return lock

    async def _has_hot_or_stored_source(self, *, space_id: str, source_id: str) -> bool:
        if self._source_chunk_cache is not None and await self._source_chunk_cache.has_hot_source(
            space_id=space_id, source_id=source_id
        ):
            return True
        return await self._knowledge_store.has_source(space_id=space_id, source_id=source_id)

    async def _has_indexed_snapshot(self, *, space_id: str, source: AttachedSource) -> bool:
        source_id = source.effective_source_id
        if not source_id:
            return False
        checker = getattr(self._knowledge_store, "has_source_snapshot", None)
        if callable(checker) and (source.source_revision or source.content_hash):
            snapshot_checker = cast(Callable[..., Awaitable[bool]], checker)
            return bool(
                await snapshot_checker(
                    space_id=space_id,
                    source_id=source_id,
                    source_revision=source.source_revision,
                    content_hash=source.content_hash,
                )
            )
        return await self._has_hot_or_stored_source(space_id=space_id, source_id=source_id)

    def _schedule_write_behind(self, doc: KnowledgeDocumentInput) -> None:
        async def _persist() -> None:
            async with self._write_behind_sem:
                try:
                    await self._ingestion_pipeline.persist_prepared(doc)
                except (
                    RuntimeError,
                    OSError,
                    TimeoutError,
                    ValueError,
                    TypeError,
                    httpx.HTTPError,
                    RedisError,
                    ResponseHandlingException,
                    UnexpectedResponse,
                ) as exc:
                    # Background vector sync failure must not crash request path or leak task errors.
                    logger.warning(
                        "Background Qdrant write-behind failed for source_id=%s (%s)",
                        doc.source_id,
                        type(exc).__name__,
                    )

        task = asyncio.create_task(_persist())
        self._write_behind_tasks.add(task)
        task.add_done_callback(self._write_behind_tasks.discard)
        if self._task_tracker is not None:
            self._task_tracker.track(task)

    async def drain_write_behind(self, *, timeout_seconds: float = 5.0) -> None:
        """Await pending background Qdrant persistence tasks up to `timeout_seconds`."""
        if not self._write_behind_tasks:
            return
        pending = list(self._write_behind_tasks)
        await asyncio.wait(pending, timeout=max(0.1, timeout_seconds))

    async def _run_index_step(
        self,
        *,
        space_id: str,
        source_id: str,
        file_id: str,
        source: AttachedSource,
        semaphore: asyncio.Semaphore,
    ) -> _FileIndexOutcome:
        async with self._lock_for(space_id, source_id), self._distributed_lock(space_id, source_id):
            if await self._has_indexed_snapshot(space_id=space_id, source=source):
                return _FileIndexOutcome(status="ready", source_id=source_id)
            async with semaphore:
                raw_bytes, filename, mime_type = await asyncio.wait_for(
                    self._file_fetcher.fetch_bytes(file_id), timeout=self._per_file_timeout_seconds
                )
                meta: dict[str, Any] = {
                    "file_id": file_id,
                    **({"item_id": source.item_id} if source.item_id else {}),
                    **(
                        {"source_revision": source.source_revision}
                        if source.source_revision
                        else {}
                    ),
                    **({"content_hash": source.content_hash} if source.content_hash else {}),
                    **({"ephemeral": True} if source.ephemeral else {}),
                }
                req = IngestDocumentRequest(
                    space_id=space_id,
                    source_type="file",
                    source_id=source_id,
                    title=source.title or filename,
                    filename=filename,
                    mime_type=mime_type,
                    raw_bytes=raw_bytes,
                    metadata=meta,
                )
                if source.ephemeral and self._source_chunk_cache is not None:
                    await asyncio.wait_for(
                        self._ingestion_pipeline.parse_to_hot_cache(
                            req, persist_to_vector_store=False
                        ),
                        timeout=self._per_file_timeout_seconds,
                    )
                    return _FileIndexOutcome(status="indexed", source_id=source_id)
                if self._write_behind:
                    _res, prepared_doc = await asyncio.wait_for(
                        self._ingestion_pipeline.parse_to_hot_cache(
                            req, persist_to_vector_store=True
                        ),
                        timeout=self._per_file_timeout_seconds,
                    )
                    if prepared_doc is not None:
                        self._schedule_write_behind(prepared_doc)
                    return _FileIndexOutcome(status="indexed", source_id=source_id)
                await asyncio.wait_for(
                    self._ingestion_pipeline.ingest(req), timeout=self._per_file_timeout_seconds
                )
                return _FileIndexOutcome(status="indexed", source_id=source_id)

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
        (res,) = await asyncio.gather(
            self._run_index_step(
                space_id=space_id,
                source_id=source_id,
                file_id=file_id,
                source=source,
                semaphore=semaphore,
            ),
            return_exceptions=True,
        )
        if isinstance(res, BaseException):
            if not isinstance(res, Exception):
                raise res
            logger.warning("Lazy PDF index failed for source_id=%s: %s", source_id, res)
            return order_idx, _FileIndexOutcome(
                status="failed", source_id=source_id, title=source.title, error=str(res)[:200]
            )
        return order_idx, res

    async def ensure_indexed(
        self, *, space_id: str, sources: Sequence[AttachedSource]
    ) -> LazyIndexReport:
        """Index missing PDF-backed sources lazily with bounded concurrency."""
        skipped_metadata: list[str] = []
        outcomes: dict[int, _FileIndexOutcome] = {}
        pending: list[tuple[int, str, str, AttachedSource]] = []
        pending_sids: set[str] = set()
        candidates: list[tuple[int, str, AttachedSource]] = []

        for idx, src in enumerate(sources):
            if not (sid := src.effective_source_id):
                skipped_metadata.append(src.item_id or src.title or "unknown")
            else:
                candidates.append((idx, sid, src))

        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def _check_has_source(sid: str, source: AttachedSource) -> bool | None:
            async with semaphore:
                try:
                    return await self._has_indexed_snapshot(space_id=space_id, source=source)
                except (RuntimeError, OSError, TimeoutError, ValueError, TypeError) as exc:
                    logger.warning("has_source check failed for %s: %s", sid, exc)
                    return None

        unique_sources: dict[str, AttachedSource] = {}
        for _, sid, source in candidates:
            unique_sources.setdefault(sid, source)
        unique_sids = list(unique_sources)
        exists_flags = await asyncio.gather(
            *(_check_has_source(sid, unique_sources[sid]) for sid in unique_sids)
        )
        exists_by_sid = dict(zip(unique_sids, exists_flags, strict=True))

        for idx, sid, src in candidates:
            exists = exists_by_sid.get(sid)
            if exists is True:
                outcomes[idx] = _FileIndexOutcome(status="ready", source_id=sid)
            elif exists is None:
                outcomes[idx] = _FileIndexOutcome(
                    status="failed",
                    source_id=sid,
                    title=src.title,
                    error="Knowledge store unavailable during source check",
                )
            elif not src.file_id:
                outcomes[idx] = _FileIndexOutcome(
                    status="failed",
                    source_id=sid,
                    title=src.title,
                    error="not indexed and no file_id",
                )
            elif sid not in pending_sids:
                pending_sids.add(sid)
                pending.append((idx, sid, src.file_id, src))

        indexed_count = 0
        pos = 0
        while pos < len(pending) and indexed_count < self._max_per_turn:
            wave = pending[pos : pos + (self._max_per_turn - indexed_count)]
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

        ordered_items = [outcomes[i] for i in sorted(outcomes)]
        ready = tuple(
            dict.fromkeys(o.source_id for o in ordered_items if o.status in {"ready", "indexed"})
        )
        newly = tuple(dict.fromkeys(o.source_id for o in ordered_items if o.status == "indexed"))
        failed = tuple(o.to_failure_dict() for o in ordered_items if o.status == "failed")
        return LazyIndexReport(
            ready_source_ids=ready,
            newly_indexed=newly,
            skipped_metadata_only=tuple(skipped_metadata),
            failed=failed,
        )


__all__ = ["LazyIndexReport", "LazyPdfIndexer"]
