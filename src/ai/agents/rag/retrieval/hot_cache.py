"""Tiered L1 In-Process Byte-Bounded LRU + L2 Redis Hot-Document Cache and In-RAM Okapi BM25."""

from __future__ import annotations

import inspect
import json
import logging
import math
import re
import time
from collections import Counter, OrderedDict
from collections.abc import Awaitable, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

from redis.exceptions import RedisError

from ai.shared.contracts.knowledge import KnowledgeHit, KnowledgeStore, SourceDocumentReader
from ai.shared.resilience.cache import CORPUS_VERSION_KEY_PREFIX, bump_space_corpus_version
from ai.shared.resilience.resource_profile import resolve_adaptive_resource_profile
from ai.shared.resilience.tool_runner import execute_tool_safely

logger = logging.getLogger(__name__)

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\w+")
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "which",
        "who",
        "why",
        "with",
        "là",
        "và",
        "của",
        "trong",
        "cho",
        "các",
        "những",
        "một",
        "được",
        "có",
    }
)
_MAX_REDIS_DOC_BYTES: Final[int] = 2 * 1024 * 1024
_MAX_HOT_SOURCES_PER_SPACE: Final[int] = 16
_MAX_TRACKED_SPACES: Final[int] = 256


@dataclass(frozen=True, slots=True)
class _L1CacheEntry:
    expires_at: float
    byte_size: int
    hits: tuple[KnowledgeHit, ...]


def _estimate_hits_bytes(hits: Sequence[KnowledgeHit]) -> int:
    return sum(
        len(hit.content.encode("utf-8", errors="ignore")) + len(hit.title) * 2 + 256
        for hit in hits
    )


def _tokenize_bm25(text: str) -> list[str]:
    raw = _TOKEN_RE.findall(text.lower())
    if not raw:
        return []
    filtered = [tok for tok in raw if tok not in _STOPWORDS and (len(tok) > 1 or tok.isdigit())]
    return filtered if filtered else raw


def score_hot_chunks_bm25(
    queries: Sequence[str],
    hits: Sequence[KnowledgeHit],
    *,
    limit: int = 48,
    k1: float = 1.2,
    b: float = 0.75,
) -> list[list[KnowledgeHit]]:
    """Score in-memory hot chunks using true intra-working-set Okapi BM25 in < 5ms."""
    if not queries or not hits:
        return [[] for _ in queries]

    num_docs = len(hits)
    doc_tfs: list[Counter[str]] = []
    doc_lens: list[int] = []
    df: Counter[str] = Counter()

    for hit in hits:
        section = str(hit.metadata.get("section") or "")
        tokens = _tokenize_bm25(f"{hit.title} {section} {hit.content}")
        counts = Counter(tokens)
        doc_tfs.append(counts)
        doc_lens.append(len(tokens))
        for term in counts:
            df[term] += 1

    avg_dl = max(1.0, sum(doc_lens) / max(1, num_docs))
    batches: list[list[KnowledgeHit]] = []

    for query in queries:
        q_terms = list(dict.fromkeys(_tokenize_bm25(query)))
        scored: list[tuple[float, KnowledgeHit]] = []
        for idx, hit in enumerate(hits):
            tf_map = doc_tfs[idx]
            dl = max(1, doc_lens[idx])
            raw_score = 0.0
            for term in q_terms:
                tf = tf_map.get(term, 0)
                if tf <= 0:
                    continue
                n_qi = df.get(term, 0)
                idf = math.log(1.0 + (num_docs - n_qi + 0.5) / (n_qi + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                raw_score += idf * ((tf * (k1 + 1.0)) / max(1e-6, denom))
            if raw_score > 0.0:
                norm_score = min(0.99, raw_score / (raw_score + 2.0))
                scored.append((norm_score, hit.model_copy(update={"score": norm_score})))

        if scored:
            scored.sort(key=lambda item: item[0], reverse=True)
            batches.append([item[1] for item in scored[:limit]])
        else:
            # Preserve candidates when query terms differ lexically (e.g. Vietnamese query -> English PDF).
            batches.append([h.model_copy(update={"score": 0.15}) for h in hits[:limit]])

    return batches


async def _await_if_needed[T](value: T | Awaitable[T]) -> T:
    if inspect.isawaitable(value):
        return await cast(Awaitable[T], value)
    return value


class SourceChunkCache:
    """Two-tier fail-open L1 RAM (byte-bounded LRU) + L2 Redis cache for ordered source chunks."""

    def __init__(
        self,
        redis_client: Any | None = None,
        *,
        ttl_seconds: int = 900,
        key_prefix: str = "ai:rag:src_chunks",
        corpus_ver_prefix: str = CORPUS_VERSION_KEY_PREFIX,
        l1_max_bytes: int | None = None,
        l1_max_docs: int | None = None,
        l1_ttl_seconds: int | None = None,
    ) -> None:
        self._redis = redis_client
        self._ttl = max(30, ttl_seconds)
        self._prefix = key_prefix.rstrip(":")
        self._corpus_ver_prefix = corpus_ver_prefix.rstrip(":")
        profile = resolve_adaptive_resource_profile()
        resolved_bytes = l1_max_bytes if l1_max_bytes is not None else profile.l1_doc_cache_max_bytes
        resolved_docs = l1_max_docs if l1_max_docs is not None else profile.l1_doc_cache_max_docs
        self._l1_max_bytes = max(4 * 1024, resolved_bytes)
        self._l1_max_docs = max(2, resolved_docs)
        self._l1_ttl = max(10, min(self._ttl, l1_ttl_seconds if l1_ttl_seconds is not None else 300))
        self._l1: OrderedDict[str, _L1CacheEntry] = OrderedDict()
        self._l1_total_bytes = 0
        self._local_versions: dict[str, int] = {}
        self._space_sources: OrderedDict[str, OrderedDict[str, None]] = OrderedDict()

    def bump_local_version(self, space_id: str) -> None:
        """Advance in-process corpus version for Redis-free deployments/tests."""
        clean = space_id.strip()
        if clean:
            self._local_versions[clean] = self._local_versions.get(clean, 0) + 1

    async def _corpus_version(self, space_id: str) -> str | None:
        clean = space_id.strip()
        if self._redis is None:
            return str(self._local_versions.get(clean, 0))
        key = f"{self._corpus_ver_prefix}:{clean}"
        try:
            raw = await _await_if_needed(self._redis.get(key))
            if not raw:
                return "0"
            return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            logger.warning("SourceChunkCache corpus version lookup failed (%s)", type(exc).__name__)
            return None

    def _l1_get(self, rkey: str) -> list[KnowledgeHit] | None:
        entry = self._l1.get(rkey)
        if entry is None:
            return None
        if time.monotonic() >= entry.expires_at:
            self._l1.pop(rkey, None)
            self._l1_total_bytes = max(0, self._l1_total_bytes - entry.byte_size)
            return None
        self._l1.move_to_end(rkey)
        return list(entry.hits)

    def _l1_put(self, rkey: str, hits: Sequence[KnowledgeHit]) -> None:
        sorted_hits = tuple(sorted(hits, key=lambda h: h.chunk_index))
        if not sorted_hits:
            return
        byte_size = _estimate_hits_bytes(sorted_hits)
        if byte_size > self._l1_max_bytes:
            return

        existing = self._l1.pop(rkey, None)
        if existing is not None:
            self._l1_total_bytes = max(0, self._l1_total_bytes - existing.byte_size)

        while self._l1 and (
            self._l1_total_bytes + byte_size > self._l1_max_bytes
            or len(self._l1) >= self._l1_max_docs
        ):
            _, evicted = self._l1.popitem(last=False)
            self._l1_total_bytes = max(0, self._l1_total_bytes - evicted.byte_size)

        self._l1[rkey] = _L1CacheEntry(
            expires_at=time.monotonic() + self._l1_ttl,
            byte_size=byte_size,
            hits=sorted_hits,
        )
        self._l1_total_bytes += byte_size

    async def _write_redis(self, rkey: str, hits: Sequence[KnowledgeHit]) -> None:
        if self._redis is None or not hits:
            return
        payload = json.dumps([h.model_dump() for h in hits])
        if len(payload.encode("utf-8")) > _MAX_REDIS_DOC_BYTES:
            return
        try:
            await _await_if_needed(self._redis.set(rkey, payload, ex=self._ttl))
        except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            logger.warning("SourceChunkCache set skipped (%s)", type(exc).__name__)

    async def put_source_chunks(
        self,
        *,
        space_id: str,
        source_id: str,
        hits: Sequence[KnowledgeHit],
        ephemeral: bool = False,
    ) -> None:
        """Write-through sorted chunks into L1 RAM and L2 Redis immediately on parse."""
        clean_space = space_id.strip()
        clean_sid = source_id.strip()
        if not clean_space or not clean_sid or not hits:
            return
        sorted_hits = sorted(hits, key=lambda h: h.chunk_index)
        if ephemeral:
            rkey = f"{self._prefix}:{clean_space}:eph:{clean_sid}"
        else:
            version = await self._corpus_version(clean_space)
            if version is None:
                return
            rkey = f"{self._prefix}:{clean_space}:v{version}:{clean_sid}"
        self._l1_put(rkey, sorted_hits)
        await self._write_redis(rkey, sorted_hits)
        if not ephemeral:
            # Keep ephemeral private chat uploads out of shared space-wide hot overlays.
            self._record_space_source(clean_space, clean_sid)
            await self._update_redis_space_index(clean_space, clean_sid)

    def _record_space_source(self, clean_space: str, clean_sid: str) -> None:
        sources = self._space_sources.get(clean_space)
        if sources is None:
            while len(self._space_sources) >= _MAX_TRACKED_SPACES:
                self._space_sources.popitem(last=False)
            sources = OrderedDict()
            self._space_sources[clean_space] = sources
        else:
            self._space_sources.move_to_end(clean_space)
        sources[clean_sid] = None
        sources.move_to_end(clean_sid)
        while len(sources) > _MAX_HOT_SOURCES_PER_SPACE:
            sources.popitem(last=False)

    async def _update_redis_space_index(
        self,
        clean_space: str,
        clean_sid: str,
        *,
        remove: bool = False,
    ) -> None:
        if self._redis is None:
            return
        idx_key = f"{self._prefix}:space_idx:{clean_space}"
        try:
            raw = await _await_if_needed(self._redis.get(idx_key))
            existing: list[str] = []
            if raw:
                text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                loaded = json.loads(text)
                if isinstance(loaded, list):
                    existing = [str(x).strip() for x in loaded if str(x).strip()]
            rest = [sid for sid in existing if sid != clean_sid]
            updated = rest if remove else [clean_sid, *rest][:_MAX_HOT_SOURCES_PER_SPACE]
            await _await_if_needed(self._redis.set(idx_key, json.dumps(updated), ex=self._ttl))
        except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            logger.warning("SourceChunkCache space index update skipped (%s)", type(exc).__name__)

    def _evict_l1_space(self, clean_space: str, *, source_id: str | None = None) -> None:
        space_prefix = f"{self._prefix}:{clean_space}:"
        suffix = f":{source_id}" if source_id is not None else None
        victim_keys = [
            key
            for key in self._l1
            if key.startswith(space_prefix) and (suffix is None or key.endswith(suffix))
        ]
        for key in victim_keys:
            evicted = self._l1.pop(key, None)
            if evicted is not None:
                self._l1_total_bytes = max(0, self._l1_total_bytes - evicted.byte_size)

    async def _delete_redis_keys(self, *keys: str) -> None:
        if self._redis is None or not keys:
            return
        delete_fn = getattr(self._redis, "delete", None)
        if not callable(delete_fn):
            return
        try:
            await _await_if_needed(delete_fn(*keys))
        except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            logger.warning("SourceChunkCache delete skipped (%s)", type(exc).__name__)

    async def _read_redis_space_index(self, clean_space: str) -> list[str]:
        if self._redis is None:
            return []
        idx_key = f"{self._prefix}:space_idx:{clean_space}"
        try:
            raw = await _await_if_needed(self._redis.get(idx_key))
            if not raw:
                return []
            text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            loaded = json.loads(text)
            if isinstance(loaded, list):
                return [str(x).strip() for x in loaded if str(x).strip()]
        except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            logger.warning("SourceChunkCache space index lookup skipped (%s)", type(exc).__name__)
        return []

    async def invalidate_space(self, space_id: str) -> None:
        """Evict all hot chunks for `space_id` across L1 RAM and L2 Redis immediately."""
        clean_space = space_id.strip()
        if not clean_space:
            return
        local_map = self._space_sources.pop(clean_space, None)
        tracked_sources = list(local_map.keys()) if local_map else []
        self._evict_l1_space(clean_space)

        if self._redis is None:
            self.bump_local_version(clean_space)
            return

        redis_sources = await self._read_redis_space_index(clean_space)
        all_sources = tuple(dict.fromkeys([*tracked_sources, *redis_sources]))
        version = await self._corpus_version(clean_space)
        keys_to_delete = [f"{self._prefix}:space_idx:{clean_space}"]
        for sid in all_sources:
            keys_to_delete.append(f"{self._prefix}:{clean_space}:eph:{sid}")
            if version is not None:
                keys_to_delete.append(f"{self._prefix}:{clean_space}:v{version}:{sid}")
        await self._delete_redis_keys(*keys_to_delete)
        if callable(getattr(self._redis, "incr", None)):
            await bump_space_corpus_version(
                self._redis, clean_space, key_prefix=self._corpus_ver_prefix
            )
        self.bump_local_version(clean_space)

    async def invalidate_source(self, space_id: str, source_id: str) -> None:
        """Evict cached chunks for `source_id` inside `space_id` across L1 RAM and L2 Redis."""
        clean_space = space_id.strip()
        clean_sid = source_id.strip()
        if not clean_space or not clean_sid:
            return
        local_map = self._space_sources.get(clean_space)
        if local_map is not None:
            local_map.pop(clean_sid, None)
            if not local_map:
                self._space_sources.pop(clean_space, None)
        self._evict_l1_space(clean_space, source_id=clean_sid)
        if self._redis is None:
            return
        await self._update_redis_space_index(clean_space, clean_sid, remove=True)
        version = await self._corpus_version(clean_space)
        keys = [f"{self._prefix}:{clean_space}:eph:{clean_sid}"]
        if version is not None:
            keys.append(f"{self._prefix}:{clean_space}:v{version}:{clean_sid}")
        await self._delete_redis_keys(*keys)

    async def get_space_hot_hits(
        self,
        *,
        space_id: str,
        source_types: Sequence[str] = (),
        max_sources: int = 8,
    ) -> list[KnowledgeHit]:
        """Collect hot chunks from the most recent sources in `space_id` via L1 RAM -> L2 Redis."""
        clean_space = space_id.strip()
        if not clean_space or max_sources < 1:
            return []

        recent: list[str] = []
        seen: set[str] = set()
        local_map = self._space_sources.get(clean_space)
        if local_map:
            for sid in reversed(local_map):
                if sid not in seen:
                    seen.add(sid)
                    recent.append(sid)

        if self._redis is not None and len(recent) < max_sources:
            idx_key = f"{self._prefix}:space_idx:{clean_space}"
            try:
                raw = await _await_if_needed(self._redis.get(idx_key))
                if raw:
                    text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                    loaded = json.loads(text)
                    if isinstance(loaded, list):
                        for item in loaded:
                            sid = str(item).strip()
                            if sid and sid not in seen:
                                seen.add(sid)
                                recent.append(sid)
            except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
                logger.warning("SourceChunkCache space index lookup skipped (%s)", type(exc).__name__)

        if not recent:
            return []
        hits, _ = await self.get_hot_only(space_id=clean_space, source_ids=recent[:max_sources])
        if source_types:
            allowed = set(source_types)
            return [h for h in hits if h.source_type in allowed]
        return hits

    async def _read_rkey(self, rkey: str) -> list[KnowledgeHit] | None:
        l1_hits = self._l1_get(rkey)
        if l1_hits is not None:
            return l1_hits
        if self._redis is None:
            return None
        try:
            raw = await _await_if_needed(self._redis.get(rkey))
            if raw:
                text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                parsed = [KnowledgeHit.model_validate(item) for item in json.loads(text)]
                if parsed:
                    parsed.sort(key=lambda h: h.chunk_index)
                    self._l1_put(rkey, parsed)
                    expire_fn = getattr(self._redis, "expire", None)
                    if callable(expire_fn):
                        await _await_if_needed(expire_fn(rkey, self._ttl))
                    return parsed
        except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            logger.warning("SourceChunkCache get skipped (%s)", type(exc).__name__)
        return None

    async def get_hot_only(
        self,
        *,
        space_id: str,
        source_ids: Sequence[str],
    ) -> tuple[list[KnowledgeHit], tuple[str, ...]]:
        """Read cached ordered chunks from L1 RAM -> L2 Redis without touching Qdrant."""
        clean_space = space_id.strip()
        clean_sources = tuple(dict.fromkeys(s.strip() for s in source_ids if s.strip()))
        if not clean_space or not clean_sources:
            return [], ()

        version = await self._corpus_version(clean_space)
        found_by_sid: dict[str, list[KnowledgeHit]] = {}
        missing: list[str] = []

        for sid in clean_sources:
            hits: list[KnowledgeHit] | None = None
            if version is not None:
                hits = await self._read_rkey(f"{self._prefix}:{clean_space}:v{version}:{sid}")
            if hits is None:
                hits = await self._read_rkey(f"{self._prefix}:{clean_space}:eph:{sid}")
            if hits is not None:
                found_by_sid[sid] = hits
            else:
                missing.append(sid)

        combined: list[KnowledgeHit] = []
        for sid in clean_sources:
            combined.extend(found_by_sid.get(sid, ()))
        return combined, tuple(missing)

    async def has_hot_source(self, *, space_id: str, source_id: str) -> bool:
        """Return True when `source_id` already has hot chunks in L1 RAM or L2 Redis."""
        clean_sid = source_id.strip()
        if not clean_sid:
            return False
        hits, missing = await self.get_hot_only(space_id=space_id, source_ids=(clean_sid,))
        return not missing and bool(hits)

    async def get_or_fetch(
        self,
        store: KnowledgeStore,
        *,
        space_id: str,
        source_ids: Sequence[str],
        max_chunks: int = 128,
    ) -> list[KnowledgeHit]:
        """Fetch ordered chunks for `source_ids` from L1/L2 cache or `SourceDocumentReader`."""
        clean_space = space_id.strip()
        clean_sources = tuple(dict.fromkeys(s.strip() for s in source_ids if s.strip()))
        if not clean_space or not clean_sources:
            return []

        hot_hits, missing = await self.get_hot_only(
            space_id=clean_space, source_ids=clean_sources
        )
        if not missing:
            return hot_hits
        if not isinstance(store, SourceDocumentReader):
            return hot_hits

        version = await self._corpus_version(clean_space)
        cached_by_sid: dict[str, list[KnowledgeHit]] = {sid: [] for sid in clean_sources}
        for hit in hot_hits:
            if hit.source_id in cached_by_sid:
                cached_by_sid[hit.source_id].append(hit)

        fetched: list[KnowledgeHit] = await execute_tool_safely(
            store.fetch_source_chunks,
            space_id=clean_space,
            source_ids=missing,
            max_chunks=max_chunks,
        )
        grouped: dict[str, list[KnowledgeHit]] = {sid: [] for sid in missing}
        for hit in fetched:
            if hit.source_id in grouped:
                grouped[hit.source_id].append(hit)
        for sid in missing:
            sid_hits = sorted(grouped[sid], key=lambda h: h.chunk_index)
            cached_by_sid[sid] = sid_hits
            if sid_hits and version is not None:
                rkey = f"{self._prefix}:{clean_space}:v{version}:{sid}"
                self._l1_put(rkey, sid_hits)
                await self._write_redis(rkey, sid_hits)

        combined: list[KnowledgeHit] = []
        for sid in clean_sources:
            combined.extend(cached_by_sid.get(sid, ()))
        return combined

    def snapshot(self) -> dict[str, int]:
        """Return bounded L1 hot-document cache occupancy telemetry."""
        return {
            "l1_docs": len(self._l1),
            "l1_bytes": self._l1_total_bytes,
            "l1_max_bytes": self._l1_max_bytes,
            "l1_max_docs": self._l1_max_docs,
        }


__all__ = ["SourceChunkCache", "score_hot_chunks_bm25"]
