"""Space-isolated L2 Redis response cache for standalone read-only `rag_agent` queries."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
from collections.abc import Awaitable, Sequence
from typing import Any, cast

from redis.exceptions import RedisError

from ai.shared.contracts.agent_spec import AgentOutput, RunUsage

logger = logging.getLogger(__name__)
_CORPUS_VER_PREFIX = "ai:rag:corpus_ver"


async def _await_if_needed[T](value: T | Awaitable[T]) -> T:
    if inspect.isawaitable(value):
        return await cast(Awaitable[T], value)
    return value


def build_rag_cache_key(
    *,
    space_id: str,
    query: str,
    source_ids: Sequence[str] = (),
    source_types: Sequence[str] = (),
    corpus_version: str = "0",
    prefix: str = "ai:rag:resp",
) -> str:
    """Compute a deterministic, space- and corpus-version-isolated SHA-256 cache key."""
    norm_q = " ".join(query.strip().lower().split())
    payload = {
        "q": norm_q,
        "sids": sorted(s.strip() for s in source_ids if s.strip()),
        "stypes": sorted(t.strip() for t in source_types if t.strip()),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    ver = corpus_version.strip() or "0"
    return f"{prefix.rstrip(':')}:{space_id.strip()}:v{ver}:{digest}"


async def bump_space_corpus_version(
    redis_client: Any | None,
    space_id: str,
    *,
    key_prefix: str = _CORPUS_VER_PREFIX,
) -> None:
    """Atomically bump the space corpus version so stale RAG answers miss immediately."""
    if redis_client is None or not space_id.strip():
        return
    key = f"{key_prefix.rstrip(':')}:{space_id.strip()}"
    try:
        await _await_if_needed(redis_client.incr(key))
    except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
        logger.warning("RAG corpus version bump skipped (%s)", type(exc).__name__)


class RagResponseCache:
    """Fail-open Redis L2 cache storing verified, non-abstained standalone RAG answers."""

    def __init__(
        self,
        redis_client: Any,
        *,
        ttl_seconds: int = 300,
        key_prefix: str = "ai:rag:resp",
        corpus_ver_prefix: str = _CORPUS_VER_PREFIX,
    ) -> None:
        self._redis = redis_client
        self._ttl = max(10, ttl_seconds)
        self._prefix = key_prefix
        self._corpus_ver_prefix = corpus_ver_prefix

    async def _corpus_version(self, space_id: str) -> str | None:
        key = f"{self._corpus_ver_prefix.rstrip(':')}:{space_id.strip()}"
        try:
            raw = await _await_if_needed(self._redis.get(key))
            if not raw:
                return "0"
            return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            # Bypass cache on Redis outage instead of colliding with stale epoch "0".
            logger.warning("RAG corpus version lookup failed (%s); bypassing cache", type(exc).__name__)
            return None

    async def invalidate_space(self, space_id: str) -> None:
        """Invalidate all cached RAG responses for `space_id` in O(1) via epoch bump."""
        await bump_space_corpus_version(
            self._redis,
            space_id,
            key_prefix=self._corpus_ver_prefix,
        )

    async def get(
        self,
        *,
        space_id: str,
        query: str,
        source_ids: Sequence[str] = (),
        source_types: Sequence[str] = (),
    ) -> AgentOutput | None:
        version = await self._corpus_version(space_id)
        if version is None:
            return None
        key = build_rag_cache_key(
            space_id=space_id,
            query=query,
            source_ids=source_ids,
            source_types=source_types,
            corpus_version=version,
            prefix=self._prefix,
        )
        try:
            raw = await _await_if_needed(self._redis.get(key))
            if not raw:
                return None
            text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            parsed = AgentOutput.model_validate_json(text)
            return parsed.model_copy(
                update={
                    "usage": RunUsage(),
                    "artifacts": {**parsed.artifacts, "cache_hit": True},
                }
            )
        except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            logger.warning("RAG response cache get skipped (%s)", type(exc).__name__)
            return None

    async def set(
        self,
        *,
        space_id: str,
        query: str,
        source_ids: Sequence[str] = (),
        source_types: Sequence[str] = (),
        output: AgentOutput,
    ) -> None:
        if (
            output.status != "ok"
            or not output.is_final
            or bool(output.artifacts.get("abstained"))
            or output.artifacts.get("verified") is False
        ):
            return
        version = await self._corpus_version(space_id)
        if version is None:
            return
        key = build_rag_cache_key(
            space_id=space_id,
            query=query,
            source_ids=source_ids,
            source_types=source_types,
            corpus_version=version,
            prefix=self._prefix,
        )
        try:
            await _await_if_needed(self._redis.set(key, output.model_dump_json(), ex=self._ttl))
        except (RedisError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            logger.warning("RAG response cache set skipped (%s)", type(exc).__name__)
