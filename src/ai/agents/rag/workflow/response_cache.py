"""Space-isolated L2 Redis response cache for standalone read-only `rag_agent` queries."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from typing import Any

from ai.shared.contracts.agent_spec import AgentOutput

logger = logging.getLogger(__name__)


def build_rag_cache_key(
    *,
    space_id: str,
    query: str,
    source_ids: Sequence[str] = (),
    source_types: Sequence[str] = (),
    prefix: str = "ai:rag:resp",
) -> str:
    """Compute a deterministic, space-isolated SHA-256 cache key in O(|query|)."""
    norm_q = " ".join(query.strip().lower().split())
    payload = {
        "q": norm_q,
        "sids": sorted(s.strip() for s in source_ids if s.strip()),
        "stypes": sorted(t.strip() for t in source_types if t.strip()),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return f"{prefix.rstrip(':')}:{space_id.strip()}:{digest}"


class RagResponseCache:
    """Fail-open Redis L2 cache storing verified, non-abstained standalone RAG answers."""

    def __init__(
        self,
        redis_client: Any,
        *,
        ttl_seconds: int = 300,
        key_prefix: str = "ai:rag:resp",
    ) -> None:
        self._redis = redis_client
        self._ttl = max(10, ttl_seconds)
        self._prefix = key_prefix

    async def get(
        self,
        *,
        space_id: str,
        query: str,
        source_ids: Sequence[str] = (),
        source_types: Sequence[str] = (),
    ) -> AgentOutput | None:
        key = build_rag_cache_key(
            space_id=space_id,
            query=query,
            source_ids=source_ids,
            source_types=source_types,
            prefix=self._prefix,
        )
        try:
            raw = await self._redis.get(key)
            if not raw:
                return None
            text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            parsed = AgentOutput.model_validate_json(text)
            return parsed.model_copy(
                update={"artifacts": {**parsed.artifacts, "cache_hit": True}}
            )
        except (OSError, TimeoutError, RuntimeError, ValueError) as exc:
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
        key = build_rag_cache_key(
            space_id=space_id,
            query=query,
            source_ids=source_ids,
            source_types=source_types,
            prefix=self._prefix,
        )
        try:
            await self._redis.set(key, output.model_dump_json(), ex=self._ttl)
        except (OSError, TimeoutError, RuntimeError, ValueError) as exc:
            logger.warning("RAG response cache set skipped (%s)", type(exc).__name__)
