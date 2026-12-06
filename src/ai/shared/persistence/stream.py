"""Factory selecting Redis Streams or in-memory `RunStreamHub` implementation."""

from __future__ import annotations

from typing import Any

from ai.shared.contracts.stream import RunStreamHub
from ai.shared.persistence.stream_memory import MemoryStreamHub
from ai.shared.persistence.stream_redis import RedisStreamHub


def create_stream_hub(
    redis_client: Any | None = None,
    *,
    ttl_seconds: int = 300,
) -> RunStreamHub:
    """Select RedisStreamHub when Redis is configured, otherwise MemoryStreamHub."""
    if redis_client is not None:
        return RedisStreamHub(redis_client, ttl_seconds=ttl_seconds)
    return MemoryStreamHub()


__all__ = ["create_stream_hub"]
