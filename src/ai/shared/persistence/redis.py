"""Async Redis client factory and typing helper."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from redis.asyncio import Redis

from ai.shared.config.database import RedisConfig
from ai.shared.resilience.contracts import await_redis


@asynccontextmanager
async def create_redis_client(
    config: RedisConfig,
    *,
    url_override: str | None = None,
    max_connections: int | None = None,
    socket_timeout: float | None = None,
) -> AsyncIterator[Redis | None]:
    """Yield a managed async Redis client, or `None` when the target URL is empty."""
    target_url = (
        url_override.strip()
        if url_override is not None
        else config.redis_url.get_secret_value().strip()
    )
    if not target_url:
        yield None
        return

    client: Redis = Redis.from_url(
        target_url,
        decode_responses=True,
        socket_connect_timeout=config.redis_socket_connect_timeout,
        socket_timeout=(
            socket_timeout if socket_timeout is not None else config.redis_socket_timeout
        ),
        max_connections=max_connections or config.redis_max_connections,
    )
    try:
        yield client
    finally:
        await client.aclose()


__all__ = ["await_redis", "create_redis_client"]
