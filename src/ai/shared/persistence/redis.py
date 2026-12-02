"""Async Redis client factory and typing helper."""

import inspect
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from typing import cast

from redis.asyncio import Redis

from ai.shared.config.database import RedisConfig


async def await_redis[T](value: T | Awaitable[T]) -> T:
    """Resolve `redis.asyncio` methods typed as `T | Awaitable[T]`."""
    if inspect.isawaitable(value):
        return await cast(Awaitable[T], value)
    return value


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
