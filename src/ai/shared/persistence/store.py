"""LangGraph long-term cross-thread Store lifecycle (shared Postgres pool or in-memory)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from ai.shared.config.database import PostgresConfig
from ai.shared.persistence.checkpointer import create_postgres_pool


@asynccontextmanager
async def create_memory_store(
    config: PostgresConfig,
    *,
    pool: Any | None = None,
) -> AsyncIterator[BaseStore]:
    """Yield an async cross-thread BaseStore reusing `pool` when provided."""
    if not config.is_configured:
        yield InMemoryStore()
        return

    from langgraph.store.postgres.aio import AsyncPostgresStore

    if pool is not None:
        store = AsyncPostgresStore(pool)
        if config.pg_setup_on_startup:
            await store.setup()
        yield store
        return

    async with create_postgres_pool(config) as owned_pool:
        if owned_pool is None:
            yield InMemoryStore()
            return
        store = AsyncPostgresStore(owned_pool)
        if config.pg_setup_on_startup:
            await store.setup()
        yield store
