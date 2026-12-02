"""LangGraph long-term cross-thread Store lifecycle (Postgres or in-memory)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from ai.shared.config.database import PostgresConfig


@asynccontextmanager
async def create_memory_store(config: PostgresConfig) -> AsyncIterator[BaseStore]:
    """Yield an async cross-thread BaseStore using Postgres when configured."""
    if not config.is_configured:
        yield InMemoryStore()
        return

    from langgraph.store.postgres.aio import AsyncPostgresStore
    from psycopg import AsyncConnection
    from psycopg.rows import DictRow, dict_row
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool(
        conninfo=config.database_url.get_secret_value(),
        connection_class=AsyncConnection[DictRow],
        min_size=config.pg_pool_min_size,
        max_size=config.pg_pool_max_size,
        timeout=config.pg_pool_timeout_seconds,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )
    async with pool:
        store = AsyncPostgresStore(pool)
        if config.pg_setup_on_startup:
            await store.setup()
        yield store
