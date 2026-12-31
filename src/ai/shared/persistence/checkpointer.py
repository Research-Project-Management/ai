"""LangGraph checkpointer lifecycle and shared Postgres connection pool."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Final

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from ai.shared.config.database import PostgresConfig

_ALLOWED_MSGPACK_MODULES: Final[tuple[tuple[str, str], ...]] = (
    ("ai.agents.rag.capabilities.retrieval.contracts", "RankedPassage"),
    ("ai.shared.contracts.agents.result", "AgentResult"),
    ("ai.shared.contracts.agents.assignment", "AgentTaskAssignment"),
    ("ai.shared.contracts.agents.handoff", "BlackboardEntry"),
    ("ai.shared.contracts.agents.handoff", "AgentHandoff"),
    ("ai.shared.contracts.agents.handoff", "EvidenceItem"),
    ("ai.shared.contracts.agents.registry", "AgentName"),
    ("ai.shared.contracts.routing.decision", "RouteDecision"),
    ("ai.shared.contracts.reception", "InputEnvelope"),
    ("ai.shared.contracts.classification", "ClassificationResult"),
    ("ai.shared.contracts.classification", "ClassificationContext"),
    ("ai.shared.contracts.classification", "TaskUnderstanding"),
    ("ai.shared.contracts.classification", "ExecutionConstraints"),
    ("ai.shared.contracts.citation", "CitationItem"),
    ("ai.shared.contracts.harness", "BlackboardEntry"),
    ("ai.shared.contracts.harness", "HarnessProfile"),
    ("ai.shared.contracts.harness", "HarnessTelemetry"),
    ("ai.shared.contracts.harness", "VerificationVerdict"),
    ("ai.shared.contracts.interaction", "ClarificationAnswer"),
    ("ai.shared.contracts.interaction", "ClarificationQuestion"),
    ("ai.shared.contracts.interaction", "QuestionOption"),
    ("ai.shared.contracts.interaction", "TodoItem"),
    ("ai.shared.contracts.knowledge_ports", "RankedPassage"),
    ("ai.shared.contracts.run_control", "RunUsage"),
    ("ai.shared.contracts.history.session", "SessionSummary"),
    ("ai.shared.contracts.workflow.context_plan", "ContextPlan"),
    ("ai.shared.contracts.workflow.runtime", "RuntimeEvent"),
    ("ai.shared.contracts.workflow.runtime", "RuntimeSnapshot"),
    ("ai.shared.contracts.workflow.runtime.events", "RuntimeEvent"),
    ("ai.shared.contracts.workflow.runtime.state", "RuntimeSnapshot"),
    ("ai.shared.contracts.governance", "GovernanceAuditEvent"),
    ("ai.shared.contracts.research", "ResearchTask"),
    ("ai.agents.library.application.contracts", "LibraryOperation"),
    ("ai.agents.library.application.contracts", "LibraryLifecycleEvent"),
)


@asynccontextmanager
async def create_postgres_pool(config: PostgresConfig) -> AsyncIterator[Any | None]:
    """Open a single bounded `AsyncConnectionPool` per worker lifespan when Postgres is configured."""
    if not config.is_configured:
        yield None
        return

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
        yield pool


@asynccontextmanager
async def create_checkpointer(
    config: PostgresConfig,
    *,
    pool: Any | None = None,
) -> AsyncIterator[BaseCheckpointSaver]:
    """Yield an async LangGraph checkpointer reusing `pool` when provided."""
    serde = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)
    if not config.is_configured:
        yield MemorySaver(serde=serde)
        return

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    if pool is not None:
        saver = AsyncPostgresSaver(pool, serde=serde)
        if config.pg_setup_on_startup:
            await saver.setup()
        yield saver
        return

    async with create_postgres_pool(config) as owned_pool:
        if owned_pool is None:
            yield MemorySaver(serde=serde)
            return
        saver = AsyncPostgresSaver(owned_pool, serde=serde)
        if config.pg_setup_on_startup:
            await saver.setup()
        yield saver
