"""Unit tests for dual-Redis corpus invalidation routing, SSOT re-exports, and cache probe."""

from __future__ import annotations

import ast
import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import Response
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from ai.agents.rag.cache import redis as rag_redis_cache
from ai.api.domains.conversation.chat import _invoke_prepared_sync
from ai.api.domains.knowledge import delete_knowledge_source, delete_space_knowledge
from ai.api.kernel.lifecycle.disconnect import ClientDisconnected
from ai.api.kernel.lifecycle.execution import build_run_spec
from ai.api.kernel.streaming.sse import iter_graph_events
from ai.audit.persistence.store import MemoryAuditStore
from ai.observability.metrics import ToolExecutionMetrics
from ai.orchestrator.context.history.compact import NullCompactor
from ai.orchestrator.runtime import PreparedRun
from ai.shared.config.database import (
    DatabaseConfig,
    PostgresConfig,
    QdrantConfig,
    RedisConfig,
)
from ai.shared.contracts.identity.space import SpaceContext
from ai.shared.contracts.model_binding import ResolvedModelBinding
from ai.shared.contracts.rate_limit import RateLimitResult
from ai.shared.persistence.health import build_infrastructure_probes
from ai.shared.persistence.lease import MemoryLeaseStore
from ai.shared.persistence.rate_limiter import NoOpRateLimiter
from ai.shared.persistence.run_control import InMemoryRunCancellationRegistry
from ai.shared.resilience import corpus as corpus_ssot
from ai.shared.resilience.concurrency import RunConcurrencyGate
from ai.shared.resilience.journal_store import MemoryJournal, MutationRecord
from ai.shared.resilience.token_budget import InMemoryTokenBudget


class _FakeRedis:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.ping_calls = 0

    async def incr(self, key: str) -> int:
        nxt = self.counts.get(key, 0) + 1
        self.counts[key] = nxt
        return nxt

    async def get(self, key: str) -> str | None:
        val = self.counts.get(key)
        return str(val) if val is not None else None

    async def ping(self) -> bool:
        self.ping_calls += 1
        return True


class _FakeKnowledgeStore:
    async def delete_source(self, *, space_id: str, source_type: str, source_id: str) -> bool:
        del space_id, source_type, source_id
        return True

    async def delete_space(self, *, space_id: str) -> bool:
        del space_id
        return True


class _FakeGraph:
    checkpointer: Any = None

    def __init__(self, *, journal: MemoryJournal, space_id: str, trace_id: str) -> None:
        self._journal = journal
        self._space_id = space_id
        self._trace_id = trace_id

    async def ainvoke(self, _graph_input: Any, config: Any = None) -> dict[str, Any]:
        del config
        self._journal.record(
            self._space_id,
            self._trace_id,
            MutationRecord(
                agent="library",
                tool="save_note",
                entity_type="note",
                entity_id="n-1",
                undo_method="DELETE",
                undo_path="/api/v1/spaces/personal-space-1/library/notes/n-1",
            ),
        )
        return {"messages": [AIMessage(content="saved")]}

    async def astream_events(
        self, _graph_input: Any, config: Any = None, version: str = "v2"
    ) -> AsyncIterator[dict[str, Any]]:
        del config, version
        self._journal.record(
            self._space_id,
            self._trace_id,
            MutationRecord(
                agent="library",
                tool="save_note",
                entity_type="note",
                entity_id="n-2",
                undo_method="DELETE",
                undo_path="/api/v1/spaces/personal-space-1/library/notes/n-2",
            ),
        )
        yield {"event": "on_chat_model_stream", "data": {"chunk": AIMessage(content="ok")}}
        yield {
            "event": "on_chain_end",
            "name": "LangGraph",
            "data": {"output": {"messages": [AIMessage(content="ok")]}},
        }


def _db_config() -> DatabaseConfig:
    return DatabaseConfig(
        postgres=PostgresConfig(database_url=SecretStr("")),
        redis=RedisConfig(redis_url=SecretStr("redis://primary:6379/0")),
        qdrant=QdrantConfig(qdrant_url=""),
    )


def _prepared_run(
    *, space_id: str, trace_id: str, graph: Any, stateless: bool = False
) -> PreparedRun:
    return PreparedRun(
        space=SpaceContext(
            space_id=space_id, space_type="project", chat_id="ch-corpus", trace_id=trace_id
        ),
        limit_result=RateLimitResult(allowed=True, limit=10, remaining=9, reset_after_seconds=60),
        run_config={"configurable": {"thread_id": "ch-corpus"}},
        llm_override=None,
        graph=graph,
        graph_input={},
        stateless=stateless,
        model_binding=ResolvedModelBinding(
            source="platform",
            role="default",
            model="test-model",
            provider="test-provider",
        ),
        budget_scope=space_id,
    )


@pytest.mark.asyncio
async def test_sync_disconnect_cancels_graph_before_returning() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class SlowGraph:
        checkpointer: Any = None

        async def ainvoke(self, _graph_input: Any, config: Any = None) -> None:
            del config
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

    class DisconnectedRequest:
        async def receive(self) -> dict[str, str]:
            await started.wait()
            return {"type": "http.disconnect"}

    prepared = _prepared_run(space_id="sp-disconnect", trace_id="tr-disconnect", graph=SlowGraph())
    leases = MemoryLeaseStore(ttl_seconds=30.0)
    container = cast(
        Any,
        SimpleNamespace(
            concurrency_gate=RunConcurrencyGate(max_global=2, max_per_space=2),
            thread_leases=leases,
            cache_redis_client=None,
            tool_metrics=ToolExecutionMetrics(),
            audit_store=MemoryAuditStore(),
            byok_budget=None,
            compactor=NullCompactor(),
            background_tasks=None,
            settings=SimpleNamespace(
                llm=SimpleNamespace(model="test-model"),
                chat=SimpleNamespace(timeout_seconds=30.0),
            ),
        ),
    )
    with pytest.raises(ClientDisconnected):
        await _invoke_prepared_sync(
            container=container,
            response=Response(),
            prepared=prepared,
            token_budget=InMemoryTokenBudget(max_tokens_per_window=1000),
            mutation_journal=MemoryJournal(),
            started=0.0,
            raw_request=cast(Any, DisconnectedRequest()),
        )
    assert cancelled.is_set()
    next_lease = await leases.acquire(prepared.space.space_id, prepared.space.chat_id)
    assert next_lease is not None
    await next_lease.release()


@pytest.mark.asyncio
async def test_corpus_versioning_ssot_and_rag_reexports() -> None:
    assert rag_redis_cache.CORPUS_VERSION_PREFIX == corpus_ssot.CORPUS_VERSION_PREFIX
    assert rag_redis_cache.corpus_version_key is corpus_ssot.corpus_version_key
    assert rag_redis_cache.bump_corpus_version is corpus_ssot.bump_corpus_version
    assert rag_redis_cache.read_corpus_version is corpus_ssot.read_corpus_version

    corpus_source = Path("src/ai/shared/resilience/corpus.py").read_text(encoding="utf-8")
    tree = ast.parse(corpus_source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("ai.agents", "ai.api", "ai.orchestrator"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("ai.agents", "ai.api", "ai.orchestrator"))

    cache_redis = _FakeRedis()
    assert await corpus_ssot.read_corpus_version(cache_redis, "sp-1") == "0"
    assert await corpus_ssot.bump_corpus_version(cache_redis, "sp-1") is True
    assert await rag_redis_cache.read_corpus_version(cache_redis, "sp-1") == "1"


@pytest.mark.asyncio
async def test_build_infrastructure_probes_adds_redis_cache_only_when_distinct() -> None:
    primary = _FakeRedis()
    cache = _FakeRedis()
    db_cfg = _db_config()

    probes_none = build_infrastructure_probes(
        db_cfg, None, cast(Any, primary), None, redis_cache_client=None
    )
    assert [p.name for p in probes_none] == ["postgres", "redis", "qdrant"]

    probes_same = build_infrastructure_probes(
        db_cfg, None, cast(Any, primary), None, redis_cache_client=cast(Any, primary)
    )
    assert [p.name for p in probes_same] == ["postgres", "redis", "qdrant"]

    probes_distinct = build_infrastructure_probes(
        db_cfg, None, cast(Any, primary), None, redis_cache_client=cast(Any, cache)
    )
    assert [p.name for p in probes_distinct] == ["postgres", "redis", "redis_cache", "qdrant"]
    cache_probe = next(p for p in probes_distinct if p.name == "redis_cache")
    status = await cache_probe.check()
    assert status.status == "ok"
    assert status.required is True
    assert cache.ping_calls == 1
    assert primary.ping_calls == 0


@pytest.mark.asyncio
async def test_knowledge_delete_routes_bump_corpus_version_on_cache_redis() -> None:
    primary = _FakeRedis()
    cache = _FakeRedis()
    container = cast(
        Any,
        SimpleNamespace(redis_client=primary, cache_redis_client=cache),
    )
    store = cast(Any, _FakeKnowledgeStore())
    engine = cast(Any, object())

    res_src = await delete_knowledge_source(
        source_type="page",
        source_id="pg-1",
        store=store,
        retrieval_engine=engine,
        container=container,
        limiter=NoOpRateLimiter(),
        space_id="sp-kb",
    )
    assert res_src.deleted is True
    assert cache.counts == {"ai:rag:corpus_ver:sp-kb": 1}
    assert primary.counts == {}

    res_space = await delete_space_knowledge(
        space_id="sp-kb",
        store=store,
        retrieval_engine=engine,
        container=container,
        limiter=NoOpRateLimiter(),
    )
    assert res_space.deleted is True
    assert cache.counts == {"ai:rag:corpus_ver:sp-kb": 2}
    assert primary.counts == {}


@pytest.mark.asyncio
async def test_build_run_spec_and_sse_route_corpus_invalidation_to_cache_redis() -> None:
    primary = _FakeRedis()
    cache = _FakeRedis()
    journal = MemoryJournal()
    graph = _FakeGraph(journal=journal, space_id="sp-sse", trace_id="tr-sse")
    gate = RunConcurrencyGate(max_global=2, max_per_space=2)
    leases = MemoryLeaseStore(ttl_seconds=30.0)
    permit = await gate.acquire("sp-sse")
    lease = await leases.acquire("sp-sse", "ch-corpus")
    container = cast(
        Any,
        SimpleNamespace(
            redis_client=primary,
            cache_redis_client=cache,
            agent_registry=SimpleNamespace(names=frozenset()),
            byok_budget=None,
            tool_metrics=ToolExecutionMetrics(),
            audit_store=MemoryAuditStore(),
            compactor=NullCompactor(),
            background_tasks=None,
            thread_leases=leases,
            settings=SimpleNamespace(
                llm=SimpleNamespace(model="test-model"),
                chat=SimpleNamespace(timeout_seconds=30.0),
            ),
        ),
    )
    spec = build_run_spec(
        container,
        _prepared_run(space_id="sp-sse", trace_id="tr-sse", graph=graph),
        lease=lease,
        permit=permit,
        cancel_registry=InMemoryRunCancellationRegistry(),
        token_budget=InMemoryTokenBudget(max_tokens_per_window=1000),
        mutation_journal=journal,
    )
    assert spec.redis_client is primary
    assert spec.cache_redis_client is cache

    events = [item async for item in iter_graph_events(spec)]
    assert any(kind == "run.finished" for kind, _ in events)
    assert cache.counts == {"ai:rag:corpus_ver:sp-sse": 1}
    assert primary.counts == {}


@pytest.mark.asyncio
async def test_sync_chat_targets_cache_redis_for_corpus_invalidation() -> None:
    primary = _FakeRedis()
    cache = _FakeRedis()
    journal = MemoryJournal()
    graph = _FakeGraph(journal=journal, space_id="sp-sync", trace_id="tr-sync")
    container = cast(
        Any,
        SimpleNamespace(
            redis_client=primary,
            cache_redis_client=cache,
            concurrency_gate=RunConcurrencyGate(max_global=2, max_per_space=2),
            thread_leases=MemoryLeaseStore(ttl_seconds=30.0),
            tool_metrics=ToolExecutionMetrics(),
            audit_store=MemoryAuditStore(),
            byok_budget=None,
            compactor=NullCompactor(),
            background_tasks=None,
            settings=SimpleNamespace(
                llm=SimpleNamespace(model="test-model"),
                chat=SimpleNamespace(timeout_seconds=30.0),
            ),
        ),
    )
    resp = await _invoke_prepared_sync(
        container=container,
        response=Response(),
        prepared=_prepared_run(space_id="sp-sync", trace_id="tr-sync", graph=graph, stateless=True),
        token_budget=InMemoryTokenBudget(max_tokens_per_window=1000),
        mutation_journal=journal,
        started=0.0,
    )
    assert resp.response.status == "completed"
    assert cache.counts == {"ai:rag:corpus_ver:sp-sync": 1}
    assert primary.counts == {}
