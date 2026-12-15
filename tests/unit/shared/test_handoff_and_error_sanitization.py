"""Unit tests for handoff bounds, error sanitization, and reserved graph node names."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Self, cast

import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.store.memory import InMemoryStore
from pydantic import SecretStr, ValidationError
from redis.exceptions import RedisError

from ai.agents.rag.capabilities.ingestion.queue import QueuedIngestionPayload
from ai.composition.builder import enter_infra
from ai.harness.blackboard import build_structured_handoff
from ai.orchestrator.context.policy import SlidingWindowContextPolicy
from ai.orchestrator.pipeline.nodes import RootGraphNodes
from ai.shared.config.database import DatabaseConfig, PostgresConfig, QdrantConfig, RedisConfig
from ai.shared.config.embedding import EmbeddingConfig
from ai.shared.config.llm import LLMConfig
from ai.shared.config.server import AppEnvironment, ServerConfig
from ai.shared.config.settings import Settings
from ai.shared.contracts.agents.definition import RESERVED_NODE_NAMES
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.errors import sanitize_error_message
from ai.shared.contracts.knowledge_ports import (
    IngestDocumentRequest,
    IngestionJobRecord,
    IngestResult,
)
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.extensions.mcp import McpServerConfig, McpSpaceRegistry
from ai.shared.llm.catalog import resolve_catalog_override
from ai.shared.llm.factory import build_chat_model
from ai.shared.llm.override import bind_llm_override
from ai.shared.llm.pool_router import ContextAwareChatRunnable
from ai.shared.persistence.stream_redis import RedisStreamHub
from ai.worker import _process_queued_message


def test_catalog_override_rotates_key_pool_keeps_fast_role_and_applies_reasoning_effort() -> None:
    cfg = LLMConfig(
        base_url="https://api.platform.example/v1",
        api_key=SecretStr("key-1"),
        extra_api_keys=SecretStr("key-2, key-3"),
        fallback_api_key=SecretStr(""),
        model="gemini-2.5-flash",
        orchestrator_model="gemini-2.5-flash-lite",
        reasoning_effort="medium",
        max_retries=3,
    )
    override = resolve_catalog_override("gemini-2.5-pro", cfg)
    assert override is not None
    assert override.is_byok is False

    default_proxy = ContextAwareChatRunnable(
            build_chat_model(cfg, role="default"),
        config=cfg,
            role="default",
    )
    fast_proxy = ContextAwareChatRunnable(
            build_chat_model(cfg, role="orchestrator"),
        config=cfg,
            role="orchestrator",
    )

    seen_keys: list[str] = []
    seen_retries: list[int] = []
    with bind_llm_override(override):
        for _ in range(3):
            target = default_proxy._active_target()
            assert len(getattr(target, "fallbacks", ())) >= 2
            primary = getattr(target, "runnable", target)
            assert primary.model_name == "gemini-2.5-pro"
            assert primary.reasoning_effort == "medium"
            seen_retries.append(primary.max_retries)
            seen_keys.append(primary.openai_api_key.get_secret_value())

        # The orchestrator role stays on its configured model under a default-only catalog override.
        fast_target = fast_proxy._active_target()
        fast_primary = getattr(fast_target, "runnable", fast_target)
        assert fast_primary.model_name == "gemini-2.5-flash-lite"

    assert seen_retries == [3, 1, 1]
    assert set(seen_keys) == {"key-1", "key-2", "key-3"}


@pytest.mark.asyncio
async def test_mcp_forbidden_headers_and_multi_worker_tool_hydration() -> None:
    for bad_header in ("Host", "Content-Length", "Transfer-Encoding", "Connection", "Upgrade"):
        with pytest.raises(ValidationError):
            McpServerConfig(
                slug="bad",
                url="https://mcp.example.com/rpc",
                headers={bad_header: "evil"},
            )

    class _FakeTransport:
        async def list_tools(self) -> list[dict[str, Any]]:
            return [{"name": "query_papers", "description": "Query workspace papers"}]

        async def call_tool(self, raw_name: str, arguments: dict[str, Any]) -> Any:
            return {"tool": raw_name, "args": arguments}

    shared_store = InMemoryStore()
    worker_1 = McpSpaceRegistry(store=shared_store)
    cfg = McpServerConfig(slug="zotero", url="https://mcp.example.com/zotero")
    await worker_1.aupsert("space-mcp", cfg)
    await worker_1.refresh("space-mcp", "zotero", _FakeTransport())

    # Worker 2 starts with an empty local cache and hydrates via RootGraphNodes.initialize
    worker_2 = McpSpaceRegistry(store=shared_store)
    assert worker_2.list_tools("space-mcp", "zotero") == []

    class _StubPlanner:
        async def plan(self, *_args: Any) -> Any:
            return RouteDecision(mode="direct"), None

    nodes = RootGraphNodes(
        llm=RunnableLambda(lambda _: AIMessage(content="ok")),
        registry=AgentRegistry(),
        planner=cast(Any, _StubPlanner()),
        context_policy=SlidingWindowContextPolicy(),
        output_guards=(),
        max_rounds=2,
        store=shared_store,
        mcp_registry=worker_2,
    )
    await nodes.initialize(
        {"messages": [HumanMessage(content="hi")]},
        {"configurable": {"space_id": "space-mcp", "thread_id": "th-1"}},
    )
    hydrated_tools = worker_2.list_tools("space-mcp", "zotero")
    assert len(hydrated_tools) == 1
    assert hydrated_tools[0].pinned_name == "mcp__zotero__query_papers"


@pytest.mark.asyncio
async def test_worker_dead_letters_after_five_deliveries_and_marks_unexpected_crash_failed(
    tmp_path: Path,
) -> None:
    class _Store:
        def __init__(self) -> None:
            self.records: dict[str, IngestionJobRecord] = {}

        async def get(self, job_id: str) -> IngestionJobRecord | None:
            return self.records.get(job_id)

        async def save(self, record: IngestionJobRecord) -> None:
            self.records[record.job_id] = record

    class _Queue:
        def __init__(self) -> None:
            self.acked: list[str] = []

        async def ack(self, message_id: str) -> None:
            self.acked.append(message_id)

    spool_1 = tmp_path / "poison.bin"
    spool_1.write_bytes(b"pdf")
    payload_1 = QueuedIngestionPayload(
        job_id="job-dlq",
        space_id="sp",
        source_type="upload",
        source_id="s1",
        spool_path=str(spool_1),
    )

    class _TransientFailPipeline:
        async def ingest(self, _req: IngestDocumentRequest) -> IngestResult:
            raise TimeoutError("qdrant timeout")

    q = _Queue()
    s = _Store()
    for attempt in range(1, 6):
        await _process_queued_message(
            message_id="msg-dlq",
            payload=payload_1,
            pipeline=cast(Any, _TransientFailPipeline()),
            store=cast(Any, s),
            queue=cast(Any, q),
            semaphore=asyncio.Semaphore(1),
        )
        if attempt < 5:
            assert q.acked == []
            assert spool_1.exists() is True
        else:
            assert q.acked == ["msg-dlq"]
            assert spool_1.exists() is False
            assert s.records["job-dlq"].status == "failed"

    # Unexpected TypeError (e.g. parser bug) marks job failed instead of stranding in "running"
    spool_2 = tmp_path / "unexpected.bin"
    spool_2.write_bytes(b"pdf")
    payload_2 = QueuedIngestionPayload(
        job_id="job-type-err",
        space_id="sp",
        source_type="upload",
        source_id="s2",
        spool_path=str(spool_2),
    )

    class _UnexpectedBugPipeline:
        async def ingest(self, _req: IngestDocumentRequest) -> IngestResult:
            raise TypeError("unexpected parser crash")

    q2 = _Queue()
    s2 = _Store()
    await _process_queued_message(
        message_id="msg-bug",
        payload=payload_2,
        pipeline=cast(Any, _UnexpectedBugPipeline()),
        store=cast(Any, s2),
        queue=cast(Any, q2),
        semaphore=asyncio.Semaphore(1),
    )
    assert q2.acked == ["msg-bug"]
    assert spool_2.exists() is False
    assert s2.records["job-type-err"].status == "failed"
    assert isinstance(psycopg.OperationalError("db down"), psycopg.Error)


@pytest.mark.asyncio
async def test_redis_stream_close_retries_once_and_drains_over_100_tail_events() -> None:
    class _FlakyCloseRedis:
        def __init__(self) -> None:
            self.eval_calls = 0
            self.stream: list[tuple[str, dict[str, str]]] = []
            self.meta: str | None = None

        async def delete(self, *_keys: str) -> int:
            self.stream.clear()
            return 1

        async def set(self, _key: str, value: str, *, ex: int | None = None) -> bool:
            del ex
            self.meta = value
            return True

        async def get(self, _key: str) -> str | None:
            return self.meta

        async def eval(self, script: str, _numkeys: int, *args: Any) -> Any:
            if "INCR" in script:
                seq = len(self.stream) + 1
                run_id_json, ev_type_json, data_json = args[5], args[6], args[7]
                payload = (
                    f'{{"seq":{seq},"run_id":{run_id_json},'
                    f'"type":{ev_type_json},"data":{data_json}}}'
                )
                self.stream.append((f"{seq}-0", {"seq": str(seq), "payload": payload}))
                self.meta = f'{{"run_id":{run_id_json},"status":"running","last_seq":{seq}}}'
                return seq
            self.eval_calls += 1
            if self.eval_calls == 1:
                raise RedisError("transient close error")
            run_id_json, status_json = args[5], args[6]
            self.meta = (
                f'{{"run_id":{run_id_json},"status":{status_json},"last_seq":{len(self.stream)}}}'
            )
            return 1

        async def xrange(self, *_args: Any) -> list[tuple[str, dict[str, str]]]:
            return []

        async def xread(
            self,
            streams: dict[str, str],
            *,
            count: int = 100,
            block: int | None = None,
        ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
            del block
            ((key, last_id),) = streams.items()
            last_seq = int(last_id.split("-")[0])
            batch = [e for e in self.stream if int(e[0].split("-")[0]) > last_seq][:count]
            return [(key, batch)] if batch else []

    fake_redis = _FlakyCloseRedis()
    hub = RedisStreamHub(fake_redis, ttl_seconds=60, block_ms=50)
    await hub.start_run("sp", "ch", "r1")
    for idx in range(135):
        await hub.publish("sp", "ch", "r1", "text.delta", {"delta": str(idx)})
    await hub.close("sp", "ch", "r1", status="completed")
    assert fake_redis.eval_calls == 2

    received = [env.seq async for env in hub.subscribe("sp", "ch", after_seq=0)]
    assert len(received) == 135
    assert received[-1] == 135


def test_handoff_bounds_and_sanitize_error_message_and_reserved_node_names() -> None:
    assert "direct_tool_executor" in RESERVED_NODE_NAMES
    sanitized = sanitize_error_message("Failure {'detail': '<script>'} " + ("x" * 200))
    assert len(sanitized) <= 150
    assert "{" not in sanitized and "<" not in sanitized

    huge_output = AgentResult(
        agent="rag_agent",
        content=("HEAD_FACT " * 80) + ("MIDDLE " * 500) + ("TAIL_FACT " * 40),
        citations=(CitationItem(source_id="doc-1", title="Flux Paper", page=7),),
        artifacts={
            "page_id": "pg-7",
            "unresolved_questions": ["Which section? " * 40],
        },
    )
    full = build_structured_handoff([huge_output], max_chars=1200, include_prose=True)
    assert len(full) <= 1200
    assert "[Verified Entities]" in full
    assert "source_id=doc-1" in full
    assert "HEAD_FACT" in full and "TAIL_FACT" in full

    compact = build_structured_handoff([huge_output], include_prose=False)
    assert "[Verified Entities]" in compact
    assert "HEAD_FACT" not in compact


@pytest.mark.asyncio
async def test_enter_infra_shares_single_postgres_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    import langgraph.checkpoint.postgres.aio
    import langgraph.store.postgres.aio

    pools_created: list[Any] = []

    class _FakePool:
        def __class_getitem__(cls, _item: Any) -> type[Self]:
            return cls

        def __init__(self, **_kwargs: Any) -> None:
            pools_created.append(self)

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

    class _FakeSaver:
        def __init__(self, conn: Any, *, serde: Any = None) -> None:
            self.conn = conn
            self.serde = serde

        async def setup(self) -> None:
            return None

    class _FakeStore:
        def __init__(self, conn: Any) -> None:
            self.conn = conn

        async def setup(self) -> None:
            return None

    monkeypatch.setattr("psycopg_pool.AsyncConnectionPool", _FakePool)
    monkeypatch.setattr(langgraph.checkpoint.postgres.aio, "AsyncPostgresSaver", _FakeSaver)
    monkeypatch.setattr(langgraph.store.postgres.aio, "AsyncPostgresStore", _FakeStore)

    settings = Settings(
        server=ServerConfig(app_env=AppEnvironment.TEST, internal_api_key=SecretStr("k")),
        llm=LLMConfig(api_key=SecretStr("sk-1")),
        embedding=EmbeddingConfig(dimensions=64, collection_name="test_pool"),
        database=DatabaseConfig(
            postgres=PostgresConfig(database_url=SecretStr("postgresql://u:p@localhost:5432/flux")),
            redis=RedisConfig(redis_url=SecretStr("")),
            qdrant=QdrantConfig(qdrant_url=""),
        ),
    )
    async with AsyncExitStack() as stack:
        infra = await enter_infra(stack, settings)
        assert len(pools_created) == 1
        assert getattr(infra.checkpointer, "conn", None) is pools_created[0]
        assert getattr(infra.memory_store, "conn", None) is pools_created[0]
