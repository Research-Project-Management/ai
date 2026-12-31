"""Unit tests for API thread-lease conflict handling, dispatch rollback, and worker crash safety."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
from redis.exceptions import RedisError

from ai.agents.rag.capabilities.ingestion.queue import QueuedIngestionPayload
from ai.api.domains.conversation import threads
from ai.api.kernel.admission.dependencies import (
    get_checkpointer,
    get_container,
    get_mutation_journal,
)
from ai.api.kernel.admission.security import (
    verify_internal_key,
)
from ai.api.kernel.lifecycle.execution import start_background_run
from ai.composition.bootstrap import AppContainer
from ai.observability.metrics import ToolExecutionMetrics
from ai.orchestrator.graph import build_root_graph
from ai.orchestrator.runtime import PreparedRun
from ai.shared.config.database import (
    DatabaseConfig,
    PostgresConfig,
    QdrantConfig,
    RedisConfig,
)
from ai.shared.config.llm import LLMConfig
from ai.shared.config.rag import IngestionConfig
from ai.shared.config.server import AppEnvironment, ServerConfig
from ai.shared.config.settings import Settings
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.identity.space import SpaceContext
from ai.shared.contracts.knowledge_ports import (
    IngestDocumentRequest,
    IngestionJobRecord,
    IngestResult,
)
from ai.shared.contracts.model_binding import ResolvedModelBinding
from ai.shared.contracts.rate_limit import RateLimitResult
from ai.shared.contracts.run_control import ThreadBusyError
from ai.shared.persistence.lease import MemoryLeaseStore
from ai.shared.persistence.run_control import InMemoryRunCancellationRegistry
from ai.shared.persistence.stream_memory import MemoryStreamHub
from ai.shared.resilience.concurrency import RunConcurrencyGate
from ai.shared.resilience.journal_store import MemoryJournal
from ai.shared.resilience.task_tracker import BackgroundTaskTracker
from ai.shared.resilience.token_budget import InMemoryTokenBudget
from ai.worker import _process_queued_message, _read_ingestion_batch, run_worker


def _make_threads_app(
    *,
    graph: Any,
    saver: MemorySaver,
    thread_leases: Any,
) -> FastAPI:
    app = FastAPI()
    app.include_router(threads.router)
    app.dependency_overrides[verify_internal_key] = lambda: None
    app.dependency_overrides[get_checkpointer] = lambda: saver
    app.dependency_overrides[get_mutation_journal] = MemoryJournal
    fake_container = SimpleNamespace(
        root_graph=graph,
        thread_leases=thread_leases,
        settings=SimpleNamespace(
            server=SimpleNamespace(
                backend_url="http://backend.local",
                internal_api_key=SecretStr("test-key"),
            ),
        ),
        shared_http_client=None,
    )
    app.dependency_overrides[get_container] = lambda: fake_container
    return app


@pytest.mark.asyncio
async def test_delete_and_rewind_thread_return_409_when_thread_busy_and_use_get_container() -> None:
    saver = MemorySaver()
    graph = build_root_graph(
        registry=AgentRegistry(),
        default_llm=RunnableLambda(lambda _m: AIMessage(content="ok")),
        orchestrator_llm=RunnableLambda(
            lambda _m: AIMessage(content='{"mode":"answer","targets":[]}')
        ),
        checkpointer=saver,
    )
    cfg: RunnableConfig = {
        "configurable": {
            "thread_id": "th-busy",
            "space_id": "sp-busy",
            "space_type": "project",
        },
        "metadata": {"space_id": "sp-busy", "space_type": "project"},
    }
    await graph.ainvoke({"messages": [HumanMessage(content="turn 1")]}, config=cfg)
    head = await graph.aget_state({"configurable": {"thread_id": "th-busy"}})
    ckpt_id = str((head.config.get("configurable") or {})["checkpoint_id"])

    leases = MemoryLeaseStore(ttl_seconds=30.0)
    active_lease = await leases.acquire("sp-busy", "th-busy")
    app = _make_threads_app(graph=graph, saver=saver, thread_leases=leases)

    try:
        with TestClient(app) as client:
            del_res = client.delete("/threads/th-busy?space_id=sp-busy")
            assert del_res.status_code == 409

            rw_res = client.post(
                "/threads/th-busy/rewind?space_id=sp-busy",
                json={"checkpoint_id": ckpt_id},
            )
            assert rw_res.status_code == 409
    finally:
        await active_lease.release()

    # Defensive check when a custom lease store returns None
    class _NullLeaseStore:
        async def acquire(self, space_id: str, thread_id: str) -> Any:
            del space_id, thread_id
            return None

    app_null = _make_threads_app(graph=graph, saver=saver, thread_leases=_NullLeaseStore())
    with TestClient(app_null) as client:
        assert client.delete("/threads/th-busy?space_id=sp-busy").status_code == 409

    # After release, delete_thread succeeds via get_container override
    with TestClient(app) as client:
        ok_del = client.delete("/threads/th-busy?space_id=sp-busy")
        assert ok_del.status_code == 200
        assert ok_del.json()["deleted"] is True


@pytest.mark.asyncio
async def test_start_background_run_releases_permit_and_lease_on_clear_failure() -> None:
    gate = RunConcurrencyGate(max_global=2, max_per_space=1)
    leases = MemoryLeaseStore(ttl_seconds=30.0)
    container = cast(
        AppContainer,
        SimpleNamespace(
            concurrency_gate=gate,
            thread_leases=leases,
            agent_registry=SimpleNamespace(names=frozenset()),
            tool_metrics=ToolExecutionMetrics(),
            audit_store=None,
            background_tasks=BackgroundTaskTracker(),
            stream_hub=MemoryStreamHub(),
        ),
    )

    class _FailingCancelRegistry(InMemoryRunCancellationRegistry):
        async def clear(self, space_id: str, thread_id: str) -> None:
            del space_id, thread_id
            raise RuntimeError("redis cancel clear failed")

    prepared = PreparedRun(
        space=SpaceContext(
            space_id="sp-leak", space_type="project", chat_id="ch-leak", trace_id="tr-leak"
        ),
        limit_result=RateLimitResult(allowed=True, limit=10, remaining=9, reset_after_seconds=60),
        run_config={"configurable": {"thread_id": "ch-leak"}},
        llm_override=None,
        graph=cast(Any, SimpleNamespace()),
        graph_input={},
        stateless=False,
        model_binding=ResolvedModelBinding(
            source="platform",
            role="default",
            model="test-model",
            provider="test-provider",
        ),
        budget_scope="sp-leak",
    )

    with pytest.raises(RuntimeError, match="redis cancel clear failed"):
        await start_background_run(
            container=container,
            prepared=prepared,
            cancel_registry=_FailingCancelRegistry(),
            token_budget=InMemoryTokenBudget(),
            mutation_journal=MemoryJournal(),
        )

    assert gate.active_global == 0
    # Lease must also have been released (no ThreadBusyError)
    next_lease = await leases.acquire("sp-leak", "ch-leak")
    await next_lease.release()

    with pytest.raises(ThreadBusyError):
        held = await leases.acquire("sp-leak", "ch-leak")
        try:
            await leases.acquire("sp-leak", "ch-leak")
        finally:
            await held.release()


@pytest.mark.asyncio
async def test_worker_process_message_ack_and_spool_safety(tmp_path: Path) -> None:
    class _FakeJobStore:
        def __init__(self, *, fail_on_failed_save: bool = False) -> None:
            self.records: dict[str, IngestionJobRecord] = {}
            self.fail_on_failed_save = fail_on_failed_save

        async def get(self, job_id: str) -> IngestionJobRecord | None:
            return self.records.get(job_id)

        async def save(self, record: IngestionJobRecord) -> None:
            if self.fail_on_failed_save and record.status == "failed":
                raise RedisError("redis down during fail persist")
            self.records[record.job_id] = record

    class _FakeQueue:
        def __init__(self) -> None:
            self.acked: list[str] = []

        async def ack(self, message_id: str) -> None:
            self.acked.append(message_id)

    def _make_payload(job_id: str, spool_name: str) -> QueuedIngestionPayload:
        p = tmp_path / spool_name
        p.write_bytes(b"sample-bytes")
        return QueuedIngestionPayload(
            job_id=job_id,
            space_id="sp-w",
            source_type="upload",
            source_id=job_id,
            title="Doc",
            filename="doc.md",
            mime_type="text/markdown",
            spool_path=str(p),
        )

    # 1. CancelledError must NOT ack or delete spool file (so XAUTOCLAIM recovers)
    class _CancelPipeline:
        async def ingest(self, request: IngestDocumentRequest) -> IngestResult:
            del request
            raise asyncio.CancelledError()

    q1 = _FakeQueue()
    s1 = _FakeJobStore()
    p1 = _make_payload("job-cancel", "cancel.bin")
    with pytest.raises(asyncio.CancelledError):
        await _process_queued_message(
            message_id="1-0",
            payload=p1,
            pipeline=cast(Any, _CancelPipeline()),
            store=cast(Any, s1),
            queue=cast(Any, q1),
            semaphore=asyncio.Semaphore(1),
        )
    assert q1.acked == []
    assert Path(str(p1.spool_path)).exists() is True

    # 2a. Transient infra error (httpx.ConnectError) leaves message un-ACKed and preserves spool
    class _HttpFailPipeline:
        async def ingest(self, request: IngestDocumentRequest) -> IngestResult:
            del request
            raise httpx.ConnectError("upstream down")

    q2 = _FakeQueue()
    s2 = _FakeJobStore()
    p2 = _make_payload("job-http-err", "http_err.bin")
    await _process_queued_message(
        message_id="2-0",
        payload=p2,
        pipeline=cast(Any, _HttpFailPipeline()),
        store=cast(Any, s2),
        queue=cast(Any, q2),
        semaphore=asyncio.Semaphore(1),
    )
    assert q2.acked == []
    assert Path(str(p2.spool_path)).exists() is True

    # 2b. Permanent input/parse error (ValueError) persists failed, ACKs, and cleans spool
    class _ValueFailPipeline:
        async def ingest(self, request: IngestDocumentRequest) -> IngestResult:
            del request
            raise ValueError("corrupt document")

    q2b = _FakeQueue()
    s2b = _FakeJobStore()
    p2b = _make_payload("job-val-err", "val_err.bin")
    await _process_queued_message(
        message_id="2-1",
        payload=p2b,
        pipeline=cast(Any, _ValueFailPipeline()),
        store=cast(Any, s2b),
        queue=cast(Any, q2b),
        semaphore=asyncio.Semaphore(1),
    )
    assert q2b.acked == ["2-1"]
    assert s2b.records["job-val-err"].status == "failed"
    assert Path(str(p2b.spool_path)).exists() is False

    # 3. If persisting "failed" fails with RedisError, do NOT ack or delete spool
    q3 = _FakeQueue()
    s3 = _FakeJobStore(fail_on_failed_save=True)
    p3 = _make_payload("job-save-err", "save_err.bin")
    with pytest.raises(RedisError):
        await _process_queued_message(
            message_id="3-0",
            payload=p3,
            pipeline=cast(Any, _ValueFailPipeline()),
            store=cast(Any, s3),
            queue=cast(Any, q3),
            semaphore=asyncio.Semaphore(1),
        )
    assert q3.acked == []
    assert Path(str(p3.spool_path)).exists() is True


@pytest.mark.asyncio
async def test_run_worker_gates_read_batch_on_available_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_gates = {
        "j1": asyncio.Event(),
        "j2": asyncio.Event(),
        "j3": asyncio.Event(),
    }
    started = 0
    read_counts: list[int] = []

    class _DummyRedis:
        pass

    class _FakePipeline:
        async def ingest(self, request: IngestDocumentRequest) -> IngestResult:
            nonlocal started
            started += 1
            await job_gates[request.source_id].wait()
            return IngestResult(
                space_id=request.space_id,
                source_type=request.source_type,
                source_id=request.source_id,
                title=request.title,
                pages_parsed=1,
                chunks_indexed=1,
            )

    async def _fake_rag_close() -> None:
        return None

    class _FakeQueue:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self._batches = [
                [
                    (
                        "1-0",
                        QueuedIngestionPayload(
                            job_id="j1", space_id="sp", source_type="upload", source_id="j1"
                        ),
                    ),
                    (
                        "2-0",
                        QueuedIngestionPayload(
                            job_id="j2", space_id="sp", source_type="upload", source_id="j2"
                        ),
                    ),
                ],
                [
                    (
                        "3-0",
                        QueuedIngestionPayload(
                            job_id="j3", space_id="sp", source_type="upload", source_id="j3"
                        ),
                    ),
                ],
            ]

        @property
        def stream_key(self) -> str:
            return "ai:ingest:queue"

        @property
        def group_name(self) -> str:
            return "ai-ingest-workers"

        async def ensure_group(self) -> None:
            return None

        async def reclaim_stale(self, **_kwargs: Any) -> list[Any]:
            return []

        async def read_batch(self, *, consumer_name: str, count: int, block_ms: int) -> list[Any]:
            del consumer_name, block_ms
            read_counts.append(count)
            if self._batches:
                return self._batches.pop(0)
            await asyncio.sleep(0.02)
            return []

        async def ack(self, message_id: str) -> None:
            del message_id

    class _FakeJobStore:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.records: dict[str, IngestionJobRecord] = {}

        async def get(self, job_id: str) -> IngestionJobRecord | None:
            return self.records.get(job_id)

        async def save(self, record: IngestionJobRecord) -> None:
            self.records[record.job_id] = record

    async def _fake_enter_infra(_stack: Any, _cfg: Any) -> Any:
        return SimpleNamespace(
            redis=_DummyRedis(),
            redis_cache=None,
            knowledge_store=object(),
            http=None,
        )

    monkeypatch.setattr("ai.worker.enter_infra", _fake_enter_infra)
    monkeypatch.setattr(
        "ai.worker.build_models",
        lambda _cfg: SimpleNamespace(
            default=None,
            orchestrator=None,
            execution=None,
        ),
    )
    monkeypatch.setattr(
        "ai.worker.build_rag_module",
        lambda **_kwargs: SimpleNamespace(
            ingestion_pipeline=_FakePipeline(),
            aclose=_fake_rag_close,
        ),
    )
    monkeypatch.setattr("ai.worker.RedisIngestionQueue", _FakeQueue)
    monkeypatch.setattr("ai.worker.RedisIngestionJobStore", _FakeJobStore)

    cfg = Settings(
        server=ServerConfig(app_env=AppEnvironment.TEST, internal_api_key=SecretStr("k")),
        llm=LLMConfig(api_keys=SecretStr("sk-test")),
        ingestion=IngestionConfig(max_concurrency=2, max_queue_size=10),
        database=DatabaseConfig(
            postgres=PostgresConfig(database_url=SecretStr("")),
            redis=RedisConfig(redis_url=SecretStr("")),
            qdrant=QdrantConfig(qdrant_url=""),
        ),
    )

    worker_task = asyncio.create_task(run_worker(cfg))
    while started < 2:
        if worker_task.done():
            await worker_task
        await asyncio.sleep(0.01)

    # While 2 jobs are in-flight and max_concurrency=2, read_batch must NOT be called again!
    await asyncio.sleep(0.06)
    assert read_counts == [2]

    # Unblock j1 only: 1 slot frees up, so next read_batch requests exactly count=1
    job_gates["j1"].set()
    while len(read_counts) < 2:
        if worker_task.done():
            await worker_task
        await asyncio.sleep(0.01)
    assert read_counts[1] == 1

    # Unblock remaining jobs and cancel worker loop cleanly
    job_gates["j2"].set()
    job_gates["j3"].set()
    worker_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker_task


@pytest.mark.asyncio
async def test_worker_queue_timeout_is_retried_without_crashing() -> None:
    class _FlakyQueue:
        def __init__(self) -> None:
            self.calls = 0

        async def read_batch(
            self, *, consumer_name: str, count: int, block_ms: int
        ) -> list[tuple[str, QueuedIngestionPayload]]:
            del consumer_name, count, block_ms
            self.calls += 1
            if self.calls == 1:
                raise RedisError("socket timeout")
            return []

    queue = _FlakyQueue()
    assert await _read_ingestion_batch(cast(Any, queue), consumer_name="w", count=1) == []
    assert await _read_ingestion_batch(cast(Any, queue), consumer_name="w", count=1) == []
    assert queue.calls == 2
