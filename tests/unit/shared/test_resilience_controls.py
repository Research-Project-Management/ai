"""Unit tests for graceful SSE drain, corpus-version cache invalidation, and BYOK client cleanup."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda, RunnableWithFallbacks
from pydantic import SecretStr

from ai.agents.rag.cache.service import RagResponseCache
from ai.shared.config.llm import LLMConfig
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.llm.pool_router import (
    ContextAwareChatRunnable,
    _schedule_close_chat_runnable,
)
from ai.shared.persistence.retention import prune_expired_checkpoints
from ai.shared.resilience.logging import JsonLogFormatter, bind_log_context
from ai.shared.resilience.prometheus import render_prometheus_metrics
from ai.shared.resilience.task_tracker import BackgroundTaskTracker


class _InMemoryCacheRedis:
    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self._data.get(key)

    async def set(self, key: str, value: str, *, ex: int = 300) -> bool:
        del ex
        self._data[key] = value
        return True

    async def incr(self, key: str) -> int:
        next_val = int(self._data.get(key, "0")) + 1
        self._data[key] = str(next_val)
        return next_val


async def test_rag_response_cache_invalidates_space_on_corpus_version_bump() -> None:
    redis = _InMemoryCacheRedis()
    cache = RagResponseCache(redis)
    out = AgentResult(
        agent="rag_agent",
        content="Verified answer",
        is_final=True,
        artifacts={"verified": True},
    )

    await cache.set(space_id="sp-1", query="What is Flux?", output=out)
    hit = await cache.get(space_id="sp-1", query="What is Flux?")
    assert hit is not None
    assert hit.artifacts["cache_hit"] is True

    await cache.invalidate_space("sp-1")
    miss = await cache.get(space_id="sp-1", query="What is Flux?")
    assert miss is None


async def test_background_task_tracker_gracefully_drains_before_cancelling() -> None:
    tracker = BackgroundTaskTracker()
    finished = False

    async def _quick_job() -> None:
        nonlocal finished
        await asyncio.sleep(0.02)
        finished = True

    tracker.track(asyncio.create_task(_quick_job()))
    await tracker.shutdown(drain_timeout_seconds=0.5)
    assert finished is True


async def test_schedule_close_chat_runnable_closes_sync_and_async_clients() -> None:
    events: list[str] = []

    class _SyncClient:
        def close(self) -> None:
            events.append("sync_closed")

    class _AsyncClient:
        async def aclose(self) -> None:
            events.append("async_closed")

    class _FakeRunnable:
        root_client: Any = _SyncClient()
        root_async_client: Any = _AsyncClient()

    _schedule_close_chat_runnable(_FakeRunnable())
    await asyncio.sleep(0.01)
    assert events == ["sync_closed", "async_closed"]


def test_json_log_formatter_includes_bound_trace_and_space() -> None:
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="ai.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello %s",
        args=("world",),
        exc_info=None,
    )
    with bind_log_context(trace_id="tr-99", space_id="sp-42"):
        rendered = formatter.format(record)
    parsed = json.loads(rendered)
    assert parsed["msg"] == "hello world"
    assert parsed["trace_id"] == "tr-99"
    assert parsed["space_id"] == "sp-42"
    assert parsed["level"] == "INFO"


def test_prometheus_renders_active_runs_and_worker_pid() -> None:
    text = render_prometheus_metrics(
        tool_metrics={},
        llm_metrics={},
        circuit_breakers={"backend:library": "closed"},
        ingestion_queue={"active_jobs": 1, "max_queue_size": 50},
        active_background_runs=4,
        worker_pid=12345,
    )
    assert "ai_active_background_runs 4" in text
    assert 'ai_worker_process_info{pid="12345"} 1' in text
    assert 'ai_circuit_breaker_state{service="backend:library"} 0' in text


async def test_prune_expired_checkpoints_noop_when_unconfigured() -> None:
    assert await prune_expired_checkpoints("") == 0


async def test_schedule_close_unwraps_fallbacks_and_context_aware_aclose_drains_all() -> None:
    import ai.shared.llm.factory as llm_factory

    assert not hasattr(llm_factory, "_EVICTED_CLOSE_TASKS")

    closed: list[str] = []

    def _make_stub(label: str) -> Any:
        class _SyncClient:
            def close(self) -> None:
                closed.append(f"{label}:sync")

        class _AsyncClient:
            async def aclose(self) -> None:
                await asyncio.sleep(0.01)
                closed.append(f"{label}:async")

        class _Stub(RunnableLambda[Any, Any]):
            root_client: Any = _SyncClient()
            root_async_client: Any = _AsyncClient()

            def __init__(self) -> None:
                super().__init__(lambda x: x)

        return _Stub()

    wrapped = RunnableWithFallbacks(runnable=_make_stub("primary"), fallbacks=[_make_stub("fb1")])
    tasks: set[asyncio.Task[Any]] = set()
    _schedule_close_chat_runnable(wrapped, task_registry=tasks)
    assert len(tasks) == 2
    await asyncio.gather(*list(tasks))
    assert len(closed) == 4
    assert set(closed) == {"primary:sync", "fb1:sync", "primary:async", "fb1:async"}

    closed.clear()
    pool_0 = _make_stub("pool0")
    pool_1 = _make_stub("pool1")
    proxy = ContextAwareChatRunnable(
        pool_0,
        config=LLMConfig(api_key=SecretStr("sk-plat")),
        role="agent",
        platform_pool=(pool_0, pool_1),
    )
    byok_stub = _make_stub("byok0")
    proxy._byok_cache[("k1", "m1", "")] = byok_stub

    await proxy.aclose()
    assert set(closed) == {
        "byok0:sync",
        "byok0:async",
        "pool0:sync",
        "pool0:async",
        "pool1:sync",
        "pool1:async",
    }
    assert proxy._byok_cache == {}
    assert proxy._close_tasks == set()


async def test_context_aware_gateway_enforces_per_call_timeout() -> None:
    async def _slow(_: Any) -> Any:
        await asyncio.sleep(0.2)
        return "late"

    slow = RunnableLambda(_slow)
    proxy = ContextAwareChatRunnable(
        slow,
        config=LLMConfig(api_key=SecretStr("sk-plat"), timeout_seconds=0.01),
        role="orchestrator",
        platform_pool=(slow,),
    )
    try:
        await proxy.ainvoke([])
    except TimeoutError:
        pass
    else:
        raise AssertionError("gateway returned after its configured per-call timeout")


async def test_provider_timeout_reaches_fallback_before_total_deadline() -> None:
    calls: list[str] = []

    async def _primary(_: Any) -> AIMessage:
        calls.append("primary")
        await asyncio.sleep(0.01)
        raise TimeoutError("primary provider timeout")

    async def _fallback(_: Any) -> AIMessage:
        calls.append("fallback")
        return AIMessage(content="fallback answer")

    chain = RunnableWithFallbacks(
        runnable=RunnableLambda(_primary),
        fallbacks=[RunnableLambda(_fallback)],
    )
    proxy = ContextAwareChatRunnable(
        chain,
        config=LLMConfig(
            api_key=SecretStr("sk-plat"),
            attempt_timeout_seconds=0.05,
            timeout_seconds=0.2,
        ),
        role="default",
        platform_pool=(chain,),
    )

    response = await proxy.ainvoke([])

    assert response.content == "fallback answer"
    assert calls == ["primary", "fallback"]
