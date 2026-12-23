"""Unit tests for model-visible RunAuditStore (Memory, Redis, and ContextVar binding)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ai.shared.llm.proxy import _MeteredProxyRunnable
from ai.shared.persistence.audit import MemoryAuditStore, RedisAuditStore
from ai.shared.resilience.audit_context import bind_run_audit, record_current_model_call


@pytest.mark.asyncio
async def test_memory_audit_store_records_per_trace_and_isolates_spaces() -> None:
    store = MemoryAuditStore(max_traces=2, max_calls_per_trace=2)

    with bind_run_audit(store, space_id="space-a", trace_id="trace-1"):
        await record_current_model_call(
            raw_input=[
                SystemMessage(content="You are helpful."),
                HumanMessage(content="Explain compaction"),
            ],
            model="deepseek-v3.2",
            role="default",
            output_text="Compaction summarizes older turns.",
            input_tokens=40,
            output_tokens=15,
            latency_ms=120.5,
            ok=True,
        )

    # Unbound calls are no-ops
    await record_current_model_call(
        raw_input="ignored",
        model="m",
        role="orchestrator",
        output_text="",
        input_tokens=0,
        output_tokens=0,
        latency_ms=1.0,
        ok=True,
    )

    records = await store.list_by_trace("space-a", "trace-1")
    assert len(records) == 1
    assert records[0].model == "deepseek-v3.2"
    assert len(records[0].messages) == 2
    assert records[0].messages[1].content == "Explain compaction"
    assert records[0].output_preview == "Compaction summarizes older turns."

    # Cross-space isolation
    assert await store.list_by_trace("space-b", "trace-1") == []


class _FakeRedisList:
    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail
        self.lists: dict[str, list[str]] = {}

    async def rpush(self, key: str, value: str) -> int:
        if self._fail:
            raise OSError("redis down")
        bucket = self.lists.setdefault(key, [])
        bucket.append(value)
        return len(bucket)

    async def ltrim(self, key: str, start: int, end: int) -> bool:
        bucket = self.lists.get(key, [])
        self.lists[key] = bucket[start : end + 1]
        return True

    async def expire(self, key: str, seconds: int) -> bool:
        del key, seconds
        return True

    async def lrange(self, key: str, start: int, end: int) -> list[str]:
        if self._fail:
            raise OSError("redis down")
        return list(self.lists.get(key, [])[start : end + 1])


@pytest.mark.asyncio
async def test_redis_audit_store_round_trips_and_fails_soft() -> None:
    redis: Any = _FakeRedisList()
    store = RedisAuditStore(redis, ttl_seconds=600)

    with bind_run_audit(store, space_id="s1", trace_id="t1"):
        await record_current_model_call(
            raw_input=[HumanMessage(content="hi")],
            model="gpt-5-mini",
            role="orchestrator",
            output_text='{"mode":"direct"}',
            input_tokens=10,
            output_tokens=5,
            latency_ms=42.0,
            ok=True,
        )

    rows = await store.list_by_trace("s1", "t1")
    assert len(rows) == 1
    assert rows[0].role == "orchestrator"
    assert rows[0].output_preview == '{"mode":"direct"}'

    broken_redis: Any = _FakeRedisList(fail=True)
    broken = RedisAuditStore(broken_redis, ttl_seconds=600)
    with bind_run_audit(broken, space_id="s1", trace_id="t2"):
        await record_current_model_call(
            raw_input="test",
            model="m",
            role="default",
            output_text="",
            input_tokens=0,
            output_tokens=0,
            latency_ms=1.0,
            ok=False,
            error="TimeoutError",
        )
    assert await broken.list_by_trace("s1", "t2") == []


class _FakeStreamTarget:
    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail

    async def astream(
        self, input_val: Any, config: Any = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        del input_val, config, kwargs
        yield AIMessage(
            content="Hello ",
            usage_metadata={"input_tokens": 12, "output_tokens": 2, "total_tokens": 14},
        )
        if self._fail:
            raise RuntimeError("stream interrupted")
        yield AIMessage(
            content="world!",
            usage_metadata={"input_tokens": 0, "output_tokens": 3, "total_tokens": 3},
        )


class _DummyMeteredProxy(_MeteredProxyRunnable):
    def __init__(self, target: Any) -> None:
        super().__init__()
        self._target = target
        self._model = "deepseek-chat"
        self._role = "default"

    def _resolve_target(self) -> Any:
        return self._target

    def _record_metric(
        self,
        *,
        start: float,
        ok: bool,
        response: Any = None,
        in_tokens: int = 0,
        out_tokens: int = 0,
    ) -> None:
        del start, ok, response, in_tokens, out_tokens


@pytest.mark.asyncio
async def test_metered_proxy_astream_records_audit_output_and_errors() -> None:
    store = MemoryAuditStore()
    proxy = _DummyMeteredProxy(_FakeStreamTarget())

    with bind_run_audit(store, space_id="space-s", trace_id="trace-stream"):
        chunks = [c async for c in proxy.astream([HumanMessage(content="greet")])]

    assert "".join(str(c.content) for c in chunks) == "Hello world!"
    records = await store.list_by_trace("space-s", "trace-stream")
    assert len(records) == 1
    assert records[0].ok is True
    assert records[0].output_preview == "Hello world!"
    assert records[0].input_tokens == 12
    assert records[0].output_tokens == 5

    failing_proxy = _DummyMeteredProxy(_FakeStreamTarget(fail=True))
    with (
        bind_run_audit(store, space_id="space-s", trace_id="trace-err"),
        pytest.raises(RuntimeError, match="stream interrupted"),
    ):
        async for _ in failing_proxy.astream([HumanMessage(content="fail")]):
            pass

    err_records = await store.list_by_trace("space-s", "trace-err")
    assert len(err_records) == 1
    assert err_records[0].ok is False
    assert err_records[0].output_preview == "Hello "
    assert "RuntimeError: stream interrupted" in (err_records[0].error or "")
