"""Unit tests for RunStreamHub (Memory/Redis), block-indexed SseTranslator, and BackgroundRunRunner."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from ai.agent_runtime.workflow.events import TOOL_COMPLETED, TOOL_STARTED
from ai.api.kernel.streaming.sse import iter_graph_events
from ai.api.kernel.streaming.translator import SseTranslator
from ai.orchestrator.graph import build_root_graph
from ai.orchestrator.runtime import BackgroundRunRunner, RunSpec
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.stream import StreamEnvelope, StreamUnavailableError
from ai.shared.persistence.lease import MemoryLeaseStore
from ai.shared.persistence.stream_memory import MemoryStreamHub
from ai.shared.persistence.stream_redis import RedisStreamHub


@pytest.mark.asyncio
async def test_memory_stream_hub_replays_after_seq_and_fans_out_live() -> None:
    hub = MemoryStreamHub()
    await hub.start_run("space-1", "chat-1", "run-1")
    await hub.publish("space-1", "chat-1", "run-1", "text.delta", {"delta": "A"})
    await hub.publish("space-1", "chat-1", "run-1", "text.delta", {"delta": "B"})

    seen: list[tuple[int, str, Any]] = []

    async def _consumer() -> None:
        async for env in hub.subscribe("space-1", "chat-1", after_seq=1):
            seen.append((env.seq, env.type, env.data.get("delta")))

    consumer_task = asyncio.create_task(_consumer())
    await asyncio.sleep(0.02)
    await hub.publish("space-1", "chat-1", "run-1", "text.delta", {"delta": "C"})
    await hub.close("space-1", "chat-1", "run-1", status="completed")
    await consumer_task

    assert seen == [(2, "text.delta", "B"), (3, "text.delta", "C")]
    state = await hub.status("space-1", "chat-1")
    assert state is not None
    assert state.status == "completed"
    assert state.last_seq == 3
    # Space isolation
    assert await hub.status("space-2", "chat-1") is None


@pytest.mark.asyncio
async def test_memory_stream_hub_rejects_stale_publish_after_run_replacement() -> None:
    hub = MemoryStreamHub()
    await hub.start_run("space-1", "chat-1", "run-1")
    await hub.start_run("space-1", "chat-1", "run-2")

    with pytest.raises(StreamUnavailableError):
        await hub.publish("space-1", "chat-1", "run-1", "text.delta", {"delta": "stale"})

    state = await hub.status("space-1", "chat-1")
    assert state is not None
    assert state.run_id == "run-2"


@pytest.mark.asyncio
async def test_memory_stream_hub_wakes_subscriber_when_settled_channel_is_evicted() -> None:
    hub = MemoryStreamHub(max_channels=1)
    await hub.start_run("space-1", "chat-1", "run-1")
    await hub.publish("space-1", "chat-1", "run-1", "text.delta", {"delta": "A"})
    await hub.close("space-1", "chat-1", "run-1")

    async def _consume() -> list[StreamEnvelope]:
        return [env async for env in hub.subscribe("space-1", "chat-1", after_seq=1)]

    consumer = asyncio.create_task(_consume())
    await asyncio.sleep(0)
    await hub.start_run("space-1", "chat-2", "run-2")

    assert await asyncio.wait_for(consumer, timeout=0.2) == []


class _FakeRedisStream:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.counters: dict[str, int] = {}
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self._notify = asyncio.Event()

    async def delete(self, *keys: str) -> int:
        for key in keys:
            self.kv.pop(key, None)
            self.counters.pop(key, None)
            self.streams.pop(key, None)
        return len(keys)

    async def set(self, key: str, value: str, *, ex: int | None = None) -> bool:
        del ex
        self.kv[key] = value
        return True

    async def get(self, key: str) -> str | None:
        if key in self.counters:
            return str(self.counters[key])
        return self.kv.get(key)

    async def incr(self, key: str) -> int:
        val = self.counters.get(key, 0) + 1
        self.counters[key] = val
        return val

    async def xadd(
        self,
        key: str,
        fields: dict[str, str],
        *,
        maxlen: int | None = None,
        approximate: bool = True,
    ) -> str:
        del approximate
        bucket = self.streams.setdefault(key, [])
        entry_id = f"{len(bucket) + 1}-0"
        bucket.append((entry_id, dict(fields)))
        if maxlen is not None and len(bucket) > maxlen:
            self.streams[key] = bucket[-maxlen:]
        self._notify.set()
        return entry_id

    async def expire(self, key: str, seconds: int) -> bool:
        del key, seconds
        return True

    async def xrange(
        self,
        key: str,
        min_id: str = "-",
        max_id: str = "+",
        count: int | None = None,
    ) -> list[tuple[str, dict[str, str]]]:
        del min_id, max_id
        entries = list(self.streams.get(key, []))
        return entries[:count] if count is not None else entries

    async def xread(
        self,
        streams: dict[str, str],
        *,
        count: int | None = None,
        block: int | None = None,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
        def _collect() -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
            out: list[tuple[str, list[tuple[str, dict[str, str]]]]] = []
            for key, last_id in streams.items():
                last_seq = int(last_id.split("-")[0]) if "-" in last_id else 0
                entries = [
                    item
                    for item in self.streams.get(key, [])
                    if int(item[0].split("-")[0]) > last_seq
                ]
                if count is not None:
                    entries = entries[:count]
                if entries:
                    out.append((key, entries))
            return out

        ready = _collect()
        if ready or not block:
            return ready
        self._notify.clear()
        try:
            await asyncio.wait_for(self._notify.wait(), timeout=block / 1000.0)
        except TimeoutError:
            # Return empty batch when XREAD BLOCK times out with no new entries.
            return []
        return _collect()


@pytest.mark.asyncio
async def test_redis_stream_hub_replays_live_xread_and_idempotency() -> None:
    redis: Any = _FakeRedisStream()
    hub = RedisStreamHub(redis, ttl_seconds=60, block_ms=50)
    await hub.start_run("s1", "c1", "r1")
    await hub.bind_request_run("s1", "c1", "req-abc", "r1")
    assert await hub.get_request_run("s1", "c1", "req-abc") == "r1"
    assert await hub.get_request_run("s1", "c1", "req-missing") is None

    await hub.publish("s1", "c1", "r1", "text.delta", {"delta": "hello"})
    await hub.publish("s1", "c1", "r1", "text.delta", {"delta": " world"})

    seen: list[tuple[int, str]] = []

    async def _tail() -> None:
        async for env in hub.subscribe("s1", "c1", after_seq=1):
            seen.append((env.seq, str(env.data.get("delta"))))

    task = asyncio.create_task(_tail())
    await asyncio.sleep(0.01)
    await hub.publish("s1", "c1", "r1", "text.delta", {"delta": "!"})
    await hub.close("s1", "c1", "r1", status="completed")
    await task

    assert seen == [(2, " world"), (3, "!")]
    state = await hub.status("s1", "c1")
    assert state is not None
    assert state.status == "completed"
    assert state.last_seq == 3


@pytest.mark.asyncio
async def test_memory_stream_hub_idempotency_mapping() -> None:
    hub = MemoryStreamHub()
    assert await hub.get_request_run("s1", "c1", "idem-1") is None
    await hub.bind_request_run("s1", "c1", "idem-1", "run-99")
    assert await hub.get_request_run("s1", "c1", "idem-1") == "run-99"
    assert await hub.get_request_run("s2", "c1", "idem-1") is None


def test_sse_translator_emits_block_start_end_and_tool_call_id() -> None:
    translator = SseTranslator(specialist_names=frozenset({"editor"}))
    pairs = translator._emit_channel_deltas([("reasoning", "plan"), ("text", "answer")])
    pairs.extend(translator.close_open_block())
    types = [t for t, _ in pairs]
    assert types == [
        "block.start",
        "reasoning.delta",
        "block.end",
        "block.start",
        "text.delta",
        "block.end",
    ]
    assert pairs[0][1] == {"index": 0, "block_type": "reasoning"}
    assert pairs[3][1] == {"index": 1, "block_type": "text"}

    tool_start = translator.translate_pairs(
        {
            "event": "on_custom_event",
            "name": TOOL_STARTED,
            "data": {"tool": "search", "agent": "library", "call_id": "call_123"},
        }
    )
    tool_end = translator.translate_pairs(
        {
            "event": "on_custom_event",
            "name": TOOL_COMPLETED,
            "data": {"tool": "search", "agent": "library", "call_id": "call_123", "status": "ok"},
        }
    )
    assert tool_start[0][1]["call_id"] == "call_123"
    assert tool_end[0][1]["call_id"] == "call_123"


def test_grounding_required_defers_text_until_validator_releases_it() -> None:
    translator = SseTranslator(
        specialist_names=frozenset(),
        grounding_required=True,
        evidence_scope="space",
    )
    streamed = translator.translate_pairs(
        {
            "event": "on_chat_model_stream",
            "name": "synthesize_response",
            "tags": [],
            "metadata": {"langgraph_node": "synthesize_response"},
            "data": {"chunk": AIMessage(content="unsupported early text")},
        }
    )
    assert not any(event_type == "text.delta" for event_type, _ in streamed)

    translator.observed_route = "rag_agent"
    translator.observed_citations = [{"source_id": "paper-1"}]
    released = translator.translate_pairs(
        {
            "event": "on_chain_end",
            "name": "validator",
            "metadata": {"langgraph_node": "validator"},
            "data": {
                "output": {
                    "final_response": "released answer",
                    "citations": [{"source_id": "paper-1"}],
                }
            },
        }
    )
    assert any(
        event_type == "text.delta" and payload["delta"] == "released answer"
        for event_type, payload in released
    )


@pytest.mark.asyncio
async def test_background_run_runner_streams_to_hub_and_releases_lease() -> None:
    class _DirectLLM:
        async def ainvoke(self, messages: list[BaseMessage], config: Any = None) -> AIMessage:
            del messages, config
            return AIMessage(content="detached reply")

    graph = build_root_graph(
        registry=AgentRegistry(), default_llm=_DirectLLM(), checkpointer=MemorySaver()
    )
    hub = MemoryStreamHub()
    leases = MemoryLeaseStore(ttl_seconds=30)
    runner = BackgroundRunRunner(iter_graph_events)

    lease = await leases.acquire("space-1", "chat-detached")
    spec = RunSpec(
        graph=graph,
        graph_input={"messages": [HumanMessage(content="hi")], "intent_hint": "answer"},
        run_config={
            "configurable": {
                "thread_id": "chat-detached",
                "space_id": "space-1",
                "space_type": "personal",
            }
        },
        specialist_names=frozenset(),
        trace_id="trace-detached",
        space_id="space-1",
        chat_id="chat-detached",
        lease=lease,
    )
    run_id = await runner.start(hub=hub, spec=spec)

    events = [env async for env in hub.subscribe("space-1", "chat-detached", after_seq=0)]
    event_types = [e.type for e in events]
    assert events[0].run_id == run_id
    assert "run.started" in event_types
    assert "run.finished" in event_types
    assert [e.seq for e in events] == list(range(1, len(events) + 1))

    # Lease must be released automatically after run finishes
    reacquired = await leases.acquire("space-1", "chat-detached")
    await reacquired.release()


@pytest.mark.asyncio
async def test_redis_stream_hub_close_lua_enforces_run_ownership() -> None:
    import json

    class _LuaCloseRedis(_FakeRedisStream):
        async def eval(self, script: str, numkeys: int, *args: Any) -> Any:
            del numkeys
            if "cjson.decode" in script:
                meta_key, _stream_key, seq_key = str(args[0]), str(args[1]), str(args[2])
                run_id = str(args[4])
                status_val = json.loads(str(args[6]))
                raw_meta = self.kv.get(meta_key)
                if not raw_meta:
                    return 0
                parsed = json.loads(raw_meta)
                if parsed.get("run_id") != run_id:
                    return 0
                last_seq = int(self.counters.get(seq_key, 0))
                self.kv[meta_key] = json.dumps(
                    {"run_id": run_id, "status": status_val, "last_seq": last_seq},
                    separators=(",", ":"),
                )
                return 1
            # _PUBLISH_LUA path
            seq_key, stream_key, meta_key = str(args[0]), str(args[1]), str(args[2])
            seq = await self.incr(seq_key)
            run_id = json.loads(str(args[5]))
            ev_type = json.loads(str(args[6]))
            data = json.loads(str(args[7]))
            env = json.dumps({"seq": seq, "run_id": run_id, "type": ev_type, "data": data})
            await self.xadd(stream_key, {"seq": str(seq), "payload": env})
            self.kv[meta_key] = json.dumps(
                {"run_id": run_id, "status": "running", "last_seq": seq},
                separators=(",", ":"),
            )
            return seq

    redis: Any = _LuaCloseRedis()
    hub = RedisStreamHub(redis, ttl_seconds=60, block_ms=50)
    await hub.start_run("s1", "c1", "run-1")
    await hub.publish("s1", "c1", "run-1", "text.delta", {"delta": "old"})

    # A new run supersedes run-1 before run-1's close executes
    await hub.start_run("s1", "c1", "run-2")
    await hub.close("s1", "c1", "run-1", status="cancelled")

    state = await hub.status("s1", "c1")
    assert state is not None
    assert state.run_id == "run-2"
    assert state.status == "running"

    # Owning run-2 closes cleanly
    await hub.close("s1", "c1", "run-2", status="completed")
    state_done = await hub.status("s1", "c1")
    assert state_done is not None
    assert state_done.run_id == "run-2"
    assert state_done.status == "completed"


@pytest.mark.asyncio
async def test_redis_publish_does_not_fabricate_event_after_store_failure() -> None:
    class _BrokenRedis(_FakeRedisStream):
        async def incr(self, key: str) -> int:
            del key
            raise OSError("redis unavailable")

    hub = RedisStreamHub(_BrokenRedis(), ttl_seconds=60, block_ms=50)
    await hub.start_run("s1", "c1", "r1")

    with pytest.raises(StreamUnavailableError):
        await hub.publish("s1", "c1", "r1", "text.delta", {"delta": "lost"})
