"""Unit tests for space-isolated L2 RagResponseCache."""

from __future__ import annotations

from ai.agents.rag.workflow.response_cache import RagResponseCache, build_rag_cache_key
from ai.shared.contracts.agent_spec import AgentOutput


class _FakeRedisKv:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, *, ex: int = 300) -> None:
        del ex
        self.store[key] = value


async def test_rag_response_cache_isolates_spaces_and_skips_abstained() -> None:
    redis = _FakeRedisKv()
    cache = RagResponseCache(redis, ttl_seconds=120)

    k1 = build_rag_cache_key(space_id="sp-a", query="  Tóm tắt   bài này ")
    k2 = build_rag_cache_key(space_id="sp-a", query="tóm tắt bài này")
    k3 = build_rag_cache_key(space_id="sp-b", query="tóm tắt bài này")
    assert k1 == k2
    assert k1 != k3

    abstained = AgentOutput(
        agent="rag_agent",
        content="Không tìm thấy.",
        status="ok",
        artifacts={"abstained": True},
        is_final=True,
    )
    await cache.set(space_id="sp-a", query="q", output=abstained)
    assert await cache.get(space_id="sp-a", query="q") is None

    good = AgentOutput(
        agent="rag_agent",
        content="Kết quả chính xác [1].",
        status="ok",
        artifacts={"abstained": False},
        is_final=True,
    )
    await cache.set(space_id="sp-a", query="Tóm tắt bài này", output=good)
    hit = await cache.get(space_id="sp-a", query="  tóm tắt bài này ")
    assert hit is not None
    assert hit.content == "Kết quả chính xác [1]."
    assert hit.artifacts.get("cache_hit") is True
    assert await cache.get(space_id="sp-b", query="tóm tắt bài này") is None
