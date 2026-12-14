"""Unit tests for space-isolated L2 RagResponseCache."""

from __future__ import annotations

from redis.exceptions import ConnectionError as RedisConnectionError

from ai.agents.rag.cache.redis import bump_corpus_version
from ai.agents.rag.cache.service import (
    RagResponseCache,
    build_rag_cache_key,
)
from ai.shared.contracts.agents.result import AgentResult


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

    abstained = AgentResult(
        agent="rag_agent",
        content="Không tìm thấy.",
        status="ok",
        artifacts={"abstained": True},
        is_final=True,
    )
    await cache.set(space_id="sp-a", query="q", output=abstained)
    assert await cache.get(space_id="sp-a", query="q") is None

    good = AgentResult(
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


async def test_rag_response_cache_fails_open_on_redis_error_and_sync_client() -> None:
    class _BrokenRedis:
        async def get(self, key: str) -> str | None:
            del key
            raise RedisConnectionError("redis down")

        async def set(self, key: str, value: str, *, ex: int = 300) -> None:
            del key, value, ex
            raise RedisConnectionError("redis down")

        async def incr(self, key: str) -> int:
            del key
            raise RedisConnectionError("redis down")

    broken = _BrokenRedis()
    cache = RagResponseCache(broken)
    out = AgentResult(
        agent="rag_agent",
        content="Verified answer",
        status="ok",
        artifacts={"verified": True},
        is_final=True,
    )
    await bump_corpus_version(broken, "sp-err")
    await cache.invalidate_space("sp-err")
    await cache.set(space_id="sp-err", query="q", output=out)
    assert await cache.get(space_id="sp-err", query="q") is None

    class _SyncReturningRedis:
        def __init__(self) -> None:
            self.store: dict[str, str] = {}

        def get(self, key: str) -> str | None:
            return self.store.get(key)

        def set(self, key: str, value: str, *, ex: int = 300) -> bool:
            del ex
            self.store[key] = value
            return True

        def incr(self, key: str) -> int:
            nxt = int(self.store.get(key, "0")) + 1
            self.store[key] = str(nxt)
            return nxt

    sync_cache = RagResponseCache(_SyncReturningRedis())
    await sync_cache.set(space_id="sp-sync", query="hello", output=out)
    cached = await sync_cache.get(space_id="sp-sync", query="hello")
    assert cached is not None
    assert cached.artifacts.get("cache_hit") is True
    await sync_cache.invalidate_space("sp-sync")
    assert await sync_cache.get(space_id="sp-sync", query="hello") is None
