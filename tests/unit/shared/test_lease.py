"""Unit tests for per-thread mutual-exclusion leases (Memory and Redis adapters)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from ai.shared.contracts.run_control import LeaseUnavailableError, ThreadBusyError
from ai.shared.persistence.lease import MemoryLeaseStore, RedisLeaseStore


@pytest.mark.asyncio
async def test_memory_lease_blocks_concurrent_same_thread_and_isolates_spaces() -> None:
    store = MemoryLeaseStore(ttl_seconds=30)
    lease = await store.acquire("space-a", "chat-1")

    with pytest.raises(ThreadBusyError):
        await store.acquire("space-a", "chat-1")

    # Different thread or different space is unaffected
    other_thread = await store.acquire("space-a", "chat-2")
    other_space = await store.acquire("space-b", "chat-1")
    await other_thread.release()
    await other_space.release()

    # Release is idempotent and unlocks the thread
    await lease.release()
    await lease.release()
    reacquired = await store.acquire("space-a", "chat-1")
    await reacquired.release()


@pytest.mark.asyncio
async def test_memory_lease_releases_on_context_exit_and_protects_newer_owner() -> None:
    store = MemoryLeaseStore(ttl_seconds=1)
    with pytest.raises(RuntimeError, match="boom"):
        async with await store.acquire("s1", "c1"):
            raise RuntimeError("boom")

    # Thread is unlocked after exception
    first = await store.acquire("s1", "c1")
    await asyncio.sleep(1.05)

    # Lease expired -> second owner acquires; stale release from first must not evict second
    second = await store.acquire("s1", "c1")
    await first.release()
    with pytest.raises(ThreadBusyError):
        await store.acquire("s1", "c1")
    await second.release()


class _FakeRedis:
    def __init__(self, *, fail_set: bool = False) -> None:
        self._fail_set = fail_set
        self.data: dict[str, str] = {}
        self.eval_calls: list[tuple[str, int, str, str]] = []

    async def set(self, key: str, value: str, *, nx: bool = False, ex: int | None = None) -> bool:
        del ex
        if self._fail_set:
            raise OSError("redis unavailable")
        if nx and key in self.data:
            return False
        self.data[key] = value
        return True

    async def eval(self, script: str, numkeys: int, key: str, token: str) -> int:
        self.eval_calls.append((script, numkeys, key, token))
        if self.data.get(key) == token:
            del self.data[key]
            return 1
        return 0


@pytest.mark.asyncio
async def test_redis_lease_uses_nx_and_compare_and_delete_and_fails_open() -> None:
    redis: Any = _FakeRedis()
    store = RedisLeaseStore(redis, ttl_seconds=60)

    lease = await store.acquire("space-1", "chat-9")
    with pytest.raises(ThreadBusyError):
        await store.acquire("space-1", "chat-9")

    await lease.release()
    assert len(redis.eval_calls) == 1
    assert "ai:lease:space-1:chat-9" not in redis.data

    # Fail-closed by default when Redis is unreachable; explicit fail_open=True opts into no-op
    broken_redis: Any = _FakeRedis(fail_set=True)
    broken_store = RedisLeaseStore(broken_redis, ttl_seconds=60)
    with pytest.raises(LeaseUnavailableError):
        await broken_store.acquire("space-1", "chat-9")

    fail_open_store = RedisLeaseStore(broken_redis, ttl_seconds=60, fail_open=True)
    fallback = await fail_open_store.acquire("space-1", "chat-9")
    await fallback.release()
