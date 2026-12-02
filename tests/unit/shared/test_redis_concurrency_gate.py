"""Unit tests for RedisRunConcurrencyGate atomic Lua bulkhead and local fallback."""

from __future__ import annotations

from typing import Any

import pytest

from ai.shared.resilience.concurrency import (
    ConcurrencyLimitError,
    RedisRunConcurrencyGate,
    RunConcurrencyGate,
    build_concurrency_gate,
)


class _FakeRedisEval:
    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail
        self.now: float = 1000.0
        self._zsets: dict[str, dict[str, float]] = {}

    def _prune(self, key: str) -> dict[str, float]:
        zset = self._zsets.setdefault(key, {})
        expired = [m for m, score in zset.items() if score <= self.now]
        for m in expired:
            del zset[m]
        return zset

    async def eval(self, script: str, numkeys: int, *args: Any) -> Any:
        del numkeys
        if self._fail:
            raise OSError("redis connection refused")
        gkey, skey = str(args[0]), str(args[1])
        if "ZADD" in script:
            max_g, max_s, ttl, member = int(args[2]), int(args[3]), int(args[4]), str(args[5])
            gz = self._prune(gkey)
            sz = self._prune(skey)
            if len(gz) >= max_g:
                return [0, 1, len(gz)]
            if len(sz) >= max_s:
                return [0, 2, len(sz)]
            expires_at = self.now + ttl
            gz[member] = expires_at
            sz[member] = expires_at
            return [1, len(gz), len(sz)]
        member = str(args[2])
        self._zsets.get(gkey, {}).pop(member, None)
        self._zsets.get(skey, {}).pop(member, None)
        return 1


async def test_redis_concurrency_gate_enforces_space_and_global_limits() -> None:
    redis = _FakeRedisEval()
    gate = build_concurrency_gate(redis, max_global=3, max_per_space=2)
    assert isinstance(gate, RedisRunConcurrencyGate)

    p1 = await gate.acquire("sp-a")
    p2 = await gate.acquire("sp-a")
    with pytest.raises(ConcurrencyLimitError) as exc_space:
        await gate.acquire("sp-a")
    assert exc_space.value.scope == "space"

    p3 = await gate.acquire("sp-b")
    with pytest.raises(ConcurrencyLimitError) as exc_global:
        await gate.acquire("sp-c")
    assert exc_global.value.scope == "global"

    await p1.release()
    p4 = await gate.acquire("sp-c")
    await p2.release()
    await p3.release()
    await p4.release()


async def test_redis_concurrency_gate_falls_back_locally_on_redis_error() -> None:
    local_gate = build_concurrency_gate(None, max_global=2, max_per_space=1)
    assert isinstance(local_gate, RunConcurrencyGate)

    failing_gate = RedisRunConcurrencyGate(_FakeRedisEval(fail=True), max_global=2, max_per_space=1)
    p1 = await failing_gate.acquire("sp-x")
    with pytest.raises(ConcurrencyLimitError):
        await failing_gate.acquire("sp-x")
    await p1.release()


async def test_redis_concurrency_gate_reaps_expired_crashed_slots() -> None:
    redis = _FakeRedisEval()
    gate = RedisRunConcurrencyGate(redis, max_global=1, max_per_space=1, lease_ttl_seconds=30)

    # Simulate a worker acquiring a slot and crashing without calling release()
    await gate.acquire("sp-crash")
    with pytest.raises(ConcurrencyLimitError):
        await gate.acquire("sp-crash")

    # Advance clock past lease_ttl_seconds; new acquire should reap the leaked slot
    redis.now += 31.0
    permit = await gate.acquire("sp-crash")
    await permit.release()


async def test_redis_concurrency_gate_handles_sync_eval_return() -> None:
    class _SyncEvalRedis:
        def eval(self, script: str, numkeys: int, *args: Any) -> Any:
            del numkeys, args
            if "ZADD" in script:
                return [1, 1, 1]
            return 1

    gate = RedisRunConcurrencyGate(_SyncEvalRedis(), max_global=2, max_per_space=1)
    permit = await gate.acquire("sp-sync")
    await permit.release()
