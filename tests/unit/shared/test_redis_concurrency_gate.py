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
        self._counts: dict[str, int] = {}

    async def eval(self, script: str, numkeys: int, *args: Any) -> Any:
        del numkeys
        if self._fail:
            raise OSError("redis connection refused")
        gkey, skey = str(args[0]), str(args[1])
        if "INCR" in script:
            max_g, max_s = int(args[2]), int(args[3])
            cur_g = self._counts.get(gkey, 0)
            if cur_g >= max_g:
                return [0, 1, cur_g]
            cur_s = self._counts.get(skey, 0)
            if cur_s >= max_s:
                return [0, 2, cur_s]
            self._counts[gkey] = cur_g + 1
            self._counts[skey] = cur_s + 1
            return [1, self._counts[gkey], self._counts[skey]]
        self._counts[gkey] = max(0, self._counts.get(gkey, 0) - 1)
        self._counts[skey] = max(0, self._counts.get(skey, 0) - 1)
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
