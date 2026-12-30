"""Seam tests for pipelined RedisTokenBudget round-trip batching."""

from __future__ import annotations

from typing import Any, Self, cast

import pytest
from redis.asyncio import Redis
from redis.exceptions import RedisError

from ai.shared.contracts.run_control import RunUsage
from ai.shared.resilience.token_budget import RedisTokenBudget


class _PipelineFakeRedis:
    """Async Redis fake that supports `pipeline(transaction=False)` and counts RTTs."""

    def __init__(self) -> None:
        self.kv: dict[str, int] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.ttls: dict[str, int] = {}
        self.fail = False
        self.round_trips = 0

    def _guard(self) -> None:
        if self.fail:
            raise RedisError("simulated pipeline outage")

    def pipeline(self, *, transaction: bool = True) -> _FakePipeline:
        return _FakePipeline(self, transaction=transaction)

    async def get(self, key: str) -> str | None:
        self.round_trips += 1
        self._guard()
        val = self.kv.get(key)
        return str(val) if val is not None else None

    async def incrby(self, key: str, amount: int) -> int:
        self.round_trips += 1
        self._guard()
        self.kv[key] = self.kv.get(key, 0) + amount
        return self.kv[key]

    async def expire(self, key: str, seconds: int, *, nx: bool = False) -> bool:
        self.round_trips += 1
        self._guard()
        if nx and key in self.ttls:
            return False
        self.ttls[key] = seconds
        return True

    async def zadd(self, key: str, mapping: dict[str, float]) -> int:
        self.round_trips += 1
        self._guard()
        bucket = self.zsets.setdefault(key, {})
        added = sum(1 for member in mapping if member not in bucket)
        bucket.update(mapping)
        return added

    async def zremrangebyscore(
        self, key: str, min_score: float | str, max_score: float | str
    ) -> int:
        self.round_trips += 1
        self._guard()
        bucket = self.zsets.get(key, {})
        lo = float("-inf") if min_score == "-inf" else float(min_score)
        hi = float("inf") if max_score == "+inf" else float(max_score)
        to_remove = [m for m, score in bucket.items() if lo <= score <= hi]
        for m in to_remove:
            del bucket[m]
        return len(to_remove)

    async def zrange(self, key: str, start: int, end: int) -> list[str]:
        self.round_trips += 1
        self._guard()
        ordered = [
            m for m, _ in sorted(self.zsets.get(key, {}).items(), key=lambda kv: (kv[1], kv[0]))
        ]
        stop = None if end < 0 else end + 1
        return ordered[start:stop]

    async def zrem(self, key: str, *values: str) -> int:
        self.round_trips += 1
        self._guard()
        bucket = self.zsets.get(key, {})
        removed = sum(1 for v in values if v in bucket)
        for v in values:
            bucket.pop(v, None)
        return removed


class _FakePipeline:
    def __init__(self, redis: _PipelineFakeRedis, *, transaction: bool) -> None:
        self._redis = redis
        self.transaction = transaction
        self._ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    def get(self, key: str) -> _FakePipeline:
        self._ops.append(("get", (key,), {}))
        return self

    def incrby(self, key: str, amount: int) -> _FakePipeline:
        self._ops.append(("incrby", (key, amount), {}))
        return self

    def expire(self, key: str, seconds: int, *, nx: bool = False) -> _FakePipeline:
        self._ops.append(("expire", (key, seconds), {"nx": nx}))
        return self

    def zadd(self, key: str, mapping: dict[str, float]) -> _FakePipeline:
        self._ops.append(("zadd", (key, mapping), {}))
        return self

    def zremrangebyscore(
        self, key: str, min_score: float | str, max_score: float | str
    ) -> _FakePipeline:
        self._ops.append(("zremrangebyscore", (key, min_score, max_score), {}))
        return self

    def zrange(self, key: str, start: int, end: int) -> _FakePipeline:
        self._ops.append(("zrange", (key, start, end), {}))
        return self

    async def execute(self) -> list[Any]:
        self._redis.round_trips += 1
        self._redis._guard()
        results: list[Any] = []
        for op, args, kwargs in self._ops:
            if op == "get":
                val = self._redis.kv.get(args[0])
                results.append(str(val) if val is not None else None)
            elif op == "incrby":
                key, amount = args
                self._redis.kv[key] = self._redis.kv.get(key, 0) + amount
                results.append(self._redis.kv[key])
            elif op == "expire":
                key, seconds = args
                nx = bool(kwargs.get("nx", False))
                if nx and key in self._redis.ttls:
                    results.append(False)
                else:
                    self._redis.ttls[key] = seconds
                    results.append(True)
            elif op == "zadd":
                key, mapping = args
                bucket = self._redis.zsets.setdefault(key, {})
                added = sum(1 for m in mapping if m not in bucket)
                bucket.update(mapping)
                results.append(added)
            elif op == "zremrangebyscore":
                key, min_score, max_score = args
                bucket = self._redis.zsets.get(key, {})
                lo = float("-inf") if min_score == "-inf" else float(min_score)
                hi = float("inf") if max_score == "+inf" else float(max_score)
                to_remove = [m for m, score in bucket.items() if lo <= score <= hi]
                for m in to_remove:
                    del bucket[m]
                results.append(len(to_remove))
            elif op == "zrange":
                key, start, end = args
                ordered = [
                    m
                    for m, _ in sorted(
                        self._redis.zsets.get(key, {}).items(), key=lambda kv: (kv[1], kv[0])
                    )
                ]
                stop = None if end < 0 else end + 1
                results.append(ordered[start:stop])
        self._ops.clear()
        return results


async def test_redis_token_budget_batches_record_and_check_into_single_round_trip() -> None:
    fake = _PipelineFakeRedis()
    budget = RedisTokenBudget(
        cast(Redis, fake),
        max_tokens_per_window=1000,
        window_seconds=3600,
        cost_per_1k_input_usd=0.001,
        cost_per_1k_output_usd=0.002,
    )

    # record() should execute all updates in 1 pipeline round-trip (not 5 sequential RTTs)
    fake.round_trips = 0
    r1 = await budget.record(
        "space-p1", RunUsage(input_tokens=400, output_tokens=200, total_tokens=600)
    )
    assert fake.round_trips == 1
    assert r1.allowed is True
    assert r1.used_tokens == 600
    assert r1.remaining_tokens == 400
    assert r1.estimated_cost_usd == pytest.approx(0.0008)
    assert fake.ttls["flux:budget:tokens:space-p1"] == 3600
    assert fake.ttls["flux:budget:cost:space-p1"] == 3600

    # check() should read both tokens and cost in 1 pipeline round-trip (not 2 sequential GETs)
    fake.round_trips = 0
    c1 = await budget.check("space-p1")
    assert fake.round_trips == 1
    assert c1.allowed is True
    assert c1.used_tokens == 600
    assert c1.estimated_cost_usd == pytest.approx(0.0008)

    # Second scope + snapshot() should pipeline per-scope reads instead of 2*N sequential GETs
    await budget.record("space-p2", RunUsage(input_tokens=100, output_tokens=100, total_tokens=200))
    fake.round_trips = 0
    snap = await budget.snapshot()
    assert fake.round_trips == 2  # 1 smembers + 1 pipelined batch of GETs
    assert snap["active_scopes"] == 2
    assert snap["total_tokens"] == 800

    # Outage during pipelined execute fails open
    fake.fail = True
    assert (await budget.check("space-p1")).allowed is True
    assert (
        await budget.record("space-p1", RunUsage(input_tokens=10, output_tokens=5, total_tokens=15))
    ).allowed is True
    assert (await budget.snapshot())["active_scopes"] == 0


async def test_redis_token_budget_enforces_optional_usd_ceiling() -> None:
    fake = _PipelineFakeRedis()
    budget = RedisTokenBudget(
        cast(Redis, fake),
        max_tokens_per_window=10_000,
        max_cost_usd=0.001,
        cost_per_1k_input_usd=0.001,
        cost_per_1k_output_usd=0.002,
    )

    status = await budget.record(
        "space-cost", RunUsage(input_tokens=400, output_tokens=200, total_tokens=600)
    )
    assert status.allowed is True
    assert status.remaining_cost_usd == pytest.approx(0.0002)

    exceeded = await budget.record(
        "space-cost", RunUsage(input_tokens=100, output_tokens=100, total_tokens=200)
    )
    assert exceeded.allowed is False
    assert exceeded.max_cost_usd == pytest.approx(0.001)
    assert exceeded.remaining_cost_usd == pytest.approx(0.0)


async def test_redis_token_budget_requires_atomic_eval_for_reservations() -> None:
    budget = RedisTokenBudget(
        cast(Redis, object()),
        max_tokens_per_window=100,
        window_seconds=60,
    )

    reservation, status = await budget.reserve(
        "space-no-eval", RunUsage(input_tokens=10, output_tokens=5, total_tokens=15)
    )

    assert reservation is None
    assert status.allowed is False
    assert status.remaining_tokens == 0


async def test_redis_token_budget_zset_prunes_expired_and_caps_snapshot_at_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = {"t": 1000.0}
    monkeypatch.setattr("ai.shared.resilience.token_budget.time.time", lambda: now["t"])

    fake = _PipelineFakeRedis()
    budget = RedisTokenBudget(
        cast(Redis, fake),
        max_tokens_per_window=10_000,
        window_seconds=60,
    )
    for i in range(520):
        await budget.record(f"sp-{i}", RunUsage(input_tokens=5, output_tokens=5, total_tokens=10))

    snap = await budget.snapshot()
    assert snap["active_scopes"] == 500
    assert snap["total_tokens"] == 5000

    now["t"] = 1061.0
    expired_snap = await budget.snapshot()
    assert expired_snap["active_scopes"] == 0
    assert fake.zsets["flux:budget:scopes_z"] == {}
