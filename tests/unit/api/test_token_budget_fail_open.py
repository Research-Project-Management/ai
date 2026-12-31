"""Regression coverage for fail-open distributed token admission."""

from __future__ import annotations

from typing import Any, cast

import pytest
from redis.asyncio import Redis

from ai.api.kernel.admission.limits import reserve_space_token_budget
from ai.shared.contracts.run_control import RunUsage
from ai.shared.resilience.token_budget import RedisTokenBudget


@pytest.mark.asyncio
async def test_redis_budget_outage_admits_when_fail_open_status_is_allowed() -> None:
    class _UnavailableRedis:
        async def eval(self, *_args: Any, **_kwargs: Any) -> Any:
            raise TimeoutError("redis unavailable")

    budget = RedisTokenBudget(
        cast(Redis, _UnavailableRedis()),
        max_tokens_per_window=500_000,
        window_seconds=60,
    )

    reservation, quota = await reserve_space_token_budget(
        "health-space",
        budget,
        RunUsage(input_tokens=10, output_tokens=10, total_tokens=20),
    )

    assert reservation is None
    assert quota.allowed is True
