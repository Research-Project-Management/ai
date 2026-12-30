"""Atomic admission reservation tests for token budgets."""

from __future__ import annotations

import pytest

from ai.shared.contracts.run_control import RunUsage
from ai.shared.resilience.token_budget import InMemoryTokenBudget


@pytest.mark.asyncio
async def test_only_one_concurrent_reservation_can_consume_remaining_quota() -> None:
    budget = InMemoryTokenBudget(max_tokens_per_window=10, window_seconds=60)
    estimate = RunUsage(input_tokens=8, total_tokens=8)

    first, first_status = await budget.reserve("space-1", estimate)
    second, second_status = await budget.reserve("space-1", estimate)

    assert first is not None
    assert first_status.allowed is True
    assert second is None
    assert second_status.allowed is False


@pytest.mark.asyncio
async def test_settle_releases_reservation_and_records_actual_usage_once() -> None:
    budget = InMemoryTokenBudget(max_tokens_per_window=100, window_seconds=60)
    reservation, _ = await budget.reserve(
        "space-1", RunUsage(input_tokens=20, output_tokens=20, total_tokens=40)
    )
    assert reservation is not None

    settled = await budget.settle(
        "space-1",
        reservation,
        RunUsage(input_tokens=4, output_tokens=6, total_tokens=10),
    )
    checked = await budget.check("space-1")

    assert settled.reserved_tokens == 0
    assert checked.used_tokens == 10
    assert checked.remaining_tokens == 90
