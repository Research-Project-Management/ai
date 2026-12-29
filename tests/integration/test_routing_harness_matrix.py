"""Integration invariant for routing topology x harness experiments."""

from __future__ import annotations

import pytest
from evals.ablation.routing_matrix import run_matrix


@pytest.mark.asyncio
async def test_harness_effect_is_visible_when_routing_requires_handoff() -> None:
    rows = await run_matrix(trials=1)

    assert len(rows) == 8
    for mode in ("direct", "sequential", "parallel", "hybrid"):
        bare = next(row for row in rows if row["mode"] == mode and row["profile"] == "bare")
        full = next(row for row in rows if row["mode"] == mode and row["profile"] == "full")
        assert full["passed"] is True
        assert bare["passed"] is (mode in {"direct", "parallel"})
