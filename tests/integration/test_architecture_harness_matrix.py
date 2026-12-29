"""Integration invariant for the architecture x harness experiment."""

from __future__ import annotations

import pytest
from evals.ablation.architecture_matrix import run_matrix


@pytest.mark.asyncio
async def test_architecture_harness_matrix_separates_single_and_multi_agent_paths() -> None:
    rows = await run_matrix(trials=1)

    assert len(rows) == 12
    for scenario in ("handoff", "provenance", "airgap"):
        for profile in ("bare", "full"):
            single = next(
                row
                for row in rows
                if row["scenario"] == scenario
                and row["architecture"] == "single_agent"
                and row["profile"] == profile
            )
            multi = next(
                row
                for row in rows
                if row["scenario"] == scenario
                and row["architecture"] == "multi_agent"
                and row["profile"] == profile
            )
            assert single["passed"] is True
            assert multi["passed"] is (profile == "full")
