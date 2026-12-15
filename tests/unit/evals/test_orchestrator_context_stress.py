"""Tests for long-context lifecycle stress evaluation."""

from typing import cast

import pytest
from evals.orchestrator.context_stress import run_stress


@pytest.mark.asyncio
async def test_context_stress_preserves_tool_pair_cut_and_reduces_context() -> None:
    report = await run_stress(turns=14)
    raw_rows = cast(list[dict[str, object]], report["rows"])
    rows = {str(row["mode"]): row for row in raw_rows}

    assert rows["enabled"]["summary_present"] is True
    assert rows["enabled"]["safe_tool_pair_cut"] is True
    assert rows["enabled"]["selected_estimated_tokens"] < rows["disabled"]["total_estimated_tokens"]
    assert rows["disabled"]["summary_present"] is False
