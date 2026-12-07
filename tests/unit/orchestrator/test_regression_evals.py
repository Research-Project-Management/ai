"""Pytest gate running the deterministic offline regression eval suite."""

from __future__ import annotations

import pytest
from evals.regression.runner import run_all_evals


@pytest.mark.asyncio
async def test_offline_regression_eval_suite_passes_100_percent() -> None:
    results = await run_all_evals()
    assert len(results) >= 6
    failures = [
        f"{r.suite}/{r.name}: {r.error or 'returned False'}" for r in results if not r.passed
    ]
    assert not failures, "Regression eval failures:\n" + "\n".join(failures)
