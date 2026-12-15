"""Tests for control-plane ablation coverage accounting."""

from typing import cast

from evals.orchestrator.ablation_coverage import build_ablation_coverage


def test_ablation_coverage_does_not_overclaim_coordinator() -> None:
    payload = build_ablation_coverage()
    raw_rows = cast(list[dict[str, object]], payload["rows"])
    rows = {str(row["component"]): row for row in raw_rows}

    assert rows["handoff"]["status"] == "covered"
    assert rows["validator"]["status"] == "covered"
    assert rows["coordinator"]["status"] == "covered"
    assert rows["context"]["status"] == "partial"
