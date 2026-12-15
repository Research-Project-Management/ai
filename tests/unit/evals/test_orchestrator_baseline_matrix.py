"""Tests for explicit orchestrator baseline availability reporting."""

from evals.orchestrator.baseline_matrix import build_unmeasured_rows


def test_unmeasured_baselines_are_explicitly_labeled() -> None:
    rows = build_unmeasured_rows(live_requested=False)
    by_name = {row["baseline"]: row for row in rows}

    assert by_name["rule_only"]["status"] == "not_measured"
    assert by_name["llm_only"]["status"] == "not_measured"
    assert "simulator" in by_name["rule_only"]["reason"]
    assert "provider" in by_name["llm_only"]["reason"]
