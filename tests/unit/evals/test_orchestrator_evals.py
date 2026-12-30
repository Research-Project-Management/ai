"""Unit tests for orchestrator evaluation helpers and reporting."""

from __future__ import annotations

from typing import cast

import pytest
from evals.orchestrator.ablation_coverage import build_ablation_coverage
from evals.orchestrator.baseline_matrix import build_unmeasured_rows
from evals.orchestrator.context_stress import run_stress
from evals.orchestrator.contracts import OrchestratorCase
from evals.orchestrator.control_plane_variants import VARIANTS
from evals.orchestrator.multi_seed_baseline import aggregate_seed_reports
from evals.orchestrator.split_manifest import build_split_manifest


def test_ablation_coverage_does_not_overclaim_coordinator() -> None:
    payload = build_ablation_coverage()
    raw_rows = cast(list[dict[str, object]], payload["rows"])
    rows = {str(row["component"]): row for row in raw_rows}

    assert rows["handoff"]["status"] == "covered"
    assert rows["validator"]["status"] == "covered"
    assert rows["coordinator"]["status"] == "covered"
    assert rows["context"]["status"] == "partial"


def test_unmeasured_baselines_are_explicitly_labeled() -> None:
    rows = build_unmeasured_rows(live_requested=False)
    by_name = {row["baseline"]: row for row in rows}

    assert by_name["rule_only"]["status"] == "not_measured"
    assert by_name["llm_only"]["status"] == "not_measured"
    assert "simulator" in by_name["rule_only"]["reason"]
    assert "provider" in by_name["llm_only"]["reason"]


@pytest.mark.asyncio
async def test_context_stress_preserves_tool_pair_cut_and_reduces_context() -> None:
    report = await run_stress(turns=14)
    raw_rows = cast(list[dict[str, object]], report["rows"])
    rows = {str(row["mode"]): row for row in raw_rows}

    assert rows["enabled"]["summary_present"] is True
    assert rows["enabled"]["safe_tool_pair_cut"] is True
    assert rows["enabled"]["selected_estimated_tokens"] < rows["disabled"]["total_estimated_tokens"]
    assert rows["disabled"]["summary_present"] is False


def test_control_plane_variants_are_explicitly_non_causal() -> None:
    assert {item["component"] for item in VARIANTS} == {"context", "coordinator"}
    assert all(
        item["isolation"]
        in {
            "proxy",
            "topology_comparison",
            "coordinator_policy_ablation",
            "fanout_ablation",
            "replan_ablation",
        }
        for item in VARIANTS
    )
    assert all(str(item["limitation"]).strip() for item in VARIANTS)


def test_aggregate_seed_reports_keeps_seed_uncertainty_separate() -> None:
    payload = aggregate_seed_reports(
        [
            {
                "seed": 1,
                "reports": [
                    {"dataset": "d", "architecture": "a", "pass_at_1": 0.5, "pass_hat_k": 0.4}
                ],
            },
            {
                "seed": 2,
                "reports": [
                    {"dataset": "d", "architecture": "a", "pass_at_1": 1.0, "pass_hat_k": 0.8}
                ],
            },
        ]
    )
    assert payload[0]["seed_count"] == 2
    assert payload[0]["mean_pass_at_1"] == 0.75
    assert payload[0]["mean_pass_hat_k"] == 0.6
    assert payload[0]["mean_pass_at_1_ci95"][0] < 0.75 < payload[0]["mean_pass_at_1_ci95"][1]


def _case(case_id: str, request: str) -> OrchestratorCase:
    return OrchestratorCase(
        case_id=case_id,
        user_request=request,
        expected_intent="research",
        expected_domains=("library",),
        expected_topology="single",
        expected_agents=("library_agent",),
        expected_stages=(("library_agent",),),
    )


def test_split_manifest_keeps_duplicate_requests_in_one_split() -> None:
    payload = build_split_manifest(
        (
            _case("a", "Find papers about RAG"),
            _case("b", "  FIND   PAPERS about rag "),
            _case("c", "Compare two papers"),
            _case("d", "Create a project task"),
        ),
        dataset="test",
        revision="r1",
        seed=7,
    )
    split_for = {
        item["case_id"]: split for split, items in payload["splits"].items() for item in items
    }
    assert split_for["a"] == split_for["b"]
    assert payload["case_count"] == 4
    assert payload["leakage_checks"] == {
        "unique_case_ids": True,
        "disjoint_request_hashes": True,
        "raw_user_text_stored": False,
    }
