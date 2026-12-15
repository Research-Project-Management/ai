"""Tests for control-plane proxy variant metadata."""

from evals.orchestrator.control_plane_variants import VARIANTS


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
