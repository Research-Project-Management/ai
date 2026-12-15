"""Coverage map between control-plane components and existing ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

CoverageStatus = Literal["covered", "partial", "not_covered"]


def build_ablation_coverage() -> dict[str, object]:
    """Describe what the current harness matrix can and cannot identify."""
    rows = [
        {
            "component": "context",
            "status": "partial",
            "current_controls": [
                "handoff_blackboard",
                "scope_airgap",
                "context_planning_mode",
                "context_compaction_mode",
                "context_selection_mode",
            ],
            "missing_controls": ["production-like long-context distribution"],
            "evidence": [
                "evals/research/orchestrator_ablation_extended_2026-12-15.json",
                "evals/research/orchestrator_context_lifecycle_stress_2026-12-15.json",
            ],
        },
        {
            "component": "coordinator",
            "status": "covered",
            "current_controls": [
                "coordinator_mode: validated/pass_through",
                "fanout_mode: planned/single_target",
                "replan_mode: enabled/disabled",
            ],
            "missing_controls": [],
            "evidence": ["evals/research/orchestrator_control_plane_variants_2026-12-15.json"],
        },
        {
            "component": "validator",
            "status": "covered",
            "current_controls": ["completion_verifier"],
            "missing_controls": [],
            "evidence": ["evals/research/orchestrator_ablation_extended_2026-12-15.json"],
        },
        {
            "component": "governance",
            "status": "partial",
            "current_controls": ["provenance_gate", "scope_airgap", "execution_governor"],
            "missing_controls": ["side-effect audit completeness", "tenant/project policy matrix"],
            "evidence": ["evals/research/orchestrator_security_campaign_2026-12-15.json"],
        },
        {
            "component": "handoff",
            "status": "covered",
            "current_controls": ["handoff_blackboard"],
            "missing_controls": [],
            "evidence": ["evals/research/orchestrator_ablation_extended_2026-12-15.json"],
        },
    ]
    return {
        "artifact": "orchestrator_ablation_coverage",
        "schema": "flux.orchestrator.ablation_coverage.v1",
        "rows": rows,
        "summary": {
            "covered": sum(row["status"] == "covered" for row in rows),
            "partial": sum(row["status"] == "partial" for row in rows),
            "not_covered": sum(row["status"] == "not_covered" for row in rows),
        },
        "interpretation": "Coordinator policies and context planning/compaction/selection modes are independently toggleable; context stress mechanics are measured, while production-like distribution remains open.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build_ablation_coverage()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
