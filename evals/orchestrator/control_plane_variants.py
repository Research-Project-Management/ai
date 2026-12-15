"""Measure observable control-plane variants without overstating causal isolation."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from evals.datasets.runner import run_dataset_experiment

VARIANTS: tuple[dict[str, Any], ...] = (
    {
        "component": "context",
        "variant": "full_context_proxy",
        "architecture": "hub_spoke_l4",
        "harness_profile": "full",
        "context_planning_mode": "adaptive",
        "context_compaction_mode": "enabled",
        "coordinator_mode": "validated",
        "fanout_mode": "planned",
        "replan_mode": "enabled",
        "isolation": "proxy",
        "limitation": "Measures the full handoff/provenance context path, not compaction or retrieval selection independently.",
    },
    {
        "component": "context",
        "variant": "without_handoff_proxy",
        "architecture": "hub_spoke_l4",
        "harness_profile": "without_blackboard",
        "context_planning_mode": "default",
        "context_compaction_mode": "disabled",
        "context_selection_mode": "common_only",
        "coordinator_mode": "validated",
        "fanout_mode": "planned",
        "replan_mode": "enabled",
        "isolation": "proxy",
        "limitation": "Common-only selection and disabled compaction form a context projection proxy; they do not replace a long-context stress workload.",
    },
    {
        "component": "coordinator",
        "variant": "hub_spoke",
        "architecture": "hub_spoke_l4",
        "harness_profile": "bare",
        "context_planning_mode": "adaptive",
        "coordinator_mode": "validated",
        "fanout_mode": "planned",
        "replan_mode": "enabled",
        "isolation": "topology_comparison",
        "limitation": "Hub-spoke versus sequential changes coordination topology and may change planner behavior.",
    },
    {
        "component": "coordinator",
        "variant": "hub_spoke_pass_through",
        "architecture": "hub_spoke_l4",
        "harness_profile": "bare",
        "context_planning_mode": "adaptive",
        "coordinator_mode": "pass_through",
        "fanout_mode": "planned",
        "replan_mode": "enabled",
        "isolation": "coordinator_policy_ablation",
        "limitation": "Pass-through skips schema validation but retains the same graph topology; it is an evaluation mode, not a production default.",
    },
    {
        "component": "coordinator",
        "variant": "hub_spoke_single_target",
        "architecture": "hub_spoke_l4",
        "harness_profile": "bare",
        "context_planning_mode": "adaptive",
        "coordinator_mode": "validated",
        "fanout_mode": "single_target",
        "replan_mode": "enabled",
        "isolation": "fanout_ablation",
        "limitation": "Restricts dispatch to one planned target; it does not replace the planner or change specialist behavior.",
    },
    {
        "component": "coordinator",
        "variant": "hub_spoke_no_replan",
        "architecture": "hub_spoke_l4",
        "harness_profile": "bare",
        "context_planning_mode": "adaptive",
        "coordinator_mode": "validated",
        "fanout_mode": "planned",
        "replan_mode": "disabled",
        "isolation": "replan_ablation",
        "limitation": "Disables reactive replan after a round while preserving mandatory remaining-stage routing.",
    },
    {
        "component": "coordinator",
        "variant": "sequential_chain",
        "architecture": "sequential_chain",
        "harness_profile": "bare",
        "context_planning_mode": "adaptive",
        "coordinator_mode": "validated",
        "fanout_mode": "planned",
        "replan_mode": "enabled",
        "isolation": "topology_comparison",
        "limitation": "Sequential versus hub-spoke changes coordination topology and planner behavior.",
    },
)


def _report_row(spec: dict[str, Any], report: Any) -> dict[str, Any]:
    summary = report.summary
    return {
        **spec,
        "dataset": report.dataset,
        "status": "measured",
        "total_cases": summary.total_cases,
        "trials_per_case": summary.trials_per_case,
        "pass_at_1": summary.pass_at_1,
        "pass_at_1_ci95": summary.pass_at_1_ci95,
        "pass_hat_k": summary.pass_hat_k,
        "pass_hat_k_ci95": summary.pass_hat_k_ci95,
        "error_category_counts": summary.error_category_counts,
        "failure_class_counts": summary.failure_class_counts,
        "latency_ms": {
            "p50": summary.p50_latency_ms,
            "p95": summary.p95_latency_ms,
            "max": summary.max_latency_ms,
        },
        "tokens": summary.total_input_tokens + summary.total_output_tokens,
        "total_usd_cost": summary.total_usd_cost,
        "successful_trials": summary.successful_trials,
        "cost_per_successful_task": summary.cost_per_successful_task,
    }


async def run_variants(
    *,
    dataset: str = "all",
    trials: int = 3,
    k: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Run context/coordinator proxies and preserve their isolation metadata."""
    rows: list[dict[str, Any]] = []
    for spec in VARIANTS:
        reports = await run_dataset_experiment(
            dataset=dataset,
            architectures=(spec["architecture"],),
            harness_profile=spec["harness_profile"],
            live=False,
            trials=trials,
            k=k,
            seed=seed,
            context_planning_mode=spec["context_planning_mode"],
            context_compaction_mode=spec.get("context_compaction_mode", "enabled"),
            context_selection_mode=spec.get("context_selection_mode", "scoped"),
            coordinator_mode=spec["coordinator_mode"],
            fanout_mode=spec["fanout_mode"],
            replan_mode=spec["replan_mode"],
        )
        rows.extend(_report_row(spec, report) for report in reports)
    return {
        "artifact": "orchestrator_control_plane_variants",
        "schema": "flux.orchestrator.control_plane_variants.v1",
        "dataset": dataset,
        "seed": seed,
        "trials_per_case": trials,
        "k": k,
        "rows": rows,
        "interpretation": "Coordinator validation, fan-out, and replan policies plus context planning/compaction/selection modes are independently toggleable. Context stress mechanics are measured; production-like long-context distribution remains open.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = asyncio.run(
        run_variants(
            dataset=args.dataset,
            trials=max(1, args.trials),
            k=max(1, args.k),
            seed=args.seed,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
