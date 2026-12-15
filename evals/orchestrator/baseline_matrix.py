"""Explicit baseline matrix for orchestrator evaluation.

The matrix keeps unavailable baselines visible instead of silently relabelling a
deterministic simulator as a rule-only or provider-backed LLM baseline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from evals.datasets.runner import run_dataset_experiment

BASELINE_MODES = ("rule_only", "single_agent", "llm_only", "full_multi_agent")


def _summary_row(mode: str, report: Any, *, execution: str) -> dict[str, Any]:
    summary = report.summary
    status = "measured"
    if summary.error_category_counts:
        status = "measured_with_provider_failures" if (
            set(summary.error_category_counts) <= {"provider_failure", "timeout"}
        ) else "measured_with_failures"
    return {
        "baseline": mode,
        "execution": execution,
        "dataset": report.dataset,
        "architecture": report.architecture,
        "harness_profile": report.harness_profile,
        "status": status,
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
        "limitations": [],
    }


def build_unmeasured_rows(*, live_requested: bool) -> list[dict[str, Any]]:
    """Return explicit gaps in the current adapter set."""
    rows = [
        {
            "baseline": "rule_only",
            "execution": "none",
            "status": "not_measured",
            "reason": "No independent rule-only policy adapter exists; offline policy models are deterministic LLM-shaped simulators.",
            "limitations": ["Do not interpret the offline simulator as a rule-only baseline."],
        },
    ]
    if not live_requested:
        rows.append({
            "baseline": "llm_only",
            "execution": "live_provider" if live_requested else "none",
            "status": "not_measured",
            "reason": "Live single-agent provider quality requires a reachable configured provider.",
            "limitations": ["A provider connection failure is infrastructure evidence, not a quality score."],
        })
    return rows


async def run_matrix(
    *,
    trials: int = 3,
    k: int = 3,
    seed: int = 42,
    live: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Measure supported baselines and retain explicit rows for unsupported ones."""
    reports = await run_dataset_experiment(
        dataset="all",
        architectures=("single_flat", "hub_spoke_l4"),
        harness_profile="bare",
        live=live,
        trials=trials,
        k=k,
        seed=seed,
        limit=limit,
    )
    measured_mode = "llm_only" if live else "single_agent"
    rows = [
        _summary_row(
            measured_mode if report.architecture == "single_flat" else "full_multi_agent",
            report,
            execution="live_provider" if live else "offline_deterministic_simulator",
        )
        for report in reports
    ]
    rows.extend(build_unmeasured_rows(live_requested=live))
    return {
        "artifact": "orchestrator_baseline_matrix",
        "schema": "flux.orchestrator.baseline_matrix.v1",
        "dataset_scope": "stateful_api,scientific_qa",
        "seed": seed,
        "trials_per_case": trials,
        "k": k,
        "rows": rows,
        "limitations": [
            "Offline rows use deterministic policy-model simulators and do not measure provider model quality.",
            "Rule-only requires an independent policy adapter; live LLM-only quality remains unmeasured when all live rows are provider failures.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = asyncio.run(
        run_matrix(
            trials=max(1, args.trials),
            k=max(1, args.k),
            seed=args.seed,
            live=args.live,
            limit=args.limit,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
