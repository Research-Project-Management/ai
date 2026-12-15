"""Run and aggregate seeded offline topology baselines."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from evals.bench.metrics import mean_ci95
from evals.datasets.core import ARCHITECTURE_MODES
from evals.datasets.runner import run_dataset_experiment

DEFAULT_SEEDS = (42, 43, 44)


def aggregate_seed_reports(seed_reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate point estimates across independent deterministic seed runs."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    grouped_seeds: dict[tuple[str, str], list[int]] = defaultdict(list)
    for report in seed_reports:
        seed = int(report["seed"])
        for row in report["reports"]:
            key = (str(row["dataset"]), str(row["architecture"]))
            grouped[key].append(row)
            grouped_seeds[key].append(seed)

    aggregate: list[dict[str, Any]] = []
    for (dataset, architecture), rows in sorted(grouped.items()):
        pass1 = [float(row["pass_at_1"]) for row in rows]
        passk = [float(row["pass_hat_k"]) for row in rows]
        aggregate.append(
            {
                "dataset": dataset,
                "architecture": architecture,
                "seeds": grouped_seeds[(dataset, architecture)],
                "seed_count": len(rows),
                "mean_pass_at_1": round(sum(pass1) / len(pass1), 4),
                "mean_pass_at_1_ci95": mean_ci95(pass1),
                "mean_pass_hat_k": round(sum(passk) / len(passk), 4),
                "mean_pass_hat_k_ci95": mean_ci95(passk),
            }
        )
    return aggregate


async def run(seeds: tuple[int, ...], *, trials: int, k: int) -> dict[str, Any]:
    seed_reports: list[dict[str, Any]] = []
    for seed in seeds:
        reports = await run_dataset_experiment(
            dataset="all",
            architectures=ARCHITECTURE_MODES,
            harness_profile="bare",
            live=False,
            trials=trials,
            k=k,
            seed=seed,
        )
        seed_reports.append(
            {
                "seed": seed,
                "reports": [
                    {
                        "dataset": report.dataset,
                        "architecture": report.architecture,
                        "pass_at_1": report.summary.pass_at_1,
                        "pass_hat_k": report.summary.pass_hat_k,
                        "pass_at_1_ci95": report.summary.pass_at_1_ci95,
                        "pass_hat_k_ci95": report.summary.pass_hat_k_ci95,
                        "total_cases": report.summary.total_cases,
                        "trials_per_case": report.summary.trials_per_case,
                    }
                    for report in reports
                ],
            }
        )
    return {
        "artifact": "orchestrator_multi_seed_topology_baseline",
        "dataset_scope": "stateful_api,scientific_qa",
        "harness_profile": "bare",
        "trials_per_case": trials,
        "k": k,
        "seeds": list(seeds),
        "seed_reports": seed_reports,
        "aggregate": aggregate_seed_reports(seed_reports),
        "limitations": [
            "offline seeded simulation, not live-provider model quality",
            "three seeds are an engineering robustness check, not a publication-grade power analysis",
            "rule-only and LLM-only baselines remain separate pending adapters",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    seeds = tuple(int(value.strip()) for value in args.seeds.split(",") if value.strip())
    if not seeds:
        raise ValueError("at least one seed is required")
    payload = asyncio.run(run(seeds, trials=max(1, args.trials), k=max(1, args.k)))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
