"""Paired bootstrap and randomisation tests for matched RAG retrieval reports."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

METRICS = {
    "recall_at_5": "recall_at_5",
    "recall_at_10": "recall_at_10",
    "recall_at_20": "recall_at_20",
    "mrr": "reciprocal_rank",
    "ndcg_at_10": "ndcg_at_10",
}


def _rows(path: Path) -> dict[str, dict[str, Any]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(row.get("question_id")): row
        for row in report.get("per_query", [])
        if row.get("question_id")
    }


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _bootstrap_delta(
    baseline: list[float], variant: list[float], *, seed: int, samples: int
) -> dict[str, float]:
    rng = random.Random(seed)
    deltas: list[float] = []
    size = len(baseline)
    for _ in range(samples):
        indices = [rng.randrange(size) for _ in range(size)]
        deltas.append(_mean([variant[index] - baseline[index] for index in indices]))
    deltas.sort()
    lower = deltas[int(samples * 0.025)]
    upper = deltas[int(samples * 0.975) - 1]
    observed = _mean([variant[index] - baseline[index] for index in range(size)])
    return {
        "baseline_mean": round(_mean(baseline), 6),
        "variant_mean": round(_mean(variant), 6),
        "delta": round(observed, 6),
        "delta_ci95_low": round(lower, 6),
        "delta_ci95_high": round(upper, 6),
    }


def _paired_permutation_pvalue(
    baseline: list[float], variant: list[float], *, seed: int, samples: int
) -> float:
    rng = random.Random(seed)
    deltas = [variant[index] - baseline[index] for index in range(len(baseline))]
    observed = abs(_mean(deltas))
    extreme = 0
    for _ in range(samples):
        signed = [delta if rng.getrandbits(1) else -delta for delta in deltas]
        if abs(_mean(signed)) >= observed:
            extreme += 1
    return round((extreme + 1) / (samples + 1), 6)


def compare(
    baseline_path: Path,
    variant_path: Path,
    *,
    bootstrap_samples: int = 10_000,
    permutation_samples: int = 10_000,
) -> dict[str, Any]:
    baseline = _rows(baseline_path)
    variant = _rows(variant_path)
    matched_ids = sorted(set(baseline) & set(variant))
    if len(matched_ids) < 10:
        raise ValueError(f"Need at least 10 matched questions, got {len(matched_ids)}")

    metrics: dict[str, Any] = {}
    for name, key in METRICS.items():
        baseline_values = [float(baseline[item].get(key, 0.0)) for item in matched_ids]
        variant_values = [float(variant[item].get(key, 0.0)) for item in matched_ids]
        result = _bootstrap_delta(
            baseline_values,
            variant_values,
            seed=20261214,
            samples=bootstrap_samples,
        )
        result["paired_permutation_p"] = _paired_permutation_pvalue(
            baseline_values,
            variant_values,
            seed=20261214,
            samples=permutation_samples,
        )
        metrics[name] = result

    return {
        "baseline": str(baseline_path),
        "variant": str(variant_path),
        "matched_queries": len(matched_ids),
        "bootstrap_samples": bootstrap_samples,
        "permutation_samples": permutation_samples,
        "seed": 20261214,
        "metrics": metrics,
        "interpretation": "Retrieval-only paired comparison; not answer or citation quality.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare matched RAG retrieval reports statistically"
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("variant", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.baseline, args.variant)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
