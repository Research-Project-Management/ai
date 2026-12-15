"""Validate a sufficiency threshold on repeated held-out QASPER splits.

The existing OOF calibrator is useful for screening candidate features, but its
best threshold is selected and reported on the same OOF stream.  This module
adds the missing validation layer: the threshold is selected on an inner split,
then evaluated on an untouched holdout across repeated deterministic seeds.
No result from this script is promoted to runtime automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from evals.rag.fit_sufficiency_calibrator import (
    _features,
    _fit,
    _fold,
    _label,
    _predict,
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _split(rows: list[dict[str, Any]], *, seed: int, holdout_fraction: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ranked = sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{seed}:{row.get('question_id', '')}".encode()
        ).hexdigest(),
    )
    holdout_size = max(1, round(len(ranked) * holdout_fraction))
    return ranked[holdout_size:], ranked[:holdout_size]


def _oof_probabilities(rows: list[dict[str, Any]], *, hit_k: int, folds: int) -> list[tuple[float, float]]:
    values: list[tuple[float, float]] = []
    for fold in range(folds):
        train = [row for row in rows if _fold(row, folds) != fold]
        test = [row for row in rows if _fold(row, folds) == fold]
        if not train or not test or len({_label(row, hit_k) for row in train}) < 2:
            continue
        params, scaler = _fit(
            [_features(row, hit_k) for row in train],
            [_label(row, hit_k) for row in train],
        )
        values.extend(
            (_predict(_features(row, hit_k), params, scaler), _label(row, hit_k))
            for row in test
        )
    return values


def _threshold(values: list[tuple[float, float]]) -> float:
    candidates = sorted({probability for probability, _ in values})
    if not candidates:
        raise ValueError("No threshold candidates")
    best = max(
        candidates,
        key=lambda threshold: _metrics(values, threshold)["f1"],
    )
    return best


def _metrics(values: list[tuple[float, float]], threshold: float) -> dict[str, float | int]:
    tp = sum(probability >= threshold and label == 1.0 for probability, label in values)
    fp = sum(probability >= threshold and label == 0.0 for probability, label in values)
    fn = sum(probability < threshold and label == 1.0 for probability, label in values)
    tn = sum(probability < threshold and label == 0.0 for probability, label in values)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "n": len(values),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "coverage": round((tp + fp) / max(1, len(values)), 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "false_accept_rate": round(fp / max(1, fp + tn), 6),
        "false_abstain_rate": round(fn / max(1, fn + tp), 6),
    }


def _bootstrap_ci(
    values: list[tuple[float, float]],
    *,
    threshold: float,
    seed: int,
    iterations: int,
) -> dict[str, list[float]]:
    if not values:
        return {"precision": [], "recall": [], "f1": [], "false_accept_rate": []}
    samples: dict[str, list[float]] = {"precision": [], "recall": [], "f1": [], "false_accept_rate": []}
    state = seed or 1
    for _ in range(iterations):
        sample: list[tuple[float, float]] = []
        for _ in values:
            state = (1664525 * state + 1013904223) % (2**32)
            sample.append(values[state % len(values)])
        metrics = _metrics(sample, threshold)
        for name in samples:
            samples[name].append(float(metrics[name]))
    return {
        name: [round(sorted(values)[max(0, math.floor(0.025 * len(values)) - 1)], 6), round(sorted(values)[min(len(values) - 1, math.floor(0.975 * len(values)))], 6)]
        for name, values in samples.items()
    }


def evaluate(
    report: dict[str, Any],
    *,
    hit_k: int,
    repeats: int,
    inner_folds: int,
    holdout_fraction: float,
    bootstrap_iterations: int,
) -> dict[str, Any]:
    rows = [row for row in report.get("per_query", []) if row.get("ranked_scores")]
    if len(rows) < 20:
        raise ValueError("At least 20 scored queries are required for repeated holdout validation")
    results: list[dict[str, Any]] = []
    for seed in range(repeats):
        train, holdout = _split(rows, seed=seed, holdout_fraction=holdout_fraction)
        inner = _oof_probabilities(train, hit_k=hit_k, folds=inner_folds)
        if not inner or len({_label(row, hit_k) for row in train}) < 2:
            continue
        selected = _threshold(inner)
        params, scaler = _fit(
            [_features(row, hit_k) for row in train],
            [_label(row, hit_k) for row in train],
        )
        holdout_values = [
            (_predict(_features(row, hit_k), params, scaler), _label(row, hit_k))
            for row in holdout
        ]
        results.append(
            {
                "seed": seed,
                "train_rows": len(train),
                "holdout_rows": len(holdout),
                "selected_threshold": round(selected, 8),
                "holdout": _metrics(holdout_values, selected),
                "holdout_bootstrap_95ci": _bootstrap_ci(
                    holdout_values,
                    threshold=selected,
                    seed=seed + 1,
                    iterations=bootstrap_iterations,
                ),
            }
        )
    if not results:
        raise ValueError("No valid repeated holdout splits")
    thresholds = [float(item["selected_threshold"]) for item in results]
    return {
        "status": "MEASURED_NO_RUNTIME_POLICY",
        "label": f"gold evidence full_coverage@{hit_k}",
        "rows": len(rows),
        "repeats": len(results),
        "holdout_fraction": holdout_fraction,
        "inner_folds": inner_folds,
        "selected_threshold_summary": {
            "min": round(min(thresholds), 8),
            "median": round(sorted(thresholds)[len(thresholds) // 2], 8),
            "max": round(max(thresholds), 8),
        },
        "repeated_holdout": results,
        "note": "A threshold is not promoted without an explicit risk policy and independent human-reviewed validation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate sufficiency threshold on repeated held-out splits")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hit-k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    args = parser.parse_args()
    result = evaluate(
        _load(args.report),
        hit_k=max(1, args.hit_k),
        repeats=max(3, args.repeats),
        inner_folds=max(2, args.inner_folds),
        holdout_fraction=min(0.5, max(0.1, args.holdout_fraction)),
        bootstrap_iterations=max(100, args.bootstrap_iterations),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "repeated_holdout"}, indent=2))


if __name__ == "__main__":
    main()
