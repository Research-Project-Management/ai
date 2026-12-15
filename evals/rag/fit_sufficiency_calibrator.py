"""Fit/evaluate a set-level evidence sufficiency calibrator.

The model uses only score-set geometry and gold evidence labels from an offline
report. It is intentionally independent from the runtime CRAG threshold policy.
Out-of-fold probabilities are reported so training data cannot masquerade as
calibration quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _features(row: dict[str, Any], hit_k: int) -> list[float]:
    scores = [float(item.get("score", 0.0)) for item in row.get("ranked_scores", [])[:hit_k]]
    if not scores:
        return [0.0] * 8
    mean = sum(scores) / len(scores)
    variance = sum((score - mean) ** 2 for score in scores) / len(scores)
    top = scores[0]
    second = scores[1] if len(scores) > 1 else 0.0
    return [
        top,
        second,
        mean,
        max(scores) - min(scores),
        top - mean,
        sum(scores),
        math.sqrt(variance),
        float(len(scores)),
    ]


def _label(row: dict[str, Any], hit_k: int) -> float:
    gold = set(row.get("gold_paragraph_ids", []))
    ranked = [item.get("paragraph_id") for item in row.get("ranked_scores", [])[:hit_k]]
    return float(bool(gold) and gold.issubset(set(ranked)))


def _sigmoid(value: float) -> float:
    value = max(-40.0, min(40.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def _fit(train_x: list[list[float]], train_y: list[float]) -> tuple[list[float], list[float]]:
    width = len(train_x[0])
    means = [sum(row[j] for row in train_x) / len(train_x) for j in range(width)]
    scales = [
        max(1e-9, math.sqrt(sum((row[j] - means[j]) ** 2 for row in train_x) / len(train_x)))
        for j in range(width)
    ]
    x = [[(value - means[j]) / scales[j] for j, value in enumerate(row)] for row in train_x]
    weights = [0.0] * width
    bias = 0.0
    for _ in range(2500):
        grad_w = [0.0] * width
        grad_b = 0.0
        for row, target in zip(x, train_y, strict=True):
            error = _sigmoid(bias + sum(weight * value for weight, value in zip(weights, row, strict=True))) - target
            grad_b += error
            for j, value in enumerate(row):
                grad_w[j] += error * value
        step = 0.04 / len(x)
        bias -= step * grad_b
        for j in range(width):
            weights[j] -= step * (grad_w[j] + 0.05 * weights[j])
    return [bias, *weights], [*means, *scales]


def _predict(row: list[float], params: list[float], scaler: list[float]) -> float:
    width = len(row)
    means = scaler[:width]
    scales = scaler[width:]
    normalized = [(row[j] - means[j]) / scales[j] for j in range(width)]
    return _sigmoid(params[0] + sum(params[j + 1] * normalized[j] for j in range(width)))


def _ece(values: list[tuple[float, float]], bins: int = 10) -> float:
    error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        bucket = [item for item in values if low <= item[0] < high or (index == bins - 1 and item[0] <= high)]
        if bucket:
            error += len(bucket) / len(values) * abs(
                sum(item[0] for item in bucket) / len(bucket) - sum(item[1] for item in bucket) / len(bucket)
            )
    return error


def _fold(row: dict[str, Any], folds: int) -> int:
    digest = hashlib.sha256(str(row.get("question_id", "")).encode()).digest()
    return int.from_bytes(digest[:4], "big") % folds


def evaluate(report: dict[str, Any], *, hit_k: int, folds: int) -> dict[str, Any]:
    rows = [row for row in report.get("per_query", []) if row.get("ranked_scores")]
    if len(rows) < folds or not any(_label(row, hit_k) for row in rows):
        raise ValueError("Insufficient labelled rows for set-level calibration")
    oof: list[tuple[float, float]] = []
    for fold in range(folds):
        train = [row for row in rows if _fold(row, folds) != fold]
        test = [row for row in rows if _fold(row, folds) == fold]
        if not train or not test or len({int(_label(row, hit_k)) for row in train}) < 2:
            continue
        params, scaler = _fit([_features(row, hit_k) for row in train], [_label(row, hit_k) for row in train])
        oof.extend((_predict(_features(row, hit_k), params, scaler), _label(row, hit_k)) for row in test)
    if not oof:
        raise ValueError("Cross-validation produced no valid folds")
    candidates = sorted({value for value, _ in oof})
    sweep = []
    for threshold in candidates:
        tp = sum(prob >= threshold and label == 1.0 for prob, label in oof)
        fp = sum(prob >= threshold and label == 0.0 for prob, label in oof)
        fn = sum(prob < threshold and label == 1.0 for prob, label in oof)
        tn = sum(prob < threshold and label == 0.0 for prob, label in oof)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        sweep.append({
            "threshold": round(threshold, 8),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "coverage": round((tp + fp) / len(oof), 6),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(2 * precision * recall / max(1e-9, precision + recall), 6),
        })
    best = max(sweep, key=lambda item: (item["f1"], item["precision"]))
    brier = sum((prob - label) ** 2 for prob, label in oof) / len(oof)
    return {
        "status": "MEASURED",
        "label": f"gold evidence full_coverage@{hit_k}",
        "rows": len(rows),
        "oof_rows": len(oof),
        "folds": folds,
        "oof_brier": round(brier, 6),
        "oof_ece": round(_ece(oof), 6),
        "best_f1_threshold": best,
        "threshold_sweep": sweep,
        "note": "Out-of-fold diagnostic only; no runtime policy selected.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit a set-level evidence sufficiency calibrator")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hit-k", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    result = evaluate(_load(args.report), hit_k=max(1, args.hit_k), folds=max(2, args.folds))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "threshold_sweep"}, indent=2))


if __name__ == "__main__":
    main()
