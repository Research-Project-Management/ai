"""Calibrate retrieval/evidence decision thresholds from labelled score rows.

This module deliberately does not import or reuse the current RAG policy.  It
is an offline measurement tool: raw reranker scores and independently labelled
gold evidence are inputs, not assumptions.  A score is never treated as a
probability unless the report contains a fitted/calibrated probability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(report: dict[str, Any], *, hit_k: int, label_mode: str) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for row in report.get("per_query", []):
        scores = row.get("ranked_scores")
        if not isinstance(scores, list) or not scores:
            continue
        ranked = [item.get("paragraph_id") for item in scores[:hit_k] if isinstance(item, dict)]
        gold = set(row.get("gold_paragraph_ids", []))
        hit_count = len(gold.intersection(ranked))
        if label_mode == "full_coverage":
            label = float(bool(gold) and hit_count == len(gold))
        elif label_mode == "answerable":
            label = float(bool(row.get("answerable")) and bool(gold))
        else:
            label = float(hit_count > 0)
        rows.append(
            {
                "score": float(row.get("top_rerank_score", scores[0].get("score", 0.0))),
                "hit": label,
            }
        )
    return rows


def _confusion(rows: list[dict[str, float]], threshold: float) -> dict[str, int]:
    tp = fp = tn = fn = 0
    for row in rows:
        predicted = row["score"] >= threshold
        actual = bool(row["hit"])
        if predicted and actual:
            tp += 1
        elif predicted:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _metrics(rows: list[dict[str, float]], threshold: float) -> dict[str, float | int]:
    cm = _confusion(rows, threshold)
    precision = _safe_div(cm["tp"], cm["tp"] + cm["fp"])
    recall = _safe_div(cm["tp"], cm["tp"] + cm["fn"])
    brier = sum((row["hit"] - float(row["score"] >= threshold)) ** 2 for row in rows) / max(1, len(rows))
    return {
        **cm,
        "coverage": round(_safe_div(cm["tp"] + cm["fp"], len(rows)), 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(_safe_div(2 * precision * recall, precision + recall), 6),
        "brier_decision": round(brier, 6),
    }


def _ece(rows: list[dict[str, float]], *, bins: int = 10) -> float:
    """ECE for raw scores treated only as confidence bins, not probabilities."""
    if not rows:
        return 0.0
    error = 0.0
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        bucket = [row for row in rows if low <= row["score"] < high or (index == bins - 1 and row["score"] == high)]
        if bucket:
            confidence = sum(row["score"] for row in bucket) / len(bucket)
            accuracy = sum(row["hit"] for row in bucket) / len(bucket)
            error += len(bucket) / len(rows) * abs(confidence - accuracy)
    return round(error, 6)


def evaluate(*, report: dict[str, Any], hit_k: int, grid_size: int, label_mode: str) -> dict[str, Any]:
    rows = _rows(report, hit_k=hit_k, label_mode=label_mode)
    if not rows:
        raise ValueError(
            "No raw ranked_scores found. Re-run the production benchmark with score capture; "
            "existing retrieval reports cannot calibrate thresholds."
        )
    scores = [row["score"] for row in rows]
    lower = min(scores)
    upper = max(scores)
    step = (upper - lower) / max(1, grid_size - 1)
    candidates = sorted({lower + index * step for index in range(grid_size)} | set(scores))
    evaluations = [{"threshold": round(t, 8), **_metrics(rows, t)} for t in candidates]
    best_f1 = max(evaluations, key=lambda item: (float(item["f1"]), float(item["precision"])))
    return {
        "status": "MEASURED",
        "label": f"gold evidence {label_mode}@{hit_k}",
        "queries": len(rows),
        "score_range": [round(lower, 8), round(upper, 8)],
        "raw_score_ece": _ece(rows),
        "best_f1_threshold": best_f1,
        "threshold_sweep": evaluations,
        "note": "Threshold candidates are descriptive; no production threshold is selected by this report alone.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure threshold behavior from labelled RAG scores")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hit-k", type=int, default=5)
    parser.add_argument("--grid-size", type=int, default=101)
    parser.add_argument("--label-mode", choices=("hit", "full_coverage", "answerable"), default="hit")
    args = parser.parse_args()
    result = evaluate(
        report=_load(args.report),
        hit_k=max(1, args.hit_k),
        grid_size=max(2, args.grid_size),
        label_mode=args.label_mode,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "threshold_sweep"}, indent=2))


if __name__ == "__main__":
    main()
