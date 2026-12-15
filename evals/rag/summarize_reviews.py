"""Validate and summarize a blinded double-review packet.

The tool never fills missing labels and never treats an LLM or a gold dataset
as a human reviewer. It reports agreement only for completed paired labels and
emits disagreements for adjudication.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

REVIEW_FIELDS = (
    "answer_correctness",
    "answer_completeness",
    "citation_entailment",
    "citation_completeness",
    "abstention_appropriate",
)


def _kappa(left: list[str], right: list[str]) -> float | None:
    if not left:
        return None
    labels = sorted(set(left) | set(right))
    total = len(left)
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / total
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(
        (left_counts[label] / total) * (right_counts[label] / total) for label in labels
    )
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return round((observed - expected) / (1.0 - expected), 6)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    disagreements: list[dict[str, Any]] = []
    incomplete = 0
    for field in REVIEW_FIELDS:
        left: list[str] = []
        right: list[str] = []
        for row in rows:
            reviews = row.get("reviews")
            if not isinstance(reviews, dict):
                incomplete += 1
                continue
            reviewer_a = reviews.get("reviewer_a", {})
            reviewer_b = reviews.get("reviewer_b", {})
            value_a = reviewer_a.get(field) if isinstance(reviewer_a, dict) else None
            value_b = reviewer_b.get(field) if isinstance(reviewer_b, dict) else None
            if value_a is None or value_b is None:
                continue
            left.append(str(value_a))
            right.append(str(value_b))
            if str(value_a) != str(value_b):
                disagreements.append(
                    {
                        "blind_id": row.get("blind_id"),
                        "field": field,
                        "reviewer_a": value_a,
                        "reviewer_b": value_b,
                    }
                )
        paired = len(left)
        metrics[field] = {
            "paired": paired,
            "missing_pairs": max(0, len(rows) - paired),
            "exact_agreement": round(
                sum(a == b for a, b in zip(left, right, strict=True)) / max(1, paired), 6
            ),
            "cohen_kappa": _kappa(left, right),
        }
    return {
        "items": len(rows),
        "review_fields": list(REVIEW_FIELDS),
        "complete_paired_items": sum(
            1
            for row in rows
            if isinstance(row.get("reviews"), dict)
            and all(
                isinstance(row["reviews"].get(reviewer), dict)
                and row["reviews"][reviewer].get(field) is not None
                for reviewer in ("reviewer_a", "reviewer_b")
                for field in REVIEW_FIELDS
            )
        ),
        "status": "READY_FOR_ADJUDICATION" if disagreements else "INCOMPLETE" if any(
            metrics[field]["paired"] < len(rows) for field in REVIEW_FIELDS
        ) else "NO_DISAGREEMENTS",
        "metrics": metrics,
        "disagreements": disagreements,
        "schema_incomplete_rows": incomplete,
        "note": "Missing labels are not imputed; disagreements require adjudication.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize blinded RAG double reviews")
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.packet.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "disagreements"}, indent=2))


if __name__ == "__main__":
    main()
