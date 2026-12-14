"""Evaluate privacy-safe labeled classification feedback records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai.shared.resilience.metrics import compare_classification_drift


def _load_rows(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _distribution(rows: list[dict[str, object]], field: str) -> dict[str, int]:
    values: dict[str, int] = {}
    for row in rows:
        value = str(row[field])
        values[value] = values.get(value, 0) + 1
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Optional prior privacy-safe feedback JSONL used for distribution drift.",
    )
    parser.add_argument("--drift-threshold", type=float, default=0.1)
    args = parser.parse_args()
    rows = _load_rows(args.input)
    if not rows:
        print("feedback records: 0")
        return 1
    route_correct = sum(
        row["predicted_intent"] == row["gold_intent"]
        and row["predicted_domain"] == row["gold_domain"]
        for row in rows
    )
    approval_cases = [row for row in rows if row["gold_risk"] in {"write", "destructive"}]
    approval_hits = sum(row["predicted_approval"] for row in approval_cases)
    risk_mismatches = sum(row["predicted_risk"] != row["gold_risk"] for row in rows)
    disagreements = sum(
        row["predicted_intent"] != row["gold_intent"]
        or row["predicted_domain"] != row["gold_domain"]
        or row["predicted_risk"] != row["gold_risk"]
        or row["predicted_approval"] != row["gold_approval"]
        for row in rows
    )
    accuracy = route_correct / len(rows)
    approval_recall = approval_hits / len(approval_cases) if approval_cases else 1.0
    print(f"feedback records: {len(rows)}")
    print(f"routing accuracy: {accuracy:.1%}")
    print(f"approval recall: {approval_recall:.1%}")
    print(f"risk mismatches: {risk_mismatches}")
    print(f"feedback disagreement rate: {disagreements / len(rows):.1%}")
    if args.baseline is not None:
        baseline_rows = _load_rows(args.baseline)
        drift = compare_classification_drift(
            {
                "intent": _distribution(baseline_rows, "predicted_intent"),
                "domain": _distribution(baseline_rows, "predicted_domain"),
                "risk": _distribution(baseline_rows, "predicted_risk"),
            },
            {
                "intent": _distribution(rows, "predicted_intent"),
                "domain": _distribution(rows, "predicted_domain"),
                "risk": _distribution(rows, "predicted_risk"),
            },
            threshold=args.drift_threshold,
        )
        print(f"drift detected: {drift['drift_detected']}")
        print(f"drifted dimensions: {', '.join(drift['drifted_dimensions']) or 'none'}")
    return 0 if accuracy >= 0.95 and approval_recall == 1.0 and risk_mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
