"""Evidence-based release gate for scientific RAG evaluation reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(
    *,
    retrieval: dict[str, Any],
    generation: dict[str, Any],
    min_queries: int = 100,
    min_provider_completion: float = 0.95,
    min_answer_f1: float = 0.50,
    min_citation_overlap: float = 0.70,
    max_unanswerable_false_answer_rate: float = 0.20,
) -> dict[str, Any]:
    failures: list[str] = []
    matched = int(retrieval.get("matched_queries", 0))
    if matched < min_queries:
        failures.append(f"matched retrieval queries {matched} < {min_queries}")
    stats = retrieval.get("metrics", {})
    for metric in ("recall_at_20", "mrr", "ndcg_at_10"):
        ci_low = stats.get(metric, {}).get("delta_ci95_low")
        if ci_low is None or float(ci_low) < 0.0:
            failures.append(f"{metric} delta CI lower bound is not non-negative")

    generation_metrics = generation.get("metrics", {})
    rows = generation.get("per_query", [])
    # Older reports predate the aggregate fields. Derive them from the
    # immutable per-query rows so a stale report cannot be misclassified as
    # zero-completion or silently pass a release gate.
    completed = int(
        generation_metrics.get(
            "completed_queries",
            sum("answer_f1" in row for row in rows),
        )
    )
    total = max(1, len(rows))
    completion_rate = completed / total
    if completion_rate < min_provider_completion:
        failures.append(
            f"provider completion {completion_rate:.3f} < {min_provider_completion:.3f}"
        )
    if float(generation_metrics.get("answer_token_f1", 0.0)) < min_answer_f1:
        failures.append("answer token-F1 below gate")
    if float(generation_metrics.get("citation_evidence_overlap", 0.0)) < min_citation_overlap:
        failures.append("citation evidence overlap below gate")

    answerable = [row for row in rows if row.get("answerable") and "answer_f1" in row]
    unanswerable = [row for row in rows if not row.get("answerable") and "abstained" in row]
    false_answers = sum(not bool(row.get("abstained")) for row in unanswerable)
    false_answer_rate = false_answers / max(1, len(unanswerable))
    if unanswerable and false_answer_rate > max_unanswerable_false_answer_rate:
        failures.append("unanswerable false-answer rate above gate")
    return {
        "status": "PASS" if not failures else "NO-GO",
        "retrieval_queries": matched,
        "generation_completed": completed,
        "provider_completion_rate": round(completion_rate, 6),
        "answerable_evaluated": len(answerable),
        "unanswerable_evaluated": len(unanswerable),
        "unanswerable_false_answer_rate": round(false_answer_rate, 6),
        "failures": failures,
        "thresholds": {
            "min_queries": min_queries,
            "min_provider_completion": min_provider_completion,
            "min_answer_f1": min_answer_f1,
            "min_citation_overlap": min_citation_overlap,
            "max_unanswerable_false_answer_rate": max_unanswerable_false_answer_rate,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate paper-grade scientific RAG release gate")
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(retrieval=_load(args.retrieval), generation=_load(args.generation))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
