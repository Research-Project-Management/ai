"""Evaluate a transparent lexical claim/evidence baseline on calibration cases."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from evals.rag.official_benchmarks import _qasper_paragraphs

TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


def _f1(claim: str, evidence: str) -> float:
    claim_tokens = _tokens(claim)
    evidence_tokens = _tokens(evidence)
    if not claim_tokens or not evidence_tokens:
        return 0.0
    overlap = len(claim_tokens & evidence_tokens)
    precision = overlap / len(evidence_tokens)
    recall = overlap / len(claim_tokens)
    return 2 * precision * recall / max(1e-12, precision + recall)


def _auc(rows: list[tuple[float, int]]) -> float:
    positives = [score for score, label in rows if label]
    negatives = [score for score, label in rows if not label]
    if not positives or not negatives:
        return 0.0
    wins = sum(1.0 if positive > negative else 0.5 if positive == negative else 0.0 for positive in positives for negative in negatives)
    return wins / (len(positives) * len(negatives))


def _best_threshold(rows: list[tuple[float, int]]) -> dict[str, float | int]:
    best: dict[str, float | int] = {"threshold": 0.0, "f1": 0.0}
    for threshold in sorted({score for score, _ in rows}):
        tp = sum(score >= threshold and label for score, label in rows)
        fp = sum(score >= threshold and not label for score, label in rows)
        fn = sum(score < threshold and label for score, label in rows)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        if f1 > float(best["f1"]):
            best = {
                "threshold": round(threshold, 6),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
            }
    return best


def evaluate(cases_path: Path, qasper_path: Path) -> dict[str, Any]:
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    corpus = json.loads(qasper_path.read_text(encoding="utf-8"))
    by_question = {}
    for _paper_id, paper in corpus.items():
        texts = _qasper_paragraphs(paper)
        for question in paper.get("qas", []):
            by_question[str(question.get("question_id"))] = texts
    rows: list[tuple[float, int]] = []
    per_label: dict[str, list[float]] = {}
    for case in payload.get("cases", []):
        texts = by_question.get(str(case.get("question_id")), [])
        evidence = [texts[index] for index in case.get("evidence_ids", []) if isinstance(index, int) and 0 <= index < len(texts)]
        score = max((_f1(str(case.get("claim", "")), text) for text in evidence), default=0.0)
        label = str(case.get("label", "insufficient"))
        per_label.setdefault(label, []).append(score)
        rows.append((score, int(label == "supported")))
    return {
        "rows": len(rows),
        "binary_target": "supported vs partial/insufficient",
        "auc": round(_auc(rows), 6),
        "best_supported_threshold": _best_threshold(rows),
        "mean_score_by_label": {
            label: round(sum(scores) / max(1, len(scores)), 6) for label, scores in per_label.items()
        },
        "note": "Lexical overlap is a transparent baseline, not a semantic entailment verifier.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate lexical claim/evidence overlap baseline")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--qasper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.cases, args.qasper)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
