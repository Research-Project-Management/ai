"""Recompute QASPER citation overlap against full cited paragraphs.

This is an offline metric correction for reports produced before the evaluator
used citation locators. It never changes answers or citations.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from evals.rag.official_benchmarks import DEFAULT_QASPER, _qasper_paragraphs

TOKEN_RE = re.compile(r"\w+")


def _tokens(text: str) -> set[str]:
    return {token for token in TOKEN_RE.findall(text.lower()) if len(token) > 1}


def recompute(report: dict[str, Any], qasper_path: Path) -> dict[str, Any]:
    corpus = json.loads(qasper_path.read_text(encoding="utf-8"))
    by_question: dict[str, tuple[list[str], list[str]]] = {}
    for paper in corpus.values():
        paragraphs = _qasper_paragraphs(paper)
        for question in paper.get("qas", []):
            evidence: list[str] = []
            for item in question.get("answers", []):
                answer = item.get("answer", {})
                if answer.get("unanswerable", False):
                    continue
                values = answer.get("evidence", [])
                evidence.extend(values if isinstance(values, list) else [values])
            by_question[str(question.get("question_id"))] = (paragraphs, evidence)

    rows = report.get("per_query", [])
    for row in rows:
        paragraphs, evidence = by_question.get(str(row.get("question_id")), ([], []))
        gold = set().union(*(_tokens(str(item)) for item in evidence)) if evidence else set()
        cited: list[str] = []
        for citation in row.get("citations", []):
            locator = str(citation.get("locator", ""))
            match = re.fullmatch(r"chunk:(\d+)", locator)
            if match and paragraphs:
                index = int(match.group(1))
                if 0 <= index < len(paragraphs):
                    cited.append(paragraphs[index])
                    continue
            cited.append(str(citation.get("snippet", "")))
        cited_tokens = set().union(*(_tokens(item) for item in cited)) if cited else set()
        row["citation_evidence_overlap"] = round(
            len(gold & cited_tokens) / max(1, len(gold)), 6
        )

    answerable = [row for row in rows if row.get("answerable") and "answer_f1" in row]
    metrics = report.setdefault("metrics", {})
    metrics["citation_evidence_overlap"] = round(
        sum(row["citation_evidence_overlap"] for row in answerable) / max(1, len(answerable)),
        6,
    )
    report["citation_metric_definition"] = (
        "Gold evidence token recall against full paragraph text resolved from citation locator; "
        "snippet fallback only when locator cannot be resolved."
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute full-paragraph QASPER citation overlap")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--qasper", type=Path, default=DEFAULT_QASPER)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = recompute(json.loads(args.report.read_text(encoding="utf-8")), args.qasper)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.get("metrics", {}), indent=2))


if __name__ == "__main__":
    main()
