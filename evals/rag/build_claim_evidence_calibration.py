"""Build claim/evidence calibration cases from QASPER gold annotations.

This produces auditable cases for a verifier without treating an LLM output as
ground truth. Full gold evidence is ``supported``; a strict subset is
``partial``; non-gold retrieved passages and empty context are ``insufficient``.
Conflicting cases are intentionally not fabricated and must be separately
annotated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evals.rag.official_benchmarks import DEFAULT_QASPER, _match_qasper_evidence, _qasper_paragraphs


def _answers(question: dict[str, Any], paragraphs: list[str]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for answer_index, item in enumerate(question.get("answers", [])):
        answer = item.get("answer", {})
        if answer.get("unanswerable", False):
            continue
        evidence_ids: set[int] = set()
        for evidence in (answer.get("evidence", ""), answer.get("highlighted_evidence", "")):
            values = evidence if isinstance(evidence, list) else [evidence]
            for value in values:
                evidence_ids.update(_match_qasper_evidence(str(value), paragraphs))
        if evidence_ids:
            claim_text = str(answer.get("free_form_answer", "")).strip()
            if not claim_text:
                spans = answer.get("extractive_spans") or []
                claim_text = " ".join(str(span) for span in spans).strip()
            if not claim_text and answer.get("yes_no") is not None:
                claim_text = str(answer.get("yes_no"))
            output.append(
                {
                    "claim_id": f"answer-{answer_index}",
                    "claim": claim_text,
                    "gold_evidence_ids": sorted(evidence_ids),
                }
            )
    return output


def build(*, qasper: Path, retrieval_report: Path, max_rows: int) -> list[dict[str, Any]]:
    corpus = json.loads(qasper.read_text(encoding="utf-8"))
    retrieval = json.loads(retrieval_report.read_text(encoding="utf-8"))
    by_question = {str(row.get("question_id")): row for row in retrieval.get("per_query", [])}
    cases: list[dict[str, Any]] = []
    for paper_id, paper in corpus.items():
        paragraphs = _qasper_paragraphs(paper)
        for question in paper.get("qas", []):
            question_id = str(question.get("question_id"))
            retrieval_row = by_question.get(question_id, {})
            ranked = [item.get("paragraph_id") for item in retrieval_row.get("ranked_scores", [])]
            for claim in _answers(question, paragraphs):
                gold = list(claim["gold_evidence_ids"])
                cases.append(
                    {
                        "case_id": f"{question_id}:{claim['claim_id']}:full",
                        "paper_id": paper_id,
                        "question_id": question_id,
                        "claim_id": claim["claim_id"],
                        "claim": claim["claim"],
                        "evidence_ids": gold,
                        "label": "supported",
                        "label_source": "qasper_gold_evidence",
                    }
                )
                if len(gold) > 1:
                    cases.append(
                        {
                            "case_id": f"{question_id}:{claim['claim_id']}:partial",
                            "paper_id": paper_id,
                            "question_id": question_id,
                            "claim_id": claim["claim_id"],
                            "claim": claim["claim"],
                            "evidence_ids": gold[:1],
                            "label": "partial",
                            "label_source": "qasper_gold_evidence_subset",
                        }
                    )
                distractors = [paragraph_id for paragraph_id in ranked if paragraph_id not in set(gold)][:3]
                cases.append(
                    {
                        "case_id": f"{question_id}:{claim['claim_id']}:insufficient",
                        "paper_id": paper_id,
                        "question_id": question_id,
                        "claim_id": claim["claim_id"],
                        "claim": claim["claim"],
                        "evidence_ids": distractors,
                        "label": "insufficient",
                        "label_source": "retrieved_non_gold_evidence",
                    }
                )
                cases.append(
                    {
                        "case_id": f"{question_id}:{claim['claim_id']}:absent",
                        "paper_id": paper_id,
                        "question_id": question_id,
                        "claim_id": claim["claim_id"],
                        "claim": claim["claim"],
                        "evidence_ids": [],
                        "label": "insufficient",
                        "label_source": "empty_evidence_control",
                    }
                )
                if len(cases) >= max_rows:
                    return cases[:max_rows]
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Build claim/evidence calibration cases")
    parser.add_argument("--qasper", type=Path, default=DEFAULT_QASPER)
    parser.add_argument("--retrieval-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=1000)
    args = parser.parse_args()
    cases = build(qasper=args.qasper, retrieval_report=args.retrieval_report, max_rows=max(1, args.max_rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"cases": cases, "rows": len(cases)}, indent=2) + "\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for case in cases:
        counts[case["label"]] = counts.get(case["label"], 0) + 1
    print(json.dumps({"output": str(args.output), "rows": len(cases), "labels": counts}, indent=2))


if __name__ == "__main__":
    main()
