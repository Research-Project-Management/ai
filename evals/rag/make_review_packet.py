"""Create a blinded double-review packet from a generation evaluation report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _question_index(qasper_path: Path) -> dict[str, dict[str, Any]]:
    corpus = json.loads(qasper_path.read_text(encoding="utf-8"))
    result: dict[str, dict[str, Any]] = {}
    for paper in corpus.values():
        for question in paper.get("qas", []):
            question_id = str(question.get("question_id", ""))
            if question_id:
                result[question_id] = question
    return result


def _review_form() -> dict[str, Any]:
    return {
        "answer_correctness": None,
        "answer_completeness": None,
        "citation_entailment": None,
        "citation_completeness": None,
        "abstention_appropriate": None,
        "notes": "",
    }


def build_packet(report: dict[str, Any], questions: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    packet: list[dict[str, Any]] = []
    for row in report.get("per_query", []):
        if "answer" not in row:
            continue
        question_id = str(row.get("question_id", ""))
        blind_id = hashlib.sha256(question_id.encode("utf-8")).hexdigest()[:12]
        citations = row.get("citations", [])
        question = questions.get(question_id, {})
        packet.append(
            {
                "blind_id": blind_id,
                "question_id_hash": blind_id,
                "question": question.get("question", ""),
                "answer": row.get("answer", ""),
                "citations": citations,
                "evidence_for_review": [
                    {
                        "citation_index": citation.get("index"),
                        "title": citation.get("title"),
                        "locator": citation.get("locator"),
                        "snippet": citation.get("snippet", ""),
                    }
                    for citation in citations
                    if isinstance(citation, dict)
                ],
                "reviews": {
                    "reviewer_a": _review_form(),
                    "reviewer_b": _review_form(),
                },
            }
        )
    return packet


def main() -> None:
    parser = argparse.ArgumentParser(description="Build blinded RAG human-review packet")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qasper", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    packet = build_packet(report, _question_index(args.qasper))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in packet) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "items": len(packet)}, indent=2))


if __name__ == "__main__":
    main()
