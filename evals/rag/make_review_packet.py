"""Create a blinded double-review packet from a generation evaluation report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def build_packet(report: dict[str, Any]) -> list[dict[str, Any]]:
    packet: list[dict[str, Any]] = []
    for row in report.get("per_query", []):
        if "answer" not in row:
            continue
        question_id = str(row.get("question_id", ""))
        blind_id = hashlib.sha256(question_id.encode("utf-8")).hexdigest()[:12]
        packet.append(
            {
                "blind_id": blind_id,
                "question": row.get("question", ""),
                "answer": row.get("answer", ""),
                "citations": row.get("citations", []),
                "gold_answerable": row.get("answerable"),
                "review": {
                    "answer_correctness": None,
                    "answer_completeness": None,
                    "citation_entailment": None,
                    "citation_completeness": None,
                    "abstention_appropriate": None,
                    "notes": "",
                },
            }
        )
    return packet


def main() -> None:
    parser = argparse.ArgumentParser(description="Build blinded RAG human-review packet")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    packet = build_packet(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in packet) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "items": len(packet)}, indent=2))


if __name__ == "__main__":
    main()
