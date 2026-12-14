"""Build a labelled, zero-network score profile for the lexical fallback.

This is an independent reference frame only. It is deliberately not used as a
proxy for the remote production reranker; score profiles are namespaced by
reranker/provider and must not be mixed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from evals.rag.official_benchmarks import DEFAULT_QASPER, _match_qasper_evidence, _qasper_paragraphs

from ai.agents.rag.capabilities.retrieval.reranker import LexicalHybridReranker
from ai.shared.contracts.knowledge import KnowledgeHit


def _gold(question: dict[str, Any], paragraphs: list[str]) -> tuple[bool, set[int]]:
    answers = [a.get("answer", {}) for a in question.get("answers", []) if not a.get("answer", {}).get("unanswerable", False)]
    if not answers:
        return False, set()
    gold: set[int] = set()
    for answer in answers:
        for evidence in (answer.get("evidence", ""), answer.get("highlighted_evidence", "")):
            values = evidence if isinstance(evidence, list) else [evidence]
            for value in values:
                gold.update(_match_qasper_evidence(str(value), paragraphs))
    return True, gold


async def run(path: Path, output: Path, max_papers: int, max_questions: int) -> None:
    corpus = json.loads(path.read_text(encoding="utf-8"))
    reranker = LexicalHybridReranker()
    rows: list[dict[str, Any]] = []
    question_count = 0
    for paper_id in sorted(corpus):
        paper = corpus[paper_id]
        paragraphs = _qasper_paragraphs(paper)
        if not paragraphs:
            continue
        for question in paper.get("qas", []):
            if question_count >= max_questions:
                break
            question_count += 1
            answerable, gold = _gold(question, paragraphs)
            if not answerable or not gold:
                continue
            candidates = [
                KnowledgeHit(
                    source_id=paper_id,
                    source_type="paper",
                    title=str(paper.get("title", "")),
                    content=paragraph,
                    score=0.0,
                    chunk_index=index,
                    metadata={"section": paragraph.split(": ", 1)[0]},
                )
                for index, paragraph in enumerate(paragraphs)
            ]
            ranked = await reranker.rerank(str(question.get("question", "")), candidates, top_k=min(20, len(candidates)))
            ranked_scores = [{"paragraph_id": p.chunk_index, "score": p.rerank_score} for p in ranked]
            rows.append({
                "paper_id": paper_id,
                "question_id": question.get("question_id"),
                "gold_paragraph_ids": sorted(gold),
                "ranked_scores": ranked_scores,
                "top_rerank_score": ranked_scores[0]["score"] if ranked_scores else 0.0,
            })
        if question_count >= max_questions or len({row["paper_id"] for row in rows}) >= max_papers:
            break
    report = {
        "dataset": "qasper",
        "profile": "lexical_fallback_only",
        "queries": len(rows),
        "per_query": rows,
        "warning": "Independent fallback profile; never mix scores with remote reranker calibration.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "queries": len(rows), "profile": report["profile"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qasper", type=Path, default=DEFAULT_QASPER)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-papers", type=int, default=30)
    parser.add_argument("--max-questions", type=int, default=60)
    args = parser.parse_args()
    asyncio.run(run(args.qasper, args.output, max(1, args.max_papers), max(1, args.max_questions)))


if __name__ == "__main__":
    main()
