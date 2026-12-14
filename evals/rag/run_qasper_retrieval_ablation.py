"""Controlled sparse/dense/hybrid retrieval ablation on a QASPER slice."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from typing import Any

from evals.rag.run_qasper_hybrid_benchmark import (
    DEFAULT_QASPER,
    SPACE_ID,
    _gold_paragraphs,
    _load_slice,
)

from ai.main import create_app
from ai.shared.config.settings import load_settings
from ai.shared.contracts.knowledge import KnowledgeChunkInput, KnowledgeDocumentInput
from ai.shared.persistence.knowledge_hybrid import build_space_filter, run_hybrid_query
from ai.shared.persistence.sparse_bm25 import compute_sparse_vector

DEFAULT_OUTPUT = Path("evals/rag/results/qasper-retrieval-ablation-30p-60q.json")


async def _search_mode(
    container: Any, *, query: str, source_id: str, mode: str, limit: int
) -> list[Any]:
    store = container.knowledge_store
    await store._ensure_collection()
    dense = await store._embedder.embed_query(query)
    query_filter = build_space_filter(space_id=SPACE_ID, source_ids=(source_id,))
    if mode == "hybrid":
        points = await run_hybrid_query(
            store._qdrant,
            collection_name=store._target,
            dense_query=dense,
            query_text=query,
            query_filter=query_filter,
            limit=limit,
        )
    else:
        if mode == "dense":
            result = await store._qdrant.query_points(
                collection_name=store._target,
                query=dense,
                using="dense",
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        else:
            result = await store._qdrant.query_points(
                collection_name=store._target,
                query=compute_sparse_vector(query, is_query=True),
                using="sparse",
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        points = list(result.points)
    return [
        store._payload_to_hit(point.payload or {}, score=float(point.score)) for point in points
    ]


def _metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        key: round(sum(float(row[key]) for row in rows) / max(1, len(rows)), 6)
        for key in ("recall_at_5", "recall_at_10", "recall_at_20", "mrr", "ndcg_at_10")
    }


async def run(*, path: Path, output: Path, max_papers: int, max_questions: int) -> None:
    papers, questions = _load_slice(path, max_papers=max_papers, max_questions=max_questions)
    app = create_app(settings=load_settings())
    report: dict[str, Any] = {
        "dataset": "qasper",
        "method": "raw_qdrant_retrieval_ablation",
        "papers": len(papers),
        "queries": len(questions),
        "modes": {},
    }
    async with app.router.lifespan_context(app):
        container = app.state.container
        try:
            for item in papers:
                paper = item["paper"]
                chunks = tuple(
                    KnowledgeChunkInput(
                        chunk_index=index,
                        content=paragraph,
                        metadata={"section": paragraph.split(": ", 1)[0]},
                    )
                    for index, paragraph in enumerate(item["paragraphs"])
                )
                await container.knowledge_store.upsert(
                    KnowledgeDocumentInput(
                        space_id=SPACE_ID,
                        source_type="paper",
                        source_id=item["paper_id"],
                        title=str(paper.get("title", "")),
                        chunks=chunks,
                        metadata={"benchmark": "qasper", "split": "dev"},
                    )
                )

            for mode in ("sparse", "dense", "hybrid"):
                rows: list[dict[str, Any]] = []
                for item in questions:
                    question = item["question"]
                    answerable, gold = _gold_paragraphs(question, item["paragraphs"])
                    if not answerable or not gold:
                        continue
                    hits = await _search_mode(
                        container,
                        query=str(question.get("question", "")),
                        source_id=item["paper_id"],
                        mode=mode,
                        limit=64,
                    )
                    ranked = [hit.chunk_index for hit in hits]
                    first = next(
                        (index + 1 for index, chunk_id in enumerate(ranked) if chunk_id in gold),
                        None,
                    )
                    dcg = sum(
                        1.0 / math.log2(index + 2)
                        for index, chunk_id in enumerate(ranked[:10])
                        if chunk_id in gold
                    )
                    ideal = sum(1.0 / math.log2(index + 2) for index in range(min(10, len(gold))))
                    rows.append(
                        {
                            "question_id": question.get("question_id"),
                            "recall_at_5": int(bool(gold & set(ranked[:5]))),
                            "recall_at_10": int(bool(gold & set(ranked[:10]))),
                            "recall_at_20": int(bool(gold & set(ranked[:20]))),
                            "mrr": 1.0 / first if first else 0.0,
                            "ndcg_at_10": dcg / ideal if ideal else 0.0,
                        }
                    )
                report["modes"][mode] = {"queries": len(rows), "metrics": _metrics(rows)}
        finally:
            await container.knowledge_store.delete_space(space_id=SPACE_ID)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run QASPER sparse/dense/hybrid retrieval ablation"
    )
    parser.add_argument("--qasper", type=Path, default=DEFAULT_QASPER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-papers", type=int, default=30)
    parser.add_argument("--max-questions", type=int, default=60)
    args = parser.parse_args()
    asyncio.run(
        run(
            path=args.qasper,
            output=args.output,
            max_papers=max(1, args.max_papers),
            max_questions=max(1, args.max_questions),
        )
    )


if __name__ == "__main__":
    main()
