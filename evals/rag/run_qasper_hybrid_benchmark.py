"""Measure the production Qdrant hybrid retriever on a bounded QASPER slice.

QASPER supplies the source paper with each question, so retrieval is scoped to
that paper; this preserves the official task definition and makes comparison
with the per-paper BM25 baseline valid. This is intentionally retrieval-only.
It uses the real application container,
embedder, Qdrant store, and ``RetrievalEngine``; no answer-generation score is
mixed into the retrieval metrics. The temporary space is deleted after the run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from evals.rag.official_benchmarks import (
    DEFAULT_QASPER,
    _match_qasper_evidence,
    _ndcg_at_k,
    _qasper_paragraphs,
)
from pydantic import SecretStr

from ai.main import create_app
from ai.shared.config.rag import RerankConfig
from ai.shared.config.settings import load_settings
from ai.shared.contracts.knowledge import KnowledgeChunkInput, KnowledgeDocumentInput
from ai.shared.contracts.knowledge_ports import RetrievalQuery

DEFAULT_OUTPUT = Path("evals/rag/results/qasper-hybrid-dev.json")
SPACE_ID = "rag-qasper-hybrid-benchmark-2026-12-14"


def _load_slice(
    path: Path, *, max_papers: int, max_questions: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    papers = json.loads(path.read_text(encoding="utf-8"))
    selected: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    for paper_id in sorted(papers):
        paper = papers[paper_id]
        paragraphs = _qasper_paragraphs(paper)
        if not paragraphs:
            continue
        selected.append({"paper_id": paper_id, "paper": paper, "paragraphs": paragraphs})
        for question in paper.get("qas", []):
            questions.append({"paper_id": paper_id, "question": question, "paragraphs": paragraphs})
        if len(selected) >= max_papers or len(questions) >= max_questions:
            break
    return selected, questions[:max_questions]


def _gold_paragraphs(question: dict[str, Any], paragraphs: list[str]) -> tuple[bool, set[int]]:
    answers = [
        item.get("answer", {})
        for item in question.get("answers", [])
        if not item.get("answer", {}).get("unanswerable", False)
    ]
    if not answers:
        return False, set()
    gold: set[int] = set()
    for answer in answers:
        for evidence in (answer.get("evidence", ""), answer.get("highlighted_evidence", "")):
            values = evidence if isinstance(evidence, list) else [evidence]
            for value in values:
                gold.update(_match_qasper_evidence(str(value), paragraphs))
    return True, gold


def _write_checkpoint(output: Path, report: dict[str, Any], *, status: str) -> None:
    checkpoint = {
        **report,
        "status": status,
        "completed_rows": len(report.get("per_query", [])),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")


async def run(
    *,
    path: Path,
    output: Path,
    max_papers: int,
    max_questions: int,
    local_reranker: bool = False,
    candidate_pool_size: int = 64,
    remote_reranker: bool = False,
) -> None:
    papers, questions = _load_slice(path, max_papers=max_papers, max_questions=max_questions)
    if not papers or not questions:
        raise RuntimeError("QASPER slice is empty")
    run_space_id = f"{SPACE_ID}:{output.stem}:{uuid.uuid4().hex[:12]}"

    settings = load_settings()
    if local_reranker:
        settings = settings.model_copy(update={"rerank": RerankConfig(provider="local")})
    elif remote_reranker:
        settings = settings.model_copy(
            update={
                "rerank": RerankConfig(
                    provider="remote",
                    base_url="https://api.jina.ai/v1",
                    api_key=SecretStr(settings.embedding.api_key.get_secret_value()),
                    model="jina-reranker-v2-base-multilingual",
                )
            }
        )
    report: dict[str, Any] = {
        "dataset": "qasper",
        "split": "dev",
        "method": "production_qdrant_hybrid_retrieval_engine",
        "reranker": "local_lexical" if local_reranker else "configured_remote_or_fallback",
        "candidate_pool_size": candidate_pool_size,
        "space_id": run_space_id,
        "papers": len(papers),
        "queries": len(questions),
        "per_query": [],
    }
    _write_checkpoint(output, report, status="RUNNING")
    app = create_app(settings=settings)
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
                        space_id=run_space_id,
                        source_type="paper",
                        source_id=item["paper_id"],
                        title=str(paper.get("title", "")),
                        content="",
                        chunks=chunks,
                        metadata={"benchmark": "qasper", "split": "dev"},
                    )
                )

            for item in questions:
                question = item["question"]
                answerable, gold = _gold_paragraphs(question, item["paragraphs"])
                batch = await container.retrieval_engine.retrieve(
                    RetrievalQuery(
                    space_id=run_space_id,
                        primary_query=str(question.get("question", "")),
                        source_ids=(item["paper_id"],),
                        candidate_pool_size=candidate_pool_size,
                        top_k=20,
                        min_score=0.0,
                    )
                )
                ranked = [
                    passage.chunk_index
                    for passage in batch.ranked_desc
                    if passage.source_id == item["paper_id"]
                ]
                ranked_scores = [
                    {
                        "paragraph_id": passage.chunk_index,
                        "score": round(float(passage.rerank_score), 8),
                    }
                    for passage in batch.ranked_desc
                    if passage.source_id == item["paper_id"]
                ]
                first_rank = next(
                    (rank + 1 for rank, chunk_id in enumerate(ranked) if chunk_id in gold),
                    None,
                )
                report["per_query"].append(
                    {
                        "paper_id": item["paper_id"],
                        "question_id": question.get("question_id"),
                        "answerable": answerable,
                        "gold_paragraph_ids": sorted(gold),
                        "ranked_paragraph_ids": ranked[:20],
                        "ranked_scores": ranked_scores[:20],
                        "top_rerank_score": ranked_scores[0]["score"] if ranked_scores else 0.0,
                        "recall_at_5": int(bool(gold & set(ranked[:5]))) if gold else 0,
                        "recall_at_10": int(bool(gold & set(ranked[:10]))) if gold else 0,
                        "recall_at_20": int(bool(gold & set(ranked[:20]))) if gold else 0,
                        "reciprocal_rank": round(1.0 / first_rank, 6) if first_rank else 0.0,
                        "ndcg_at_10": round(_ndcg_at_k(ranked, gold, 10), 6),
                    }
                )
                _write_checkpoint(output, report, status="RUNNING")
        finally:
            await container.knowledge_store.delete_space(space_id=run_space_id)

    report["reranker_health"] = container.retrieval_engine.reranker_health_snapshot()
    health = report["reranker_health"]
    report["reranker_profile"] = (
        "remote_only"
        if health.get("remote_successes", 0) > 0 and health.get("fallback_count", 0) == 0
        else "mixed_or_fallback"
        if health.get("fallback_count", 0) > 0
        else "local_or_uninstrumented"
    )

    rows = report["per_query"]
    retrieval_rows = [row for row in rows if row["answerable"] and row["gold_paragraph_ids"]]
    report["answerable_queries_with_matched_evidence"] = len(retrieval_rows)
    report["metrics"] = {
        key: round(sum(float(row[key]) for row in retrieval_rows) / max(1, len(retrieval_rows)), 6)
        for key in ("recall_at_5", "recall_at_10", "recall_at_20", "reciprocal_rank", "ndcg_at_10")
    }
    report["status"] = "COMPLETE"
    report["completed_rows"] = len(report["per_query"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), **report["metrics"]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark production Qdrant hybrid RAG retrieval on QASPER"
    )
    parser.add_argument("--qasper", type=Path, default=DEFAULT_QASPER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-papers", type=int, default=30)
    parser.add_argument("--max-questions", type=int, default=60)
    parser.add_argument("--local-reranker", action="store_true")
    parser.add_argument("--candidate-pool", type=int, default=64)
    parser.add_argument("--remote-reranker", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        run(
            path=args.qasper,
            output=args.output,
            max_papers=max(1, args.max_papers),
            max_questions=max(1, args.max_questions),
            local_reranker=args.local_reranker,
            candidate_pool_size=max(5, args.candidate_pool),
            remote_reranker=args.remote_reranker,
        )
    )


if __name__ == "__main__":
    main()
