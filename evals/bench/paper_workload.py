"""Synthetic multi-paper ingestion and retrieval benchmark against Qdrant."""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import time
from pathlib import Path
from typing import Any

from qdrant_client import AsyncQdrantClient

from ai.shared.contracts.knowledge import KnowledgeChunkInput, KnowledgeDocumentInput
from ai.shared.llm.embeddings import DeterministicHashEmbedder
from ai.shared.persistence.knowledge import QdrantKnowledgeStore


def _paper(index: int, *, space_id: str) -> KnowledgeDocumentInput:
    chunks = tuple(
        KnowledgeChunkInput(
            chunk_index=chunk_index,
            page=chunk_index + 1,
            content=(
                f"Paper {index} section {chunk_index}: multi-agent orchestration, "
                "retrieval evaluation, evidence grounding, and durable execution."
            ),
        )
        for chunk_index in range(4)
    )
    return KnowledgeDocumentInput(
        space_id=space_id,
        source_type="paper",
        source_id=f"paper-{index:03d}",
        title=f"Synthetic Research Paper {index}",
        url=f"https://example.invalid/paper/{index}",
        chunks=chunks,
        metadata={"source_revision": "benchmark-v1", "content_hash": f"hash-{index}"},
    )


async def run_benchmark(*, qdrant_url: str, papers: int, concurrency: int) -> dict[str, Any]:
    suffix = secrets.token_hex(6)
    space_id = f"paper-bench-{suffix}"
    collection = f"paper_bench_{suffix}"
    client = AsyncQdrantClient(url=qdrant_url, timeout=30.0)
    store = QdrantKnowledgeStore(
        client,
        DeterministicHashEmbedder(dimensions=64),
        collection_name=collection,
    )
    semaphore = asyncio.Semaphore(max(1, concurrency))
    documents = [_paper(index, space_id=space_id) for index in range(papers)]

    async def ingest(document: KnowledgeDocumentInput) -> int:
        async with semaphore:
            return await store.upsert(document)

    started = time.perf_counter()
    try:
        chunk_counts = await asyncio.gather(*(ingest(document) for document in documents))
        ingestion_ms = (time.perf_counter() - started) * 1000.0
        query_started = time.perf_counter()
        hits = await asyncio.gather(
            *(
                store.search(
                    space_id=space_id,
                    query="durable orchestration evidence retrieval",
                    limit=5,
                    source_types=("paper",),
                )
                for _ in range(min(8, max(1, papers)))
            )
        )
        retrieval_ms = (time.perf_counter() - query_started) * 1000.0
        foreign_hits = await store.search(
            space_id=f"foreign-{suffix}",
            query="durable orchestration evidence retrieval",
            limit=5,
            source_types=("paper",),
        )
        result = {
            "evaluation_id": f"paper_workload_{suffix}",
            "qdrant_url": qdrant_url,
            "collection": collection,
            "papers": papers,
            "chunks_indexed": sum(chunk_counts),
            "ingestion_concurrency": max(1, concurrency),
            "ingestion_ms": round(ingestion_ms, 2),
            "retrieval_queries": len(hits),
            "retrieval_ms": round(retrieval_ms, 2),
            "retrieval_result_counts": [len(batch) for batch in hits],
            "foreign_space_result_count": len(foreign_hits),
            "gate": "PASS" if len(foreign_hits) == 0 and all(hits) else "FAIL",
            "limitations": [
                "Synthetic text and deterministic hash embeddings are used.",
                "This measures Qdrant/indexing/retrieval transport, not PDF parsing or model quality.",
                "Production SLO requires the real embedding provider and worker queue.",
            ],
        }
        return result
    finally:
        await client.delete_collection(collection_name=collection)
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic multi-paper Qdrant workload")
    parser.add_argument("--qdrant-url", default="http://127.0.0.1:27519")
    parser.add_argument("--papers", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.papers < 1 or args.papers > 50:
        raise SystemExit("--papers must be between 1 and 50")
    result = asyncio.run(
        run_benchmark(
            qdrant_url=args.qdrant_url,
            papers=args.papers,
            concurrency=args.concurrency,
        )
    )
    rendered = json.dumps(result, indent=2) + "\n"
    print(rendered, end="")
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    if result["gate"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
