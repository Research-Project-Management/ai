"""Regression unit tests for RAG chunker budgets/fences, reranker header stripping, and lazy indexer."""

from __future__ import annotations

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from ai.agents.rag.ingestion.chunker import MarkdownStructureChunker
from ai.agents.rag.ingestion.contracts import ParsedDocument, ParsedPage
from ai.agents.rag.ingestion.lazy_indexer import HttpFileContentFetcher, LazyPdfIndexer
from ai.agents.rag.ingestion.parsers import build_default_parser_registry
from ai.agents.rag.ingestion.pipeline import IngestionPipeline
from ai.agents.rag.retrieval.engine import _is_current_state_query
from ai.agents.rag.retrieval.reranker import LexicalHybridReranker
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.knowledge import KnowledgeHit
from ai.shared.contracts.sources import AttachedSource
from ai.shared.llm.embeddings import DeterministicHashEmbedder
from ai.shared.persistence.knowledge import QdrantKnowledgeStore


def test_chunker_accounts_for_header_tokens_and_splits_oversized_fences() -> None:
    chunker = MarkdownStructureChunker(chunk_size_tokens=80, chunk_overlap_tokens=12)
    code_lines = [f"x_{i} = compute_attention_layer({i}, hidden_dim=4096)" for i in range(30)]
    md = "## Implementation Details\n\n```python\n" + "\n".join(code_lines) + "\n```\n"
    doc = ParsedDocument(
        title="Long Document Title For Contextual Header Accounting",
        pages=(ParsedPage(page_number=1, markdown=md),),
    )
    chunks = chunker.chunk(doc)
    assert len(chunks) >= 3
    for ch in chunks:
        assert chunker.count_tokens(ch.content) <= 80
        if "compute_attention_layer" in ch.content:
            assert "```python" in ch.content
            assert ch.content.rstrip().endswith("```")


@pytest.mark.asyncio
async def test_reranker_strips_contextual_header_and_active_learning_not_penalized() -> None:
    assert _is_current_state_query("How does active learning select uncertain samples?") is False
    assert _is_current_state_query("What is the current policy as of now?") is True

    reranker = LexicalHybridReranker()
    # Candidate 0 only matches query words via the synthetic `[Document: ...]` header,
    # whereas Candidate 1 matches in its actual body text.
    candidates = [
        KnowledgeHit(
            source_type="file",
            source_id="s1",
            title="Bayesian Active Learning",
            chunk_index=0,
            content="[Document: Bayesian Active Learning | Section: Setup]\nWe use standard AdamW optimizer.",
            score=0.5,
            metadata={"section": "Setup"},
        ),
        KnowledgeHit(
            source_type="file",
            source_id="s1",
            title="Bayesian Active Learning",
            chunk_index=1,
            content="[Document: Bayesian Active Learning | Section: Method]\nBayesian active learning maximizes mutual information.",
            score=0.5,
            metadata={"section": "Method"},
        ),
    ]
    ranked = await reranker.rerank("bayesian active learning", candidates, top_k=2)
    assert ranked[0].chunk_index == 1
    assert ranked[0].rerank_score > ranked[1].rerank_score


@pytest.mark.asyncio
async def test_http_file_fetcher_blocks_ssrf_redirects_and_stream_caps_bytes() -> None:
    chunks_read = 0

    class _InfiniteStream(httpx.AsyncByteStream):
        async def __aiter__(self):  # type: ignore[no-untyped-def]
            nonlocal chunks_read
            for _ in range(100):
                chunks_read += 1
                yield b"X" * 1024

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/ssrf/content"):
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data"})
        if req.url.path.endswith("/cgnat/content"):
            return httpx.Response(302, headers={"Location": "http://100.100.100.200/latest/meta-data"})
        if req.url.path.endswith("/huge/content"):
            return httpx.Response(200, stream=_InfiniteStream(), headers={"Content-Type": "application/pdf"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetcher = HttpFileContentFetcher(
            backend_url="http://localhost:3000",
            max_bytes=4096,
            http_client=client,
        )
        with bind_delegation_token("tok"):
            with pytest.raises(ValueError, match="Blocked"):
                await fetcher.fetch_bytes("ssrf")
            with pytest.raises(ValueError, match="Blocked"):
                await fetcher.fetch_bytes("cgnat")
            with pytest.raises(ValueError, match="exceeds max_bytes"):
                await fetcher.fetch_bytes("huge")

    # Stream must abort immediately once 4096 bytes exceeded (5th 1KB chunk), not read all 100 chunks
    assert chunks_read == 5


@pytest.mark.asyncio
async def test_lazy_indexer_verifies_has_source_for_upload_kind() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantKnowledgeStore(qdrant, DeterministicHashEmbedder(dimensions=64))
        pipeline = IngestionPipeline(
            parser_registry=build_default_parser_registry(),
            chunker=MarkdownStructureChunker(),
            knowledge_store=store,
        )

        class _NoopFetcher:
            async def fetch_bytes(self, file_id: str) -> tuple[bytes, str, str]:
                raise RuntimeError(f"unexpected {file_id}")

        indexer = LazyPdfIndexer(
            ingestion_pipeline=pipeline,
            knowledge_store=store,
            file_fetcher=_NoopFetcher(),
        )
        missing_upload = AttachedSource(kind="upload", title="missing.pdf", source_id="up-missing")
        report = await indexer.ensure_indexed(space_id="sp-1", sources=[missing_upload])
        assert report.ready_source_ids == ()
        assert len(report.failed) == 1
        assert report.failed[0]["source_id"] == "up-missing"
    finally:
        await qdrant.close()
