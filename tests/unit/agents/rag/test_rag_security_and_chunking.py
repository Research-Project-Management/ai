"""Regression unit tests for RAG chunker budgets/fences, reranker header stripping, and lazy indexer."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from ai.agents.rag.capabilities.ingestion.chunker import MarkdownStructureChunker
from ai.agents.rag.capabilities.ingestion.contracts import ParsedDocument, ParsedPage
from ai.agents.rag.capabilities.ingestion.file_fetcher import HttpFileContentFetcher
from ai.agents.rag.capabilities.ingestion.lazy_indexer import LazyPdfIndexer
from ai.agents.rag.capabilities.ingestion.parsers import (
    ParserRegistry,
    build_default_parser_registry,
)
from ai.agents.rag.capabilities.ingestion.pipeline import IngestionPipeline
from ai.agents.rag.capabilities.retrieval.reranker import LexicalHybridReranker
from ai.agents.rag.capabilities.retrieval.temporal import _is_current_state_query
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.knowledge import KnowledgeDocumentInput, KnowledgeHit
from ai.shared.contracts.knowledge_ports import IngestDocumentRequest
from ai.shared.contracts.sources import AttachedSource
from ai.shared.llm.embeddings import DeterministicHashEmbedder
from ai.shared.persistence.knowledge import QdrantKnowledgeStore


@pytest.mark.asyncio
async def test_ingestion_preserves_parser_metadata_and_binds_content_hash() -> None:
    class _Parser:
        supported_extensions = frozenset({".fixture"})
        supported_mime_types = frozenset({"application/x-fixture"})

        def parse_bytes(self, data: bytes, *, filename: str = "") -> ParsedDocument:
            del data, filename
            return ParsedDocument(
                title="Parsed title",
                pages=(ParsedPage(page_number=1, markdown="# Results\nA measured result."),),
                metadata={"source_revision": "rev-1", "extraction_engine": "fixture"},
            )

    class _Store:
        async def has_source(self, *, space_id: str, source_id: str) -> bool:
            del space_id, source_id
            return False

        def __init__(self) -> None:
            self.documents: list[KnowledgeDocumentInput] = []

        async def upsert(self, doc: KnowledgeDocumentInput) -> int:
            self.documents.append(doc)
            return len(doc.chunks)

    payload = b"fixture-source-bytes"
    store = _Store()
    pipeline = IngestionPipeline(
        parser_registry=ParserRegistry((_Parser(),)),
        chunker=MarkdownStructureChunker(),
        knowledge_store=store,
    )

    result = await pipeline.ingest(
        IngestDocumentRequest(
            space_id="space-1",
            source_type="file",
            source_id="source-1",
            filename="paper.fixture",
            mime_type="application/x-fixture",
            raw_bytes=payload,
        )
    )

    assert result.title == "Parsed title"
    assert store.documents[0].metadata["source_revision"] == "rev-1"
    assert store.documents[0].metadata["extraction_engine"] == "fixture"
    assert store.documents[0].metadata["content_hash"] == (
        f"sha256:{hashlib.sha256(payload).hexdigest()}"
    )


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
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal chunks_read
            for _ in range(100):
                chunks_read += 1
                yield b"X" * 1024

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/ssrf/content"):
            return httpx.Response(
                302, headers={"Location": "http://169.254.169.254/latest/meta-data"}
            )
        if req.url.path.endswith("/cgnat/content"):
            return httpx.Response(
                302, headers={"Location": "http://100.100.100.200/latest/meta-data"}
            )
        if req.url.path.endswith("/huge/content"):
            return httpx.Response(
                200, stream=_InfiniteStream(), headers={"Content-Type": "application/pdf"}
            )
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


@pytest.mark.asyncio
async def test_reranker_prefers_expanded_query_protocol_and_async_dns_offload() -> None:
    import asyncio
    from collections.abc import Sequence

    from ai.agents.rag.capabilities.retrieval.contracts import (
        RankedPassage,
        RetrievalQuery,
    )
    from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
    from ai.agents.rag.capabilities.retrieval.reranker import HttpCrossEncoderReranker

    assert LexicalHybridReranker().prefers_expanded_query is True
    assert (
        HttpCrossEncoderReranker(base_url="http://rerank.invalid").prefers_expanded_query is False
    )

    seen_queries: list[str] = []

    class _FakeStore:
        async def upsert(self, doc: KnowledgeDocumentInput) -> int:
            del doc
            return 0

        async def has_source(self, *, space_id: str, source_id: str) -> bool:
            del space_id, source_id
            return True

        async def search(
            self,
            *,
            space_id: str,
            query: str,
            limit: int = 5,
            source_types: Sequence[str] = (),
            source_ids: Sequence[str] = (),
        ) -> list[KnowledgeHit]:
            del space_id, query, limit, source_types, source_ids
            return [
                KnowledgeHit(
                    source_id="d1",
                    source_type="file",
                    title="Doc",
                    content="Sample passage content.",
                    score=0.9,
                )
            ]

        async def delete_source(self, *, space_id: str, source_type: str, source_id: str) -> bool:
            del space_id, source_type, source_id
            return True

        async def delete_space(self, *, space_id: str) -> bool:
            del space_id
            return True

    class _MinimalDouble:
        async def rerank(
            self, query: str, candidates: Sequence[KnowledgeHit], *, top_k: int
        ) -> list[RankedPassage]:
            seen_queries.append(query)
            return [RankedPassage.from_hit(h, rerank_score=0.9) for h in candidates[:top_k]]

    class _ExpandedDouble(_MinimalDouble):
        prefers_expanded_query = True

    rq = RetrievalQuery(
        space_id="sp-1",
        primary_query="raw primary",
        expanded_queries=("extra keyword",),
    )
    await RetrievalEngine(knowledge_store=_FakeStore(), reranker=_MinimalDouble()).retrieve(rq)
    await RetrievalEngine(knowledge_store=_FakeStore(), reranker=_ExpandedDouble()).retrieve(rq)
    assert seen_queries == ["raw primary", "raw primary extra keyword"]

    # Sync dns_resolver on cross-origin redirect must run via asyncio.to_thread (off main thread)
    import threading

    main_tid = threading.get_ident()
    resolver_tids: list[int] = []

    def _sync_dns(_host: str) -> list[str]:
        resolver_tids.append(threading.get_ident())
        return ["93.184.216.34"]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "localhost":
            return httpx.Response(302, headers={"Location": "https://cdn.example.org/paper.pdf"})
        return httpx.Response(
            200, content=b"%PDF-1.4\n", headers={"Content-Type": "application/pdf"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetcher = HttpFileContentFetcher(
            backend_url="http://localhost:3000",
            http_client=client,
            dns_resolver=_sync_dns,
        )
        with bind_delegation_token("tok"):
            data, _, _ = await fetcher.fetch_bytes("f1")
            assert data.startswith(b"%PDF")

    assert len(resolver_tids) == 1
    assert resolver_tids[0] != main_tid
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_retrieval_degrades_to_empty_batch_with_bounded_search_timeout() -> None:
    import asyncio
    from collections.abc import Sequence

    from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage, RetrievalQuery
    from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine

    class _SlowStore:
        async def search(
            self,
            *,
            space_id: str,
            query: str,
            limit: int = 5,
            source_types: Sequence[str] = (),
            source_ids: Sequence[str] = (),
        ) -> list[KnowledgeHit]:
            del space_id, query, limit, source_types, source_ids
            await asyncio.sleep(0.05)
            return []

    class _Reranker:
        async def rerank(
            self, query: str, candidates: Sequence[KnowledgeHit], *, top_k: int
        ) -> list[RankedPassage]:
            del query, candidates, top_k
            return []

    started = asyncio.get_running_loop().time()
    batch = await RetrievalEngine(
        knowledge_store=_SlowStore(),
        reranker=_Reranker(),
        search_timeout_seconds=0.01,
    ).retrieve(
        RetrievalQuery(space_id="sp-1", primary_query="slow", expanded_queries=("slow-2",))
    )

    assert batch.passages == ()
    assert asyncio.get_running_loop().time() - started < 0.2
