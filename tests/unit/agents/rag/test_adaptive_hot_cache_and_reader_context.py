"""Unit & integration tests for Adaptive AI Resource Profile, L1+L2 Hot Cache, Write-Behind Sync, and Reader Context."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import pymupdf
import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import AsyncQdrantClient

from ai.agents.rag.capabilities.ingestion.chunker import MarkdownStructureChunker
from ai.agents.rag.capabilities.ingestion.job_runner import IngestionJobRunner
from ai.agents.rag.capabilities.ingestion.job_store import InMemoryIngestionJobStore
from ai.agents.rag.capabilities.ingestion.lazy_indexer import LazyPdfIndexer
from ai.agents.rag.capabilities.ingestion.parsers import build_default_parser_registry
from ai.agents.rag.capabilities.ingestion.pipeline import IngestionPipeline
from ai.agents.rag.capabilities.retrieval.contracts import RetrievalQuery
from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.capabilities.retrieval.hot_cache import (
    SourceChunkCache,
    score_hot_chunks_bm25,
)
from ai.agents.rag.capabilities.retrieval.reader_context import (
    hydrate_and_extract_reader_context,
    is_local_reader_question,
)
from ai.agents.rag.capabilities.retrieval.reranker import LexicalHybridReranker
from ai.agents.rag.module import build_rag_module
from ai.shared.contracts.knowledge import (
    KnowledgeDocumentInput,
    KnowledgeHit,
)
from ai.shared.contracts.knowledge_ports import IngestDocumentRequest
from ai.shared.contracts.sources import AttachedSource
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.embeddings import DeterministicHashEmbedder
from ai.shared.persistence.knowledge import QdrantKnowledgeStore
from ai.shared.resilience.resource_profile import resolve_adaptive_resource_profile


def _make_pdf_bytes(*, title: str, text: str) -> bytes:
    doc = pymupdf.open()
    doc.set_metadata({"title": title})
    page = doc.new_page()
    page.insert_text((72, 72), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_adaptive_resource_profile_scales_across_vserver_sizes() -> None:
    small = resolve_adaptive_resource_profile(cpu_count=4, ram_gb=2.0, uvicorn_workers_override=2)
    medium = resolve_adaptive_resource_profile(cpu_count=8, ram_gb=16.0)
    large = resolve_adaptive_resource_profile(cpu_count=16, ram_gb=32.0)

    # 2 GiB / 2 workers -> ~153 MiB/worker L1 doc cap
    assert small.worker_count == 2
    assert 140 * 1024 * 1024 <= small.l1_doc_cache_max_bytes <= 160 * 1024 * 1024
    assert small.parse_concurrency == 3
    assert small.write_behind_concurrency == 2

    # Cluster-safe per-worker division: 8 workers / 16 GiB & 16 workers / 32 GiB stay bounded
    assert medium.worker_count == 8
    assert medium.l1_doc_cache_max_bytes * medium.worker_count <= int(16.0 * (1024**3) * 0.25)
    assert medium.parse_concurrency == 7
    assert medium.write_behind_concurrency == 4

    assert large.worker_count == 16
    assert large.parse_concurrency == 12  # capped at 12
    assert large.write_behind_concurrency == 8  # capped at 8 against Jina 429 storms
    assert large.recommended_redis_cache_mb == 4096

    telemetry = medium.to_telemetry_dict()
    assert telemetry["cpu_count"] == 8
    assert telemetry["l1_doc_cache_max_mb"] > 0


def test_short_quoted_reader_question_uses_local_fast_path() -> None:
    assert is_local_reader_question('> "modest gains were" (p. 3)\n\nnày là gì')
    assert not is_local_reader_question(
        '> "modest gains were" (p. 3)\n\nSummarize the methodology and limitations'
    )


@pytest.mark.asyncio
async def test_hot_cache_l1_byte_lru_eviction_and_zero_qdrant_bm25_retrieval() -> None:
    redis_kv: dict[str, str] = {}

    class _FakeRedis:
        async def get(self, key: str) -> str | None:
            return redis_kv.get(key)

        async def set(self, key: str, value: str, ex: int | None = None) -> bool:
            del ex
            redis_kv[key] = value
            return True

        async def expire(self, key: str, ttl: int) -> bool:
            del key, ttl
            return True

    # Tiny 6 KiB L1 ceiling forces LRU eviction across three ~3 KiB docs while L2 Redis keeps them
    cache = SourceChunkCache(
        _FakeRedis(),
        l1_max_bytes=6 * 1024,
        l1_max_docs=10,
    )
    for sid in ("tab-a", "tab-b", "tab-c"):
        hits = [
            KnowledgeHit(
                source_id=sid,
                source_type="file",
                title=f"Paper {sid}",
                content=(
                    f"{sid} unique experiment: HyperCache throughput = 99.1% on dataset X. "
                    + ("filler text block " * 80)
                    if sid == "tab-b" and idx == 1
                    else f"{sid} paragraph {idx}: baseline methodology notes "
                    + ("background discussion " * 80)
                ),
                score=0.5,
                chunk_index=idx,
                page=idx + 1,
                metadata={"section": f"Section {idx + 1}"},
            )
            for idx in range(2)
        ]
        await cache.put_source_chunks(space_id="sp-hot", source_id=sid, hits=hits)

    snap = cache.snapshot()
    assert snap["l1_bytes"] <= snap["l1_max_bytes"]
    assert snap["l1_docs"] < 3  # Oldest tab-a evicted from L1 RAM to honor byte budget
    assert any("tab-a" in key for key in redis_kv)  # Still preserved in L2 Redis!

    class _NoQueryStore:
        async def upsert(self, doc: KnowledgeDocumentInput) -> int:
            del doc
            return 0

        async def has_source(self, *, space_id: str, source_id: str) -> bool:
            del space_id, source_id
            return False

        async def search(
            self,
            *,
            space_id: str,
            query: str,
            limit: int = 5,
            source_types: Sequence[str] = (),
            source_ids: Sequence[str] = (),
        ) -> list[KnowledgeHit]:
            raise AssertionError(
                f"Qdrant search should be bypassed when tabs are hot in RAM/Redis: {query}"
            )

        async def delete_source(self, *, space_id: str, source_type: str, source_id: str) -> bool:
            del space_id, source_type, source_id
            return True

        async def delete_space(self, *, space_id: str) -> bool:
            del space_id
            return True

    # Fast full-context In-RAM bypass when budget fits
    full_engine = RetrievalEngine(
        knowledge_store=_NoQueryStore(),
        reranker=LexicalHybridReranker(),
        full_context_max_tokens=12_000,
        source_chunk_cache=cache,
    )
    full_batch = await full_engine.retrieve(
        RetrievalQuery(
            space_id="sp-hot",
            primary_query="HyperCache throughput dataset",
            source_ids=("tab-a", "tab-b", "tab-c"),
        )
    )
    assert len(full_batch.passages) == 6
    assert full_batch.passages[0].metadata["self_route_mode"] == "hot_full_context"

    # Filtered In-RAM Okapi BM25 path when tabs exceed full_context_max_tokens
    bm25_batches = score_hot_chunks_bm25(
        ["HyperCache throughput"],
        full_batch.passages[0].to_knowledge_hit()
        and [
            h
            for sid_hits, _ in [
                await cache.get_hot_only(space_id="sp-hot", source_ids=("tab-a", "tab-b", "tab-c"))
            ]
            for h in sid_hits
        ],
    )
    assert bm25_batches[0][0].source_id == "tab-b"

    filtered_engine = RetrievalEngine(
        knowledge_store=_NoQueryStore(),
        reranker=LexicalHybridReranker(),
        default_top_k=3,
        full_context_max_tokens=100,
        source_chunk_cache=cache,
    )
    filtered_batch = await filtered_engine.retrieve(
        RetrievalQuery(
            space_id="sp-hot",
            primary_query="HyperCache throughput dataset X",
            source_ids=("tab-a", "tab-b", "tab-c"),
        )
    )
    assert any(p.source_id == "tab-b" for p in filtered_batch.ranked_desc)


@pytest.mark.asyncio
async def test_lazy_indexer_write_behind_and_ephemeral_mode() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantKnowledgeStore(qdrant, DeterministicHashEmbedder(dimensions=64))
        hot_cache = SourceChunkCache(redis_client=None)
        pipeline = IngestionPipeline(
            parser_registry=build_default_parser_registry(),
            chunker=MarkdownStructureChunker(),
            knowledge_store=store,
            source_chunk_cache=hot_cache,
        )

        class _StubFetcher:
            async def fetch_bytes(self, file_id: str) -> tuple[bytes, str, str]:
                return (
                    _make_pdf_bytes(
                        title=f"Title {file_id}",
                        text=f"Key result for {file_id}: Latency reduced by 72%.",
                    ),
                    f"{file_id}.pdf",
                    "application/pdf",
                )

        indexer = LazyPdfIndexer(
            ingestion_pipeline=pipeline,
            knowledge_store=store,
            file_fetcher=_StubFetcher(),
            source_chunk_cache=hot_cache,
            write_behind=True,
            write_behind_concurrency=2,
        )

        # 1. Ephemeral tab -> hot in RAM immediately, NEVER written to Qdrant even after drain
        ephemeral_src = AttachedSource(
            kind="paper",
            title="Temp Tab",
            item_id="item-eph",
            file_id="file-eph",
            has_pdf=True,
            ephemeral=True,
        )
        # 2. Persistent tab -> hot in RAM immediately, synced asynchronously to Qdrant
        persistent_src = AttachedSource(
            kind="library",
            title="Saved Tab",
            item_id="item-pers",
            file_id="file-pers",
            has_pdf=True,
            ephemeral=False,
        )

        report = await indexer.ensure_indexed(
            space_id="sp-wb", sources=(ephemeral_src, persistent_src)
        )
        assert report.ready_source_ids == ("file-eph", "file-pers")
        assert await hot_cache.has_hot_source(space_id="sp-wb", source_id="file-eph") is True
        assert await hot_cache.has_hot_source(space_id="sp-wb", source_id="file-pers") is True

        await indexer.drain_write_behind(timeout_seconds=5.0)
        assert await store.has_source(space_id="sp-wb", source_id="file-eph") is False
        assert await store.has_source(space_id="sp-wb", source_id="file-pers") is True
    finally:
        await qdrant.close()


@pytest.mark.asyncio
async def test_reader_context_hydrates_offline_pages_and_grounds_viewport_highlights() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantKnowledgeStore(qdrant, DeterministicHashEmbedder(dimensions=64))
        prompts_seen: list[str] = []

        def _reply(msg: LanguageModelInput) -> AIMessage:
            msgs = msg if isinstance(msg, list) else (getattr(msg, "messages", None) or [])
            rendered = " ".join(str(getattr(m, "content", m)) for m in msgs)
            prompts_seen.append(rendered)
            return AIMessage(content="Phương trình (4) trên trang 5 dùng hệ số alpha = 0.85 [1].")

        llm = RunnableLambda(_reply)
        rag_mod = build_rag_module(
            llm=llm,
            knowledge_store=store,
            allow_remote_rerank=False,
        )

        # Pre-check direct helper hydration
        attached = (
            AttachedSource(
                kind="paper",
                title="Viewport Paper",
                item_id="item-vp",
                source_id="src-vp",
                source_type="file",
                has_pdf=True,
                ephemeral=True,
            ),
        )
        client_ctx: dict[str, Any] = {
            "attached_sources": [a.model_dump() for a in attached],
            "reader_context": {
                "active_paper_id": "item-vp",
                "active_page": 5,
                "tabs": [
                    {
                        "item_id": "item-vp",
                        "source_id": "src-vp",
                        "title": "Viewport Paper",
                        "current_page": 5,
                        "ephemeral": True,
                        "visible_pages": [
                            {
                                "page": 5,
                                "section": "3.2 Loss Formulation",
                                "text": "Equation (4) sets mixing coefficient alpha = 0.85.",
                            }
                        ],
                        "pages": [
                            {"page": 1, "section": "1 Intro", "text": "Overview of viewport RAG."},
                            {
                                "page": 5,
                                "section": "3.2 Loss Formulation",
                                "text": "Equation (4) sets mixing coefficient alpha = 0.85.",
                            },
                        ],
                        "highlights": [
                            {
                                "page": 5,
                                "text": "alpha = 0.85",
                                "note": "Chú ý hệ số này",
                                "color_label": "Results / Key Findings",
                            }
                        ],
                    }
                ],
            },
        }
        hydration = await hydrate_and_extract_reader_context(
            client_ctx,
            space_id="sp-vp",
            query="Trang đang mở và chỗ tôi highlight nói gì?",
            attached_sources=attached,
            source_chunk_cache=rag_mod.retrieval_engine.source_chunk_cache,
        )
        assert hydration.has_viewport_intent is True
        assert hydration.warm_source_ids == ("src-vp",)
        assert len(hydration.viewport_passages) == 1
        assert "Chú ý hệ số này" in hydration.viewport_passages[0].content

        state: WorkflowState = {
            "messages": [HumanMessage(content="Trang đang mở và chỗ highlight nói gì?")],
            "context": client_ctx,
        }
        out = await rag_mod.agent_definition.handler(
            state,
            {"configurable": {"space_id": "sp-vp", "space_type": "personal"}},
        )
        assert out.status == "ok"
        assert "0.85" in out.content
        assert any("Equation (4)" in p and "Chú ý hệ số này" in p for p in prompts_seen)
    finally:
        await qdrant.close()


@pytest.mark.asyncio
async def test_upload_job_runner_completes_on_hot_cache_and_writes_behind_to_qdrant() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    release_qdrant = asyncio.Event()
    upsert_started = asyncio.Event()
    try:
        base_store = QdrantKnowledgeStore(qdrant, DeterministicHashEmbedder(dimensions=64))
        upserted_source_ids: list[str] = []

        class _GatedStore:
            def __getattr__(self, name: str) -> Any:
                return getattr(base_store, name)

            async def upsert(self, doc: KnowledgeDocumentInput) -> int:
                upserted_source_ids.append(doc.source_id)
                upsert_started.set()
                await release_qdrant.wait()
                return await base_store.upsert(doc)

            async def search(
                self,
                *,
                space_id: str,
                query: str,
                limit: int = 5,
                source_types: Sequence[str] = (),
                source_ids: Sequence[str] = (),
            ) -> list[KnowledgeHit]:
                return await base_store.search(
                    space_id=space_id,
                    query=query,
                    limit=limit,
                    source_types=source_types,
                    source_ids=source_ids,
                )

            async def has_source(self, *, space_id: str, source_id: str) -> bool:
                return await base_store.has_source(space_id=space_id, source_id=source_id)

            async def delete_source(
                self, *, space_id: str, source_type: str, source_id: str
            ) -> bool:
                return await base_store.delete_source(
                    space_id=space_id, source_type=source_type, source_id=source_id
                )

            async def delete_space(self, *, space_id: str) -> bool:
                return await base_store.delete_space(space_id=space_id)

            async def fetch_source_chunks(self, *args: Any, **kwargs: Any) -> list[KnowledgeHit]:
                return await base_store.fetch_source_chunks(*args, **kwargs)

        gated_store = _GatedStore()
        hot_cache = SourceChunkCache(redis_client=None)
        pipeline = IngestionPipeline(
            parser_registry=build_default_parser_registry(),
            chunker=MarkdownStructureChunker(),
            knowledge_store=gated_store,
            source_chunk_cache=hot_cache,
        )
        runner = IngestionJobRunner(
            pipeline,
            InMemoryIngestionJobStore(),
            write_behind=True,
            write_behind_concurrency=2,
        )
        engine = RetrievalEngine(
            knowledge_store=gated_store,
            reranker=LexicalHybridReranker(),
            full_context_max_tokens=12_000,
            source_chunk_cache=hot_cache,
        )

        try:
            job = await runner.enqueue(
                IngestDocumentRequest(
                    space_id="sp-upload",
                    source_type="upload",
                    source_id="upload-fast-1",
                    title="Fast Upload Architecture",
                    filename="fast.pdf",
                    mime_type="application/pdf",
                    raw_bytes=_make_pdf_bytes(
                        title="Fast Upload Architecture",
                        text="Zero-wait upload serves RAM cache first and syncs Qdrant at 99.4% accuracy.",
                    ),
                )
            )
            for _ in range(100):
                rec = await runner.get_job(job.job_id)
                if rec is not None and rec.status == "completed":
                    break
                await asyncio.sleep(0.02)
            else:
                raise AssertionError(
                    "Upload job did not complete on hot cache before Qdrant upsert"
                )

            await asyncio.wait_for(upsert_started.wait(), timeout=2.0)
            # Qdrant gate is still closed -> Qdrant has NOT indexed upload-fast-1 yet!
            assert (
                await base_store.has_source(space_id="sp-upload", source_id="upload-fast-1")
                is False
            )

            # Immediate scoped AND unscoped retrieval work straight from L1 RAM + L2 Redis
            scoped_batch = await engine.retrieve(
                RetrievalQuery(
                    space_id="sp-upload",
                    primary_query="What accuracy does zero-wait upload achieve?",
                    source_ids=("upload-fast-1",),
                )
            )
            assert any("99.4%" in p.content for p in scoped_batch.passages)

            unscoped_batch = await engine.retrieve(
                RetrievalQuery(
                    space_id="sp-upload",
                    primary_query="99.4% accuracy zero-wait upload",
                )
            )
            assert any("99.4%" in p.content for p in unscoped_batch.passages)

            # Release Qdrant write-behind & drain
            release_qdrant.set()
            await runner.drain_write_behind(timeout_seconds=3.0)
            assert (
                await base_store.has_source(space_id="sp-upload", source_id="upload-fast-1") is True
            )

            # Ephemeral upload completes in RAM only and never calls Qdrant upsert
            eph_job = await runner.enqueue(
                IngestDocumentRequest(
                    space_id="sp-upload",
                    source_type="upload",
                    source_id="upload-eph-1",
                    title="Ephemeral Upload",
                    filename="eph.md",
                    mime_type="text/markdown",
                    content="# Ephemeral Notes\nSecret transient insight gamma-777.",
                    metadata={"ephemeral": True},
                )
            )
            for _ in range(100):
                eph_rec = await runner.get_job(eph_job.job_id)
                if eph_rec is not None and eph_rec.status == "completed":
                    break
                await asyncio.sleep(0.02)
            else:
                raise AssertionError("Ephemeral upload job did not complete")

            await runner.drain_write_behind(timeout_seconds=1.0)
            assert "upload-eph-1" not in upserted_source_ids
            eph_batch = await engine.retrieve(
                RetrievalQuery(
                    space_id="sp-upload",
                    primary_query="gamma-777 insight",
                    source_ids=("upload-eph-1",),
                )
            )
            assert any("gamma-777" in p.content for p in eph_batch.passages)
        finally:
            release_qdrant.set()
            await runner.aclose()
    finally:
        await qdrant.close()


@pytest.mark.asyncio
async def test_ephemeral_hot_cache_excluded_from_unscoped_space_hot_hits() -> None:
    cache = SourceChunkCache(redis_client=None)
    await cache.put_source_chunks(
        space_id="sp-proj",
        source_id="shared-kb-1",
        hits=[
            KnowledgeHit(
                source_id="shared-kb-1",
                source_type="file",
                title="Shared Spec",
                content="Shared project architecture specification.",
                score=0.5,
                chunk_index=0,
            )
        ],
        ephemeral=False,
    )
    await cache.put_source_chunks(
        space_id="sp-proj",
        source_id="priv-eph-1",
        hits=[
            KnowledgeHit(
                source_id="priv-eph-1",
                source_type="file",
                title="Private Draft",
                content="Confidential user draft never shown in unscoped queries.",
                score=0.5,
                chunk_index=0,
            )
        ],
        ephemeral=True,
    )

    space_hits = await cache.get_space_hot_hits(space_id="sp-proj")
    assert [h.source_id for h in space_hits] == ["shared-kb-1"]

    explicit_hits, _ = await cache.get_hot_only(
        space_id="sp-proj",
        source_ids=("priv-eph-1",),
    )
    assert [h.source_id for h in explicit_hits] == ["priv-eph-1"]


@pytest.mark.asyncio
async def test_hot_cache_invalidate_source_and_space_evicts_l1_and_redis() -> None:
    redis_kv: dict[str, str] = {}

    class _FakeRedis:
        async def get(self, key: str) -> str | None:
            return redis_kv.get(key)

        async def set(self, key: str, value: str, ex: int | None = None) -> bool:
            del ex
            redis_kv[key] = value
            return True

        async def delete(self, *keys: str) -> int:
            removed = 0
            for key in keys:
                if redis_kv.pop(key, None) is not None:
                    removed += 1
            return removed

    cache = SourceChunkCache(_FakeRedis())
    for sid in ("src-1", "src-2"):
        await cache.put_source_chunks(
            space_id="sp-del",
            source_id=sid,
            hits=[
                KnowledgeHit(
                    source_id=sid,
                    source_type="page",
                    title=f"Doc {sid}",
                    content=f"Body for {sid}",
                    score=0.5,
                    chunk_index=0,
                )
            ],
        )

    await cache.invalidate_source("sp-del", "src-1")
    after_src = await cache.get_space_hot_hits(space_id="sp-del")
    assert [h.source_id for h in after_src] == ["src-2"]

    await cache.invalidate_space("sp-del")
    assert await cache.get_space_hot_hits(space_id="sp-del") == []
    assert await cache.has_hot_source(space_id="sp-del", source_id="src-2") is False
