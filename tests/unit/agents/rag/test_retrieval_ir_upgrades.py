"""Tests for Step-1 IR upgrades: Okapi BM25 + Qdrant IDF, Cross-Encoder wiring, and Neighbor Window Expansion."""

from __future__ import annotations

import json
from collections.abc import Sequence

import httpx
import pytest
from pydantic import SecretStr
from qdrant_client import AsyncQdrantClient, models

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage, RetrievalQuery
from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.capabilities.retrieval.fusion import (
    _infer_source_diversity_ids,
    _is_source_comparison_query,
)
from ai.agents.rag.capabilities.retrieval.reranker import (
    HttpCrossEncoderReranker,
    LexicalHybridReranker,
    build_reranker,
)
from ai.shared.config.rag import RerankConfig
from ai.shared.contracts.knowledge import (
    KnowledgeChunkInput,
    KnowledgeDocumentInput,
    KnowledgeHit,
)
from ai.shared.persistence.knowledge import QdrantKnowledgeStore
from ai.shared.persistence.sparse_bm25 import compute_sparse_vector


class _UniformZeroDenseEmbedder:
    """Embedder producing identical unit dense vectors so Qdrant RRF isolates sparse BM25 + IDF ranking."""

    @property
    def dimensions(self) -> int:
        return 8

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_okapi_bm25_sparse_vector_length_normalization_and_query_mode() -> None:
    short_vec = compute_sparse_vector("flashattention kernel speedup")
    long_filler = " ".join(["background"] * 120)
    long_vec = compute_sparse_vector(f"flashattention {long_filler}")

    short_map = dict(zip(short_vec.indices, short_vec.values, strict=True))
    long_map = dict(zip(long_vec.indices, long_vec.values, strict=True))

    common_buckets = set(short_map) & set(long_map)
    assert len(common_buckets) == 1
    flash_bucket = next(iter(common_buckets))
    # Okapi BM25 length normalization penalizes diluted occurrences in bloated chunks
    assert short_map[flash_bucket] > long_map[flash_bucket]

    # Query vector uses unit term weights so Qdrant native Modifier.IDF supplies exact corpus IDF
    q_vec = compute_sparse_vector("the flashattention flashattention", is_query=True)
    assert q_vec.indices == [flash_bucket]
    assert q_vec.values == [1.0]


def test_comparison_queries_preserve_multiple_leading_sources_without_explicit_scope() -> None:
    candidates = [
        KnowledgeHit(source_id="note-conflict", source_type="note", content="note", score=0.9),
        KnowledgeHit(
            source_id="report-evaluation", source_type="report", content="report", score=0.4
        ),
        KnowledgeHit(source_id="irrelevant", source_type="paper", content="paper", score=0.1),
    ]

    query = "Tại sao note không được ghi đè evaluation report?"
    assert _is_source_comparison_query(query)
    assert _infer_source_diversity_ids(candidates, query=query) == (
        "report-evaluation",
        "note-conflict",
        "irrelevant",
    )
    assert _infer_source_diversity_ids(candidates, query="What is the note?") == ()


@pytest.mark.asyncio
async def test_rerank_pack_keeps_multiple_sources_for_conflict_query_without_scope() -> None:
    engine = RetrievalEngine(
        knowledge_store=object(),
        reranker=LexicalHybridReranker(),
        neighbor_window=0,
    )
    candidates = [
        KnowledgeHit(
            source_id="note-conflict",
            source_type="note",
            title="Conflicting Experimental Note",
            content="The internal pilot note is preliminary and must not override the report.",
            score=0.9,
        ),
        KnowledgeHit(
            source_id="report-evaluation",
            source_type="report",
            title="Evaluation Protocol",
            content="The versioned evaluation report is the authoritative result.",
            score=0.4,
        ),
        KnowledgeHit(
            source_id="irrelevant",
            source_type="paper",
            title="Unrelated Paper",
            content="A separate background paper.",
            score=0.1,
        ),
    ]

    batch = await engine._rerank_and_pack(
        space_id="space",
        primary_query="Tại sao note nội bộ không được ghi đè evaluation report?",
        combined_query="Tại sao note nội bộ không được ghi đè evaluation report?",
        sub_queries=("Tại sao note nội bộ không được ghi đè evaluation report?",),
        fused_candidates=candidates,
        distinct_sources=(),
        pool_limit=8,
        top_k=8,
        min_score=0.0,
    )

    assert {passage.source_id for passage in batch.ranked_desc} >= {
        "note-conflict",
        "report-evaluation",
    }


@pytest.mark.asyncio
async def test_qdrant_knowledge_store_enables_native_idf_and_upgrades_existing_collection() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        # Pre-create a legacy collection WITHOUT Modifier.IDF to verify automatic in-place upgrade
        await qdrant.create_collection(
            collection_name="kb_legacy_no_idf",
            vectors_config={"dense": models.VectorParams(size=8, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )
        store = QdrantKnowledgeStore(
            qdrant,
            _UniformZeroDenseEmbedder(),
            collection_name="kb_legacy_no_idf",
        )
        # Index 6 documents sharing ubiquitous word "method", while only 1 has rare term "flashattention2"
        for idx in range(5):
            await store.upsert(
                KnowledgeDocumentInput(
                    space_id="sp-idf",
                    source_type="paper",
                    source_id=f"common-{idx}",
                    title=f"Common Paper {idx}",
                    content="method method method baseline experiment architecture evaluation",
                )
            )
        await store.upsert(
            KnowledgeDocumentInput(
                space_id="sp-idf",
                source_type="paper",
                source_id="rare-target",
                title="FlashAttention-2 Paper",
                content="method flashattention2 tiled io-aware exact attention",
            )
        )

        col_info = await qdrant.get_collection("kb_legacy_no_idf")
        sparse_params = (col_info.config.params.sparse_vectors or {}).get("sparse")
        assert sparse_params is not None
        assert sparse_params.modifier == models.Modifier.IDF

        # Despite `common-*` repeating "method" 3x (higher raw TF), native IDF promotes rare "flashattention2"
        hits = await store.search(
            space_id="sp-idf",
            query="method flashattention2",
            limit=3,
        )
        assert hits
        assert hits[0].source_id == "rare-target"
    finally:
        await qdrant.close()


@pytest.mark.asyncio
async def test_build_reranker_auto_derives_jina_cross_encoder_and_penalizes_bibliography() -> None:
    captured_payloads: list[dict[str, object]] = []
    captured_auth: list[str] = []

    def _mock_jina(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == "https://api.jina.ai/v1/rerank"
        captured_auth.append(req.headers.get("Authorization", ""))
        body = json.loads(req.content.decode("utf-8"))
        captured_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 0, "relevance_score": 0.90},
                    {"index": 1, "relevance_score": 0.72},
                ]
            },
            request=req,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_jina)) as client:
        cfg = RerankConfig(provider="auto", base_url="", api_key=SecretStr(""))
        reranker = build_reranker(
            cfg,
            allow_remote=True,
            http_client=client,
            embedding_base_url="https://api.jina.ai/v1",
            embedding_api_key="jina_test_secret_key",
        )
        assert isinstance(reranker, HttpCrossEncoderReranker)

        candidates = [
            KnowledgeHit(
                source_id="p1",
                source_type="paper",
                title="Paper 1",
                chunk_index=9,
                content=(
                    "[Document: Paper 1 | Section: References]\n"
                    "[1] Vaswani et al. Attention is all you need.\n"
                    "[2] Dao et al. FlashAttention.\n"
                    "[3] Kwon et al. PagedAttention."
                ),
                score=0.6,
                metadata={"section": "References"},
            ),
            KnowledgeHit(
                source_id="p1",
                source_type="paper",
                title="Paper 1",
                chunk_index=2,
                content="[Document: Paper 1 | Section: Method]\nPagedAttention cuts KV waste below 4%.",
                score=0.5,
                metadata={"section": "Method"},
            ),
        ]
        ranked = await reranker.rerank(
            "How much does PagedAttention cut KV waste?", candidates, top_k=2
        )

    assert captured_auth == ["Bearer jina_test_secret_key"]
    assert captured_payloads[0]["model"] == "jina-reranker-v2-base-multilingual"
    # Bibliography candidate (index 0, raw 0.90 * 0.45 = 0.405) ranks below actual Method section (0.72)
    assert ranked[0].chunk_index == 2
    assert ranked[0].rerank_score == pytest.approx(0.72)
    assert ranked[1].chunk_index == 9
    assert ranked[1].rerank_score == pytest.approx(0.90 * 0.45)

    # Local provider override forces zero-network LexicalHybridReranker even when Jina credentials exist
    forced_local = build_reranker(
        RerankConfig(provider="local"),
        allow_remote=True,
        embedding_base_url="https://api.jina.ai/v1",
        embedding_api_key="jina_test_secret_key",
    )
    assert isinstance(forced_local, LexicalHybridReranker)


@pytest.mark.asyncio
async def test_remote_reranker_opens_circuit_after_repeated_http_failures() -> None:
    calls = 0

    def _always_fails(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, request=req)

    candidates = [
        KnowledgeHit(
            source_id="p1",
            source_type="paper",
            content="A method passage.",
            score=0.5,
        )
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(_always_fails)) as client:
        reranker = HttpCrossEncoderReranker(
            base_url="https://rerank.example",
            http_client=client,
            failure_threshold=2,
            cooldown_seconds=60,
        )
        await reranker.rerank("method", candidates, top_k=1)
        await reranker.rerank("method", candidates, top_k=1)
        await reranker.rerank("method", candidates, top_k=1)

    assert calls == 2
    assert reranker.health_snapshot()["circuit_open"] is True


@pytest.mark.asyncio
async def test_remote_reranker_preserves_candidates_when_provider_returns_empty_results() -> None:
    def _empty_results(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []}, request=req)

    candidates = [
        KnowledgeHit(
            source_id="paper-resnet",
            source_type="paper",
            title="Deep Residual Learning",
            content="A residual block adds a shortcut identity connection.",
            score=0.75,
        )
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(_empty_results)) as client:
        reranker = HttpCrossEncoderReranker(
            base_url="https://rerank.example",
            http_client=client,
        )
        ranked = await reranker.rerank(
            "Residual block tạo shortcut connection như thế nào?", candidates, top_k=1
        )

    assert [item.source_id for item in ranked] == ["paper-resnet"]
    assert ranked[0].rerank_score > 0
    assert reranker.health_snapshot()["fallback_count"] == 1


def test_overview_keeps_document_order_and_relevance_order_as_separate_views() -> None:
    engine = RetrievalEngine(knowledge_store=object(), reranker=LexicalHybridReranker())
    passages = [
        KnowledgeHit(
            source_id="paper",
            source_type="paper",
            content="later but highly relevant",
            chunk_index=3,
            score=0.95,
        ),
        KnowledgeHit(
            source_id="paper",
            source_type="paper",
            content="first context chunk",
            chunk_index=1,
            score=0.50,
        ),
    ]
    batch = engine._build_overview_batch(
        [item for item in passages],
        distinct_sources=("paper",),
        sub_queries=("relevant",),
        top_k=2,
        min_score=0.0,
    )
    assert [item.chunk_index for item in batch.passages] == [1, 3]
    assert [item.chunk_index for item in batch.ranked_desc] == [3, 1]


@pytest.mark.asyncio
async def test_neighbor_chunk_window_expansion_stitches_same_section_and_blocks_cross_section() -> (
    None
):
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantKnowledgeStore(qdrant, _UniformZeroDenseEmbedder())
        await store.upsert(
            KnowledgeDocumentInput(
                space_id="sp-win",
                source_type="file",
                source_id="paper-table",
                title="Ablation Study",
                chunks=(
                    KnowledgeChunkInput(
                        chunk_index=0,
                        page=3,
                        content=(
                            "[Document: Ablation Study | Section: Experiments > Table 2]\n"
                            "Table 2 Setup: Batch size = 64, sequence length = 8192 on A100-80GB."
                        ),
                        metadata={
                            "section": "Experiments > Table 2",
                            "raw_content": "Table 2 Setup: Batch size = 64, sequence length = 8192 on A100-80GB.",
                        },
                    ),
                    KnowledgeChunkInput(
                        chunk_index=1,
                        page=3,
                        content=(
                            "[Document: Ablation Study | Section: Experiments > Table 2]\n"
                            "Proposed Kernel X achieves 184.5 TFLOPs throughput."
                        ),
                        metadata={
                            "section": "Experiments > Table 2",
                            "raw_content": "Proposed Kernel X achieves 184.5 TFLOPs throughput.",
                        },
                    ),
                    KnowledgeChunkInput(
                        chunk_index=2,
                        page=4,
                        content=(
                            "[Document: Ablation Study | Section: Experiments > Table 2]\n"
                            "Footnote: Throughput drops by 12% when causal masking is disabled."
                        ),
                        metadata={
                            "section": "Experiments > Table 2",
                            "raw_content": "Footnote: Throughput drops by 12% when causal masking is disabled.",
                        },
                    ),
                    KnowledgeChunkInput(
                        chunk_index=3,
                        page=5,
                        content=(
                            "[Document: Ablation Study | Section: References]\n"
                            "[1] Unrelated bibliography entry that must never be stitched."
                        ),
                        metadata={
                            "section": "References",
                            "raw_content": "[1] Unrelated bibliography entry that must never be stitched.",
                        },
                    ),
                ),
            )
        )

        class _AnchorOnlyReranker:
            async def rerank(
                self,
                query: str,
                candidates: Sequence[KnowledgeHit],
                *,
                top_k: int,
            ) -> list[RankedPassage]:
                del query, top_k
                # Select ONLY chunk_index=1 and chunk_index=2? Wait: select ONLY chunk_index=1 (top_k=1)
                # first to verify +-1 expansion stitches chunks 0, 1, 2 together!
                target = next(c for c in candidates if c.chunk_index == 1)
                return [RankedPassage.from_hit(target, rerank_score=0.93)]

        engine = RetrievalEngine(
            knowledge_store=store,
            reranker=_AnchorOnlyReranker(),
            default_top_k=1,
            default_min_score=0.05,
            full_context_max_tokens=0,
            neighbor_window=1,
            neighbor_max_anchors=2,
            neighbor_max_tokens=900,
        )
        batch = await engine.retrieve(
            RetrievalQuery(
                space_id="sp-win",
                primary_query="Kernel X 184.5 TFLOPs throughput",
            )
        )
        assert len(batch.ranked_desc) == 1
        top_passage = batch.ranked_desc[0]
        assert top_passage.chunk_index == 1
        assert top_passage.metadata["expanded_chunk_indices"] == [0, 1, 2]
        assert "Batch size = 64" in top_passage.content
        assert "184.5 TFLOPs" in top_passage.content
        assert "causal masking is disabled" in top_passage.content
        assert "Unrelated bibliography" not in top_passage.content

        # Citation snippet still highlights the exact anchor sentence rather than neighbor preamble
        cite = top_passage.to_citation()
        assert cite.page == 3
        assert "184.5 TFLOPs" in cite.snippet
        assert "Batch size = 64" not in cite.snippet

        # Now verify section boundary guard: anchor at chunk_index=2 must NOT pull chunk_index=3 (References)
        class _Chunk2Reranker:
            async def rerank(
                self,
                query: str,
                candidates: Sequence[KnowledgeHit],
                *,
                top_k: int,
            ) -> list[RankedPassage]:
                del query, top_k
                target = next(c for c in candidates if c.chunk_index == 2)
                return [RankedPassage.from_hit(target, rerank_score=0.91)]

        engine_boundary = RetrievalEngine(
            knowledge_store=store,
            reranker=_Chunk2Reranker(),
            default_top_k=1,
            default_min_score=0.05,
            full_context_max_tokens=0,
            neighbor_window=1,
        )
        boundary_batch = await engine_boundary.retrieve(
            RetrievalQuery(
                space_id="sp-win",
                primary_query="causal masking disabled",
            )
        )
        p2 = boundary_batch.ranked_desc[0]
        assert p2.metadata["expanded_chunk_indices"] == [1, 2]
        assert "Unrelated bibliography" not in p2.content
    finally:
        await qdrant.close()
