"""Tests for Step-3 Level-3.5: Intra-Doc OP-RAG, Document Outline/Section-Page Look-up, and SELF-ROUTE."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import AsyncQdrantClient

from ai.agents.rag.cache.redis import bump_corpus_version
from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage, RetrievalQuery
from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.capabilities.retrieval.reranker import LexicalHybridReranker
from ai.agents.rag.workflow.contracts import RagAgentConfig
from ai.agents.rag.workflow.graph import build_rag_graph
from ai.shared.contracts.knowledge import (
    KnowledgeChunkInput,
    KnowledgeDocumentInput,
    KnowledgeHit,
)
from ai.shared.persistence.knowledge import QdrantKnowledgeStore


class _UniformEmbedder:
    @property
    def dimensions(self) -> int:
        return 8

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


@pytest.mark.asyncio
async def test_intra_doc_op_rag_preserves_reading_order_while_multi_doc_keeps_u_shape() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantKnowledgeStore(qdrant, _UniformEmbedder())
        await store.upsert(
            KnowledgeDocumentInput(
                space_id="sp-op",
                source_type="file",
                source_id="paper-single",
                title="Single Paper",
                chunks=(
                    KnowledgeChunkInput(chunk_index=2, page=2, content="Step 1: Problem setup."),
                    KnowledgeChunkInput(chunk_index=5, page=4, content="Step 2: Equation proof."),
                    KnowledgeChunkInput(chunk_index=8, page=7, content="Step 3: Final metric 98%."),
                ),
            )
        )

        class _OutOfOrderReranker:
            async def rerank(
                self,
                query: str,
                candidates: Sequence[KnowledgeHit],
                *,
                top_k: int,
            ) -> list[RankedPassage]:
                del query, top_k
                scores = {8: 0.95, 2: 0.82, 5: 0.74}
                ranked = [
                    RankedPassage.from_hit(h, rerank_score=scores[h.chunk_index])
                    for h in candidates
                ]
                ranked.sort(key=lambda item: item.rerank_score, reverse=True)
                return ranked

        engine = RetrievalEngine(
            knowledge_store=store,
            reranker=_OutOfOrderReranker(),
            default_top_k=3,
            default_min_score=0.05,
            full_context_max_tokens=0,
            neighbor_window=0,
        )
        batch = await engine.retrieve(
            RetrievalQuery(space_id="sp-op", primary_query="final metric equation proof")
        )
        # Canonical ranked_desc preserves descending score order for [cite:1] mapping
        assert [p.chunk_index for p in batch.ranked_desc] == [8, 2, 5]
        # Intra-document OP-RAG presents `passages` in chronological chunk_index order!
        assert [p.chunk_index for p in batch.passages] == [2, 5, 8]
    finally:
        await qdrant.close()


@pytest.mark.asyncio
async def test_read_agent_document_outline_section_and_page_lookup() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantKnowledgeStore(qdrant, _UniformEmbedder())
        await store.upsert(
            KnowledgeDocumentInput(
                space_id="sp-read",
                source_type="file",
                source_id="paper-read",
                title="Deep Read Paper",
                chunks=(
                    KnowledgeChunkInput(
                        chunk_index=0,
                        page=1,
                        content="Introduction motivation and background.",
                        metadata={"section": "1. Introduction"},
                    ),
                    KnowledgeChunkInput(
                        chunk_index=1,
                        page=2,
                        content="Prior work overview.",
                        metadata={"section": "2. Related Work"},
                    ),
                    KnowledgeChunkInput(
                        chunk_index=2,
                        page=3,
                        content="Methodology part 1: Sparse routing formulation.",
                        metadata={"section": "3. Methodology"},
                    ),
                    KnowledgeChunkInput(
                        chunk_index=3,
                        page=3,
                        content="Methodology part 2: Dual-stage objective function.",
                        metadata={"section": "3. Methodology"},
                    ),
                    KnowledgeChunkInput(
                        chunk_index=4,
                        page=4,
                        content="Methodology part 3: Gradient checkpointing schedule.",
                        metadata={"section": "3. Methodology"},
                    ),
                    KnowledgeChunkInput(
                        chunk_index=5,
                        page=4,
                        content="Methodology implementation hyperparameters.",
                        metadata={"section": "3. Methodology > 3.1 Hyperparameters"},
                    ),
                    KnowledgeChunkInput(
                        chunk_index=6,
                        page=5,
                        content="Experiments achieve 95.4% accuracy on Benchmark Z.",
                        metadata={"section": "4. Experiments"},
                    ),
                ),
            )
        )

        engine = RetrievalEngine(
            knowledge_store=store,
            reranker=LexicalHybridReranker(),
            default_top_k=2,
            default_min_score=0.05,
            full_context_max_tokens=0,
        )

        # 1. Explicit bilingual Section Look-up ("mục Phương pháp" -> full "3. Methodology" + subsection)
        sec_batch = await engine.retrieve(
            RetrievalQuery(
                space_id="sp-read",
                primary_query="Giải thích chi tiết mục Phương pháp (Methodology)",
                source_ids=("paper-read",),
            )
        )
        assert [p.chunk_index for p in sec_batch.passages] == [2, 3, 4, 5]
        assert sec_batch.passages[0].metadata["self_route_mode"] == "section_lookup"
        assert "[Document Outline:" in sec_batch.passages[0].content
        assert "§3. Methodology (p.3-4)" in sec_batch.passages[0].content

        # 2. Explicit Page Look-up ("trang 5")
        page_batch = await engine.retrieve(
            RetrievalQuery(
                space_id="sp-read",
                primary_query="Nội dung trang 5 nói gì?",
                source_ids=("paper-read",),
            )
        )
        assert [p.chunk_index for p in page_batch.passages] == [6]
        assert page_batch.passages[0].metadata["self_route_mode"] == "page_lookup"
        assert "95.4%" in page_batch.passages[0].content
    finally:
        await qdrant.close()


@pytest.mark.asyncio
async def test_self_route_escalation_redis_cache_and_long_doc_section_fallback() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantKnowledgeStore(qdrant, _UniformEmbedder())
        # 12-chunk medium paper (~420 tokens total -> fits 12,000 token self_route budget)
        med_chunks = tuple(
            KnowledgeChunkInput(
                chunk_index=idx,
                page=(idx // 3) + 1,
                content=(
                    "Proposed HyperRouter sets batch_size=64 and learning_rate=3e-4. "
                    + ("extra context detail " * 12)
                    if idx == 4
                    else f"Paragraph {idx}: system design discussion and architectural notes "
                    + ("supporting text " * 12)
                ),
                metadata={"section": f"Section {idx // 4 + 1}"},
            )
            for idx in range(12)
        )
        await store.upsert(
            KnowledgeDocumentInput(
                space_id="sp-sr",
                source_type="file",
                source_id="med-paper",
                title="HyperRouter Paper",
                chunks=med_chunks,
            )
        )

        redis_kv: dict[str, str] = {}

        class _FakeRedis:
            async def get(self, key: str) -> str | None:
                return redis_kv.get(key)

            async def set(self, key: str, value: str, ex: int | None = None) -> bool:
                del ex
                redis_kv[key] = value
                return True

            async def incr(self, key: str) -> int:
                val = int(redis_kv.get(key, "0")) + 1
                redis_kv[key] = str(val)
                return val

        fake_redis = _FakeRedis()
        engine = RetrievalEngine(
            knowledge_store=store,
            reranker=LexicalHybridReranker(),
            default_top_k=3,
            default_min_score=0.05,
            full_context_max_tokens=0,
            neighbor_window=0,
            self_route_max_tokens=12_000,
            redis_client=fake_redis,
        )

        # Attempt 1 fast detail query -> ONLY top_k=3 chunks (does NOT dump all 12 chunks!)
        fast_batch = await engine.retrieve(
            RetrievalQuery(
                space_id="sp-sr",
                primary_query="HyperRouter batch_size learning_rate",
                source_ids=("med-paper",),
            )
        )
        assert len(fast_batch.passages) <= 3
        assert any("learning_rate=3e-4" in p.content for p in fast_batch.passages)

        # Ambiguous Attempt 1 in CRAG subgraph -> Attempt 2 triggers `SELF-ROUTE` full_doc_escalation!
        def _self_route_llm(inp: LanguageModelInput) -> AIMessage:
            msgs = list(inp) if isinstance(inp, list) else []
            first = msgs[0] if msgs else None
            last = msgs[-1] if msgs else None
            sys_text = str(first.content) if isinstance(first, BaseMessage) else ""
            user_text = str(last.content) if isinstance(last, BaseMessage) else ""
            if "precision query planner" in sys_text:
                return AIMessage(
                    content=(
                        '{"standalone_query": "Why does HyperRouter balance sections?", '
                        '"search_queries": ["HyperRouter architecture design"]}'
                    )
                )
            if "strict evidence sufficiency grader" in sys_text:
                if "[Document Outline:" in user_text:
                    return AIMessage(
                        content='{"sufficient": true, "confidence": "correct", "missing": "", "follow_up_queries": []}'
                    )
                return AIMessage(
                    content=(
                        '{"sufficient": false, "confidence": "ambiguous", '
                        '"missing": "Need holistic paper details", '
                        '"follow_up_queries": ["HyperRouter architecture notes"]}'
                    )
                )
            return AIMessage(
                content="HyperRouter uses batch_size=64 and learning_rate=3e-4 [[cite:1]]."
            )

        subgraph = build_rag_graph(
            RunnableLambda(_self_route_llm),
            engine,
            config=RagAgentConfig(
                max_attempts=2,
                enable_adaptive_routing=True,
                enable_semantic_grading=True,
            ),
        )
        out = await subgraph.ainvoke(
            {
                "query": "Why does HyperRouter balance sections and compare architectural trade-offs?",
                "space_id": "sp-sr",
                "source_ids": ("med-paper",),
                "query_prepared": True,
                "attempt": 0,
            }
        )
        assert out["attempt"] == 2
        assert len(out["passages"]) == 12
        assert [p.chunk_index for p in out["passages"]] == list(range(12))
        assert out["passages"][0].metadata["self_route_mode"] == "full_doc_escalation"
        # Redis SourceChunkCache cached the ordered source chunks under v0
        assert any(k.startswith("ai:rag:src_chunks:sp-sr:v0:med-paper") for k in redis_kv)

        # Corpus version bump cleanly rotates cache namespace to v1
        await bump_corpus_version(fake_redis, "sp-sr")
        await engine._source_chunk_cache.get_or_fetch(
            store, space_id="sp-sr", source_ids=("med-paper",)
        )
        assert any(k.startswith("ai:rag:src_chunks:sp-sr:v1:med-paper") for k in redis_kv)

        # Long document (> self_route_max_tokens) escalates by Section (`section_escalation`) within budget!
        tight_engine = RetrievalEngine(
            knowledge_store=store,
            reranker=LexicalHybridReranker(),
            default_top_k=1,
            default_min_score=0.05,
            full_context_max_tokens=0,
            neighbor_window=0,
            self_route_max_tokens=300,
        )
        sec_escalated = await tight_engine.retrieve(
            RetrievalQuery(
                space_id="sp-sr",
                primary_query="HyperRouter batch_size learning_rate",
                source_ids=("med-paper",),
                escalate_context=True,
            )
        )
        assert 1 <= len(sec_escalated.passages) < 12
        assert sec_escalated.passages[0].metadata["self_route_mode"] == "section_escalation"
    finally:
        await qdrant.close()
