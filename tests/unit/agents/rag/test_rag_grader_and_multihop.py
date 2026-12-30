"""Unit tests for EvidenceGrader strategies and multi-hop CRAG refinement."""

from __future__ import annotations

import json
import re

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from qdrant_client import AsyncQdrantClient

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage, RetrievalQuery
from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.capabilities.retrieval.reranker import LexicalHybridReranker
from ai.agents.rag.workflow.contracts import RagAgentConfig
from ai.agents.rag.workflow.graph import build_rag_graph
from ai.agents.rag.workflow.policies.complexity import classify_complexity
from ai.agents.rag.workflow.policies.grading import (
    HeuristicGrader,
    LlmEvidenceGrader,
    _format_grade_input,
    build_grader,
)
from ai.agents.rag.workflow.policies.verification import (
    CitationVerifier,
    LlmFaithfulnessVerifier,
    build_verifier,
)
from ai.shared.contracts.knowledge import KnowledgeDocumentInput
from ai.shared.llm.embeddings import DeterministicHashEmbedder
from ai.shared.persistence.knowledge import QdrantKnowledgeStore


def _passage(source_id: str, chunk_index: int, content: str, score: float = 0.8) -> RankedPassage:
    return RankedPassage(
        source_id=source_id,
        source_type="note",
        title=source_id,
        content=content,
        rerank_score=score,
        retrieval_score=score,
        chunk_index=chunk_index,
    )


def _support_response(user_text: str) -> AIMessage:
    evidence_ids = re.findall(r"^(\S+) \| source=", user_text, re.MULTILINE)
    claim_ids = re.findall(r"^(claim-\d+): ", user_text, re.MULTILINE)
    return AIMessage(
        content=json.dumps(
            {
                "claims": [
                    {
                        "claim_id": claim_id,
                        "status": "supported",
                        "evidence_ids": evidence_ids,
                        "confidence": 0.95,
                    }
                    for claim_id in claim_ids
                ]
            }
        )
    )


async def test_heuristic_grader_and_factory() -> None:
    dummy_llm = RunnableLambda(lambda _: AIMessage(content="{}"))
    grader = build_grader(dummy_llm, RagAgentConfig(enable_semantic_grading=False, min_passages=2))
    assert isinstance(grader, HeuristicGrader)

    low = await grader.grade(query="q", passages=[_passage("d1", 0, "a")], attempt=1, config={})
    assert low.sufficient is False

    ok = await grader.grade(
        query="alpha",
        passages=[_passage("d1", 0, "alpha evidence"), _passage("d2", 0, "more alpha evidence")],
        attempt=1,
        config={},
    )
    assert ok.sufficient is True

    sem = build_grader(dummy_llm, RagAgentConfig(enable_semantic_grading=True))
    assert isinstance(sem, LlmEvidenceGrader)


async def test_llm_grader_parses_multihop_gap_and_falls_back_on_error() -> None:
    def _grader_llm(inp: LanguageModelInput) -> AIMessage:
        del inp
        return AIMessage(
            content=(
                '{"sufficient": false, "missing": "Need latency of Model B", '
                '"follow_up_queries": ["Model B latency benchmark", "Model B latency benchmark"]}'
            )
        )

    grader = LlmEvidenceGrader(llm=RunnableLambda(_grader_llm), max_queries=2)
    verdict = await grader.grade(
        query="Compare Model A and Model B latency",
        passages=[_passage("doc-a", 0, "Model A latency is 12ms.")],
        attempt=1,
        config={},
    )
    assert verdict.sufficient is False
    assert "Model B" in verdict.missing
    assert verdict.follow_up_queries == ("Model B latency benchmark",)

    def _failing_llm(inp: LanguageModelInput) -> AIMessage:
        del inp
        raise RuntimeError("provider timeout")

    fallback_grader = LlmEvidenceGrader(
        llm=RunnableLambda(_failing_llm),
        fallback=HeuristicGrader(min_passages=1),
    )
    fb_verdict = await fallback_grader.grade(
        query="Any",
        passages=[_passage("doc-a", 0, "Some content")],
        attempt=1,
        config={},
    )
    assert fb_verdict.sufficient is False

    class _RateLimitedError(RuntimeError):
        status_code = 429

    def _rate_limited_llm(inp: LanguageModelInput) -> AIMessage:
        del inp
        raise _RateLimitedError("window quota exceeded")

    rate_limited_grader = LlmEvidenceGrader(
        llm=RunnableLambda(_rate_limited_llm),
        fallback=HeuristicGrader(min_passages=1),
    )
    rate_limited_verdict = await rate_limited_grader.grade(
        query="Any",
        passages=[_passage("doc-a", 0, "Some content")],
        attempt=1,
        config={},
    )
    assert rate_limited_verdict.sufficient is False


async def test_llm_grader_downgrades_false_incorrect_for_lexically_relevant_evidence() -> None:
    grader = LlmEvidenceGrader(
        llm=RunnableLambda(
            lambda _inp: AIMessage(
                content=(
                    '{"sufficient": false, "confidence": "incorrect", '
                    '"missing": "cross-lingual wording", "follow_up_queries": []}'
                )
            )
        )
    )

    verdict = await grader.grade(
        query="Residual block shortcut connection",
        passages=[
            _passage(
                "paper-resnet",
                0,
                "A residual block adds the shortcut identity connection to the output.",
            )
        ],
        attempt=1,
        config={},
    )

    assert verdict.sufficient is False
    assert verdict.effective_confidence == "ambiguous"


async def test_multihop_subgraph_accumulates_evidence_across_hops() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantKnowledgeStore(qdrant, DeterministicHashEmbedder(dimensions=64))
        await store.upsert(
            KnowledgeDocumentInput(
                space_id="sp-mh",
                source_type="note",
                source_id="doc-alpha",
                title="Alpha Spec",
                content="Project Helios uses TitanEngine as its core inference engine.",
            )
        )
        await store.upsert(
            KnowledgeDocumentInput(
                space_id="sp-mh",
                source_type="note",
                source_id="doc-beta",
                title="TitanEngine Benchmarks",
                content="TitanEngine achieves 4.2ms p99 latency on H100 GPUs.",
            )
        )

        engine = RetrievalEngine(
            knowledge_store=store,
            reranker=LexicalHybridReranker(),
            default_top_k=1,
            default_min_score=0.05,
        )

        def _multihop_llm(inp: LanguageModelInput) -> AIMessage:
            msgs: list[BaseMessage] = list(inp)
            sys_text = str(msgs[0].content)
            user_text = str(msgs[-1].content)

            if "precision query planner" in sys_text:
                return AIMessage(
                    content=(
                        '{"standalone_query": "What is the p99 latency of Project Helios engine?", '
                        '"search_queries": ["Project Helios core inference engine"]}'
                    )
                )
            if "strict evidence sufficiency grader" in sys_text:
                if "4.2ms" in user_text:
                    return AIMessage(
                        content='{"sufficient": true, "missing": "", "follow_up_queries": []}'
                    )
                return AIMessage(
                    content=(
                        '{"sufficient": false, "missing": "Need p99 latency of TitanEngine", '
                        '"follow_up_queries": ["TitanEngine p99 latency H100"]}'
                    )
                )
            if "strict scientific claim-to-evidence assessor" in sys_text:
                return _support_response(user_text)
            return AIMessage(
                content="Project Helios uses TitanEngine [[cite:1]], which reaches 4.2ms p99 latency [[cite:2]]."
            )

        subgraph = build_rag_graph(
            RunnableLambda(_multihop_llm),
            engine,
            config=RagAgentConfig(
                max_attempts=2,
                min_passages=1,
                enable_semantic_grading=True,
            ),
        )
        out = await subgraph.ainvoke(
            {
                "query": "What is the p99 latency of Project Helios engine?",
                "space_id": "sp-mh",
                "attempt": 0,
            }
        )
        assert out["attempt"] == 2
        assert out["abstain"] is False
        assert "4.2ms" in out["final_answer"]
        cited_sources = {c.source_id for c in out["citations"]}
        assert cited_sources == {"doc-alpha", "doc-beta"}
    finally:
        await qdrant.close()


def test_adaptive_complexity_router() -> None:
    assert classify_complexity(query="What is the learning rate?") == "simple"
    assert classify_complexity(query="So sánh latency giữa Model A và Model B") == "complex"
    assert (
        classify_complexity(query="What is the score?", source_ids=("doc-1", "doc-2")) == "complex"
    )


async def test_citation_and_faithfulness_verifiers() -> None:
    passages = [_passage("doc-1", 0, "Latency is 4.2ms.")]
    cit = CitationVerifier()
    clean = await cit.verify(
        query="latency?",
        answer="Latency is 4.2ms [[cite:1]] and hallucinated [[cite:9]].",
        passages=passages,
        config={},
    )
    assert clean.faithful is False
    assert "[[cite:1]]" in clean.answer
    assert "[[cite:9]]" not in clean.answer

    def _critic_llm(inp: LanguageModelInput) -> AIMessage:
        del inp
        return AIMessage(
            content=(
                '{"faithful": false, "issues": ["Unverified 99% claim"], '
                '"revised_answer": "Latency is 4.2ms [[cite:1]]."}'
            )
        )

    verifier = build_verifier(
        RunnableLambda(_critic_llm),
        RagAgentConfig(enable_faithfulness_check=True),
    )
    assert isinstance(verifier, LlmFaithfulnessVerifier)
    res = await verifier.verify(
        query="latency?",
        answer="Latency is 4.2ms [[cite:1]] with 99% accuracy.",
        passages=passages,
        config={},
    )
    assert res.faithful is False
    assert res.answer == "Latency is 4.2ms [[cite:1]]."

    class _RateLimitedError(RuntimeError):
        status_code = 429

    def _rate_limited_critic(inp: LanguageModelInput) -> AIMessage:
        del inp
        raise _RateLimitedError("window quota exceeded")

    degraded_verifier = LlmFaithfulnessVerifier(
        llm=RunnableLambda(_rate_limited_critic),
        fallback=CitationVerifier(),
    )
    degraded = await degraded_verifier.verify(
        query="latency?",
        answer="Latency is 4.2ms [[cite:1]].",
        passages=passages,
        config={},
    )
    assert degraded.faithful is False
    assert "faithfulness_verifier_unavailable" in degraded.issues


async def test_short_doc_overview_bypass_preserves_reading_order() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantKnowledgeStore(qdrant, DeterministicHashEmbedder(dimensions=64))
        from ai.shared.contracts.knowledge import KnowledgeChunkInput

        await store.upsert(
            KnowledgeDocumentInput(
                space_id="sp-ov",
                source_type="file",
                source_id="paper-1",
                title="Deep Research Paper",
                chunks=(
                    KnowledgeChunkInput(
                        chunk_index=0, content="Section 1: Abstract and Motivation."
                    ),
                    KnowledgeChunkInput(chunk_index=1, content="Section 2: Proposed Method."),
                    KnowledgeChunkInput(
                        chunk_index=2, content="Section 3: Conclusion and Future Work."
                    ),
                ),
            )
        )
        engine = RetrievalEngine(
            knowledge_store=store,
            reranker=LexicalHybridReranker(),
            default_top_k=1,
            default_min_score=0.5,
        )
        batch = await engine.retrieve(
            RetrievalQuery(
                space_id="sp-ov",
                primary_query="Hãy tóm tắt bài báo này",
                source_ids=("paper-1",),
            )
        )
        assert [p.chunk_index for p in batch.passages] == [0, 1, 2]
    finally:
        await qdrant.close()


def test_pdf_parser_rejoins_academic_hyphenated_line_breaks() -> None:
    from ai.agents.rag.capabilities.ingestion.parsers import (
        _normalize_academic_markdown,
    )

    raw = "Sparse trans-\nformer architec-\nture cuts latency.\n\n\n\nNext section."
    assert _normalize_academic_markdown(raw) == (
        "Sparse transformer architecture cuts latency.\n\nNext section."
    )


async def test_coverage_matrix_rescues_missing_attached_source_in_crag_round_two() -> None:
    from ai.agents.rag.capabilities.retrieval.coverage_matrix import (
        RetrievalCoverageMatrix,
    )

    passages_attempt_1 = [
        _passage("doc-a", 0, "Paper Alpha reports 12ms latency."),
    ]
    matrix = RetrievalCoverageMatrix.from_passages(
        passages_attempt_1,
        scoped_source_ids=("doc-a", "doc-b"),
        sub_queries=("Paper Alpha latency",),
    )
    assert matrix.missing_sources == ("doc-b",)

    grade_input = _format_grade_input(
        "Compare latency across attached papers",
        passages_attempt_1,
        max_passages=5,
        coverage_matrix=matrix,
        scoped_source_titles=("Paper Alpha", "Paper Beta Quantization"),
    )
    assert "Scoped attached document(s): Paper Alpha, Paper Beta Quantization" in grade_input
    assert "Missing attached sources (0 passages): doc-b (Paper Beta Quantization)" in grade_input
    assert "Thin attached sources (below quota): doc-a (Paper Alpha)" in grade_input

    heuristic = HeuristicGrader(min_passages=1, max_queries=2)
    h_r1 = await heuristic.grade(
        query="Compare latency",
        passages=passages_attempt_1,
        attempt=1,
        config={},
        coverage_matrix=matrix,
        scoped_source_titles=("Paper Alpha", "Paper Beta Quantization"),
    )
    assert h_r1.sufficient is False
    assert "doc-b" in h_r1.missing
    assert any("Paper Beta Quantization" in q for q in h_r1.follow_up_queries)

    # Attempt 2 with heuristic grader does not loop infinitely
    h_r2 = await heuristic.grade(
        query="Compare latency",
        passages=passages_attempt_1,
        attempt=2,
        config={},
        coverage_matrix=matrix,
        scoped_source_titles=("Paper Alpha", "Paper Beta Quantization"),
    )
    assert h_r2.sufficient is False

    # End-to-end subgraph: Attempt 1 misses doc-b due to narrow query; CRAG Round 2 rescues doc-b
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantKnowledgeStore(qdrant, DeterministicHashEmbedder(dimensions=64))
        await store.upsert(
            KnowledgeDocumentInput(
                space_id="sp-rescue",
                source_type="file",
                source_id="doc-a",
                title="Helios Routing Paper",
                content="Helios sparse routing achieves 3.9ms latency on H100.",
            )
        )
        await store.upsert(
            KnowledgeDocumentInput(
                space_id="sp-rescue",
                source_type="file",
                source_id="doc-b",
                title="Zephyr Quantization Paper",
                content="Zephyr KV quantization cuts memory footprint by 4.1x.",
            )
        )
        engine = RetrievalEngine(
            knowledge_store=store,
            reranker=LexicalHybridReranker(),
            default_top_k=6,
            default_min_score=0.32,
        )

        def _rescue_llm(inp: LanguageModelInput) -> AIMessage:
            msgs: list[BaseMessage] = list(inp)
            sys_text = str(msgs[0].content)
            user_text = str(msgs[-1].content)
            if "precision query planner" in sys_text:
                return AIMessage(
                    content=(
                        '{"standalone_query": "Compare Helios and Zephyr", '
                        '"search_queries": ["Helios sparse routing H100"]}'
                    )
                )
            if "strict scientific claim-to-evidence assessor" in sys_text:
                return _support_response(user_text)
            return AIMessage(
                content=(
                    "Helios achieves 3.9ms latency [[cite:1]] while Zephyr cuts memory 4.1x [[cite:2]]."
                )
            )

        subgraph = build_rag_graph(
            RunnableLambda(_rescue_llm),
            engine,
            config=RagAgentConfig(max_attempts=2, min_passages=1, enable_semantic_grading=False),
        )
        out = await subgraph.ainvoke(
            {
                "query": "Compare both attached papers",
                "space_id": "sp-rescue",
                "source_ids": ("doc-a", "doc-b"),
                "scoped_source_titles": (
                    "Helios Routing Paper",
                    "Zephyr KV quantization memory",
                ),
                "attempt": 0,
            }
        )
        assert out["attempt"] == 2
        # Ambiguous evidence may reach generation, but an invalid verifier
        # response must still fail closed rather than publish an unverified answer.
        assert out["abstain"] is True
        assert out["grounding_status"] == "unsupported"
        assert out["citations"] == []
    finally:
        await qdrant.close()
