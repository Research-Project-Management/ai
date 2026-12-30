"""Tests for Step-2 Level-3.0 CRAG 3-band grading, off-topic rejection, web escalation, and Adaptive Faithfulness."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from qdrant_client import AsyncQdrantClient

from ai.agents.rag.cache.service import RagResponseCache
from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage
from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.capabilities.retrieval.reranker import LexicalHybridReranker
from ai.agents.rag.entrypoint import build_rag_agent_definition
from ai.agents.rag.workflow.contracts import ABSTENTION_RESPONSE, RagAgentConfig
from ai.agents.rag.workflow.nodes.synthesize import build_synthesize_node
from ai.agents.rag.workflow.policies.confidence import (
    assess_passage_confidence,
    detect_faithfulness_risks,
)
from ai.agents.rag.workflow.policies.grading import AdaptiveEvidenceGrader, build_grader
from ai.agents.rag.workflow.policies.verification import (
    AdaptiveFaithfulnessVerifier,
    build_verifier,
)
from ai.orchestrator.graph import build_root_graph
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.knowledge import KnowledgeDocumentInput
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.embeddings import DeterministicHashEmbedder
from ai.shared.persistence.knowledge import QdrantKnowledgeStore


def _make_passage(content: str, *, score: float, chunk_index: int = 0) -> RankedPassage:
    return RankedPassage(
        source_id="doc-1",
        source_type="file",
        title="Attention Paper",
        content=content,
        rerank_score=score,
        retrieval_score=score,
        chunk_index=chunk_index,
        page=1,
    )


def test_assess_passage_confidence_three_crag_bands() -> None:
    assert assess_passage_confidence("quantum fidelity", []) == "incorrect"

    high = [_make_passage("Quantum resonator reaches 97.2% fidelity.", score=0.72)]
    assert assess_passage_confidence("quantum fidelity", high) == "correct"

    # Off-topic distractor: zero meaningful body overlap (synthetic header ignored).
    distractor = [
        _make_passage(
            "[Document: Culinary Recipe | Section: Soup]\nSparse routing cuts attention latency.",
            score=0.08,
        )
    ]
    assert assess_passage_confidence("traditional culinary soup recipe", distractor) == "ambiguous"

    # Lexical mismatch is ambiguous and must be adjudicated semantically.
    mid = [_make_passage("Cross-lingual semantic paraphrase without shared words.", score=0.28)]
    assert assess_passage_confidence("độ trễ suy luận giảm bao nhiêu", mid) == "ambiguous"

    full_context_distractor = [
        _make_passage(
            "The paper discusses a general introduction and unrelated background.",
            score=0.06,
        ).model_copy(update={"metadata": {"full_context_bypass": True}})
    ]
    assert (
        assess_passage_confidence("exact ablation accuracy", full_context_distractor) == "ambiguous"
    )


@pytest.mark.asyncio
async def test_answer_node_abstains_when_generation_provider_fails() -> None:
    class _FailingLlm:
        async def ainvoke(self, *_args: Any, **_kwargs: Any) -> AIMessage:
            raise RuntimeError("provider unavailable")

    node = build_synthesize_node(llm=_FailingLlm(), agent_config=RagAgentConfig())
    result = await node(
        {
            "query": "What is the exact result?",
            "standalone_query": "What is the exact result?",
            "ranked_desc": [_make_passage("The study reports a result.", score=0.8)],
            "passages": [_make_passage("The study reports a result.", score=0.8)],
            "abstain": False,
        },
        RunnableConfig(),
    )
    assert result["abstain"] is True
    assert result["draft_answer"] == ABSTENTION_RESPONSE
    assert result["generation_error"] == "RuntimeError"


@pytest.mark.asyncio
async def test_adaptive_grader_escalates_simple_ambiguous_queries_and_fast_paths_correct() -> None:
    llm_grader_calls = 0

    def _grader_llm(_inp: LanguageModelInput) -> AIMessage:
        nonlocal llm_grader_calls
        llm_grader_calls += 1
        return AIMessage(
            content=(
                '{"sufficient": false, "confidence": "ambiguous", '
                '"missing": "Missing exact learning rate schedule", '
                '"follow_up_queries": ["cosine annealing learning rate warmup"]}'
            )
        )

    cfg = RagAgentConfig(enable_adaptive_routing=True)
    grader = build_grader(RunnableLambda(_grader_llm), cfg)
    assert isinstance(grader, AdaptiveEvidenceGrader)

    # 1. High-confidence `correct` simple query -> 0 LLM grader calls
    fast_res = await grader.grade_for_complexity(
        complexity="simple",
        query="What is the warmup learning rate?",
        passages=[_make_passage("Warmup learning rate starts at 1e-4.", score=0.81)],
        attempt=1,
        config={},
    )
    assert fast_res.sufficient is True
    assert fast_res.effective_confidence == "correct"
    assert llm_grader_calls == 0

    # 2. Zero lexical overlap escalates to semantic grading.
    amb_res = await grader.grade_for_complexity(
        complexity="simple",
        query="What is the warmup learning rate?",
        passages=[_make_passage("We train with AdamW optimizer on 8 GPUs.", score=0.25)],
        attempt=1,
        config={},
    )
    assert amb_res.sufficient is False
    assert amb_res.effective_confidence == "ambiguous"
    assert amb_res.follow_up_queries == ("cosine annealing learning rate warmup",)
    assert llm_grader_calls == 1


@pytest.mark.asyncio
async def test_adaptive_faithfulness_verifier_catches_ungrounded_numbers_with_zero_overhead_when_clean() -> (
    None
):
    critic_calls = 0

    def _critic_llm(_inp: LanguageModelInput) -> AIMessage:
        nonlocal critic_calls
        critic_calls += 1
        return AIMessage(
            content=(
                '{"faithful": false, "issues": ["Hallucinated 99.8% accuracy not in evidence"], '
                '"revised_answer": "TitanEngine achieves 4.2ms p99 latency [[cite:1]]."}'
            )
        )

    verifier = build_verifier(
        RunnableLambda(_critic_llm),
        RagAgentConfig(enable_faithfulness_check=False, enable_adaptive_faithfulness=True),
    )
    assert isinstance(verifier, AdaptiveFaithfulnessVerifier)

    evidence = [_make_passage("TitanEngine achieves 4.2ms p99 latency on H100 GPUs.", score=0.88)]

    # Clean, well-cited answer with grounded numbers (`4.2`, `99`) -> 0 LLM critic calls!
    clean_res = await verifier.verify_for_context(
        query="What is TitanEngine latency?",
        answer="TitanEngine achieves 4.2ms p99 latency [[cite:1]].",
        passages=evidence,
        config={},
        crag_verdict="correct",
    )
    assert clean_res.faithful is True
    assert critic_calls == 0

    # Answer inventing an ungrounded metric (`99.8%`) -> triggers LLM critic and revises answer!
    risks = detect_faithfulness_risks(
        "TitanEngine achieves 4.2ms p99 latency and 99.8% accuracy [[cite:1]].",
        evidence,
    )
    assert "ungrounded_numeric_claim" in risks

    hallucinated_res = await verifier.verify_for_context(
        query="What is TitanEngine latency?",
        answer="TitanEngine achieves 4.2ms p99 latency and 99.8% accuracy [[cite:1]].",
        passages=evidence,
        config={},
        crag_verdict="correct",
    )
    assert critic_calls == 1
    assert hallucinated_res.faithful is False
    assert "99.8%" not in hallucinated_res.answer
    assert "4.2ms" in hallucinated_res.answer
    assert hallucinated_res.issues == ("Hallucinated 99.8% accuracy not in evidence",)


def test_adaptive_faithfulness_takes_precedence_over_full_check() -> None:
    verifier = build_verifier(
        RunnableLambda(lambda _inp: AIMessage(content='{"faithful": true}')),
        RagAgentConfig(enable_faithfulness_check=True, enable_adaptive_faithfulness=True),
    )
    assert isinstance(verifier, AdaptiveFaithfulnessVerifier)


@pytest.mark.asyncio
async def test_off_topic_distractor_triggers_crag_retry_abstains_and_escalates_to_web() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        store = QdrantKnowledgeStore(qdrant, DeterministicHashEmbedder(dimensions=64))
        await store.upsert(
            KnowledgeDocumentInput(
                space_id="sp-offtopic",
                source_type="file",
                source_id="ai-paper",
                title="Sparse Transformer Paper",
                content="Sparse transformer routing reduces attention latency by 42 percent.",
            )
        )
        # Note `default_min_score=0.05` (production default): LexicalHybridReranker gives 0.08 rank prior
        # to an off-topic passage, so it survives retrieval filtering and reaches CRAG grading!
        engine = RetrievalEngine(
            knowledge_store=store,
            reranker=LexicalHybridReranker(),
            default_min_score=0.05,
        )

        def _rag_llm(inp: LanguageModelInput) -> AIMessage:
            first = inp[0] if isinstance(inp, list) and inp else None
            sys_text = str(first.content) if isinstance(first, BaseMessage) else ""
            if "precision query planner" in sys_text:
                return AIMessage(
                    content=json.dumps(
                        {
                            "standalone_query": "công thức nấu phở bò truyền thống",
                            "search_queries": ["phở bò truyền thống thảo quả quế hồi"],
                        }
                    )
                )
            if "evidence sufficiency grader" in sys_text:
                return AIMessage(
                    content=json.dumps(
                        {
                            "sufficient": False,
                            "confidence": "incorrect",
                            "missing": "The retrieved passage is unrelated to the question.",
                            "follow_up_queries": [],
                        }
                    )
                )
            raise AssertionError("Generator LLM must NOT be called when evidence is insufficient!")

        rag_spec = build_rag_agent_definition(
            RunnableLambda(_rag_llm),
            engine,
            config=RagAgentConfig(
                max_attempts=2,
                enable_adaptive_routing=True,
                enable_adaptive_faithfulness=True,
            ),
        )

        # Standalone RAG execution without web scope: retries to Attempt 2, discards distractor, and abstains!
        direct_out = await rag_spec.handler(
            {"messages": [HumanMessage(content="Công thức nấu phở bò truyền thống?")]},
            {"configurable": {"space_id": "sp-offtopic", "space_type": "personal"}},
        )
        assert direct_out.artifacts["attempts"] == 2
        assert direct_out.artifacts["abstained"] is True
        assert direct_out.artifacts["evidence_verdict"] == "incorrect"
        assert direct_out.artifacts["escalate_to_web"] is True
        assert direct_out.content == ABSTENTION_RESPONSE
        assert direct_out.citations == ()

        # L2 cache must NOT store incorrect/ambiguous responses
        fake_redis_store: dict[str, str] = {}

        class _DictRedis:
            async def get(self, key: str) -> str | None:
                return fake_redis_store.get(key)

            async def set(self, key: str, val: str, ex: int | None = None) -> bool:
                del ex
                fake_redis_store[key] = val
                return True

        cache = RagResponseCache(_DictRedis())
        await cache.set(space_id="sp-offtopic", query="phở bò", output=direct_out)
        assert fake_redis_store == {}

        # Now run inside RootGraph with `search_mode: "web"`: CRAG `incorrect` deterministically escalates to web_search_agent!
        router_calls = 0

        def _orchestrator_llm(_inp: LanguageModelInput) -> AIMessage:
            nonlocal router_calls
            router_calls += 1
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "agent",
                        "targets": [
                            {
                                "agent": "rag_agent",
                                "instruction": "Công thức nấu phở bò truyền thống?",
                            }
                        ],
                        "needs_followup": False,
                    }
                )
            )

        async def _web_stub(_state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="web_search_agent",
                content="Phở bò truyền thống ninh xương ống với quế, hồi, thảo quả [[cite:1]].",
                citations=(
                    CitationItem(
                        source_id="https://example.org/pho",
                        title="Ẩm Thực Việt",
                        url="https://example.org/pho",
                    ),
                ),
                is_final=True,
            )

        root_graph = build_root_graph(
            default_llm=RunnableLambda(
                lambda _: AIMessage(
                    content="Phở bò truyền thống ninh xương ống với quế, hồi, thảo quả [[cite:1]]."
                )
            ),
            orchestrator_llm=RunnableLambda(_orchestrator_llm),
            registry=AgentRegistry(
                [
                    rag_spec,
                    AgentDefinition(
                        name="web_search_agent",
                        description="Web search",
                        handler=_web_stub,
                        air_gapped=True,
                    ),
                ]
            ),
        )
        with bind_delegation_token("jwt-ok"):
            res: dict[str, Any] = await root_graph.ainvoke(
                {
                    "messages": [HumanMessage(content="Công thức nấu phở bò truyền thống?")],
                    "context": {"space_id": "sp-offtopic", "search_mode": "web"},
                },
                config={
                    "configurable": {"space_id": "sp-offtopic", "space_type": "personal"}
                },
            )
        assert router_calls == 1
        assert res["route"] == "rag_agent->web_search_agent"
        assert "thảo quả" in res["final_response"]
    finally:
        await qdrant.close()
