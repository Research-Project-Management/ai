import time
from typing import Any, cast

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda

import ai.agents.rag.entrypoint as rag_entrypoint
from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.capabilities.retrieval.reranker import LexicalHybridReranker
from ai.agents.rag.entrypoint import build_rag_agent_definition
from ai.agents.rag.workflow.contracts import ABSTENTION_RESPONSE, RagAgentConfig
from ai.shared.resilience.deadline import deadline_from_config


class _UnusedKnowledgeStore:
    source_chunk_cache = None


async def test_rag_fails_fast_when_authoritative_corpus_is_empty() -> None:
    def _unexpected_llm(_: Any) -> Any:
        raise AssertionError("LLM must not run for an empty authoritative corpus")

    agent = build_rag_agent_definition(
        RunnableLambda(_unexpected_llm),
        cast(Any, _UnusedKnowledgeStore()),
        config=RagAgentConfig(timeout_seconds=1),
    )

    result = await agent.handler(
        {
            "messages": [HumanMessage(content="Phương pháp đánh giá là gì?")],
            "context": {"corpus_ready": False},
        },
        {"configurable": {"space_id": "empty-space", "space_type": "personal"}},
    )

    assert result.content == ABSTENTION_RESPONSE
    assert result.artifacts["corpus_ready"] is False
    assert result.artifacts["abstained"] is True


@pytest.mark.asyncio
async def test_rag_propagates_bounded_workflow_deadline_to_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _Graph:
        async def ainvoke(self, _state: Any, *, config: Any) -> dict[str, Any]:
            captured["config"] = config
            return {"final_answer": "ok", "citations": [], "abstain": False}

    monkeypatch.setattr(rag_entrypoint, "build_rag_graph", lambda *args, **kwargs: _Graph())
    engine = RetrievalEngine(knowledge_store=object(), reranker=LexicalHybridReranker())
    agent = build_rag_agent_definition(
        RunnableLambda(lambda _: None),
        engine,
        config=RagAgentConfig(timeout_seconds=2),
    )

    result = await agent.handler(
        {
            "messages": [HumanMessage(content="What is in the corpus?")],
            "context": {"corpus_ready": True},
        },
        {"configurable": {"space_id": "deadline-space", "space_type": "personal"}},
    )

    assert result.content == "ok"
    deadline = deadline_from_config(captured["config"])
    assert deadline is not None
    assert 0.0 < deadline - time.monotonic() <= 2.0
