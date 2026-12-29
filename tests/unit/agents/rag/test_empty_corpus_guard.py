from typing import Any, cast

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda

from ai.agents.rag.entrypoint import build_rag_agent_definition
from ai.agents.rag.workflow.contracts import ABSTENTION_RESPONSE, RagAgentConfig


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
        {"configurable": {"space_id": "empty-space"}},
    )

    assert result.content == ABSTENTION_RESPONSE
    assert result.artifacts["corpus_ready"] is False
    assert result.artifacts["abstained"] is True
