"""Verify the final answer against retrieved evidence."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agents.rag.workflow.contracts import ABSTENTION_RESPONSE, RagAgentConfig
from ai.agents.rag.workflow.policies.verification import (
    AdaptiveFaithfulnessVerifier,
    AnswerVerifier,
)
from ai.agents.rag.workflow.state import RagState
from ai.shared.contracts.run_control import RunUsage


def build_verify_answer_node(*, verifier: AnswerVerifier, agent_config: RagAgentConfig):
    """Build the semantic answer-verification node."""
    del agent_config

    async def verify_answer(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        ranked = state.get("ranked_desc") or []
        answer = str(state.get("draft_answer") or "")
        if state.get("abstain", False) or not ranked:
            return {
                "final_answer": answer or ABSTENTION_RESPONSE,
                "abstain": True,
                "verified": True,
                "evidence_verdict": state.get("evidence_verdict") or "insufficient",
                "faithfulness_issues": [],
            }

        query = str(state.get("standalone_query") or state.get("query") or "")
        verdict = state.get("evidence_verdict") or "correct"
        if isinstance(verifier, AdaptiveFaithfulnessVerifier):
            result = await verifier.verify_for_context(
                query=query, answer=answer, passages=ranked, config=config, crag_verdict=verdict
            )
        else:
            result = await verifier.verify(
                query=query, answer=answer, passages=ranked, config=config
            )

        if not result.faithful:
            return {
                "final_answer": ABSTENTION_RESPONSE,
                "abstain": True,
                "verified": False,
                "evidence_verdict": "insufficient",
                "faithfulness_issues": list(result.issues),
                "usage": (state.get("usage") or RunUsage()).merge(result.usage),
            }
        return {
            "final_answer": result.answer,
            "abstain": False,
            "verified": result.faithful,
            "faithfulness_issues": list(result.issues),
            "usage": (state.get("usage") or RunUsage()).merge(result.usage),
        }

    return verify_answer
