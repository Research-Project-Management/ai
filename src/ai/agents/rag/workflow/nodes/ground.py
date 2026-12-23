"""Ground node for `rag_agent`: verify faithfulness, link claims to evidence, and build citations."""

from __future__ import annotations

from typing import Any, cast

from langchain_core.runnables import RunnableConfig

from ai.agents.rag.workflow.contracts import RagAgentConfig
from ai.agents.rag.workflow.nodes.assess_support import build_assess_support_node
from ai.agents.rag.workflow.nodes.build_citations import build_citations_node
from ai.agents.rag.workflow.nodes.extract_claims import build_extract_claims_node
from ai.agents.rag.workflow.nodes.link_evidence import build_link_evidence_node
from ai.agents.rag.workflow.nodes.verify_answer import build_verify_answer_node
from ai.agents.rag.workflow.policies.verification import AnswerVerifier
from ai.agents.rag.workflow.state import RagState
from ai.shared.llm.factory import ChatRunnable


def build_ground_node(
    *,
    llm: ChatRunnable,
    verifier: AnswerVerifier,
    agent_config: RagAgentConfig,
):
    """Build the composite grounding node (verify -> extract -> link -> assess -> cite)."""
    verify_step = build_verify_answer_node(verifier=verifier, agent_config=agent_config)
    extract_step = build_extract_claims_node()
    link_step = build_link_evidence_node()
    assess_step = build_assess_support_node(llm=llm)
    cite_step = build_citations_node()

    async def ground(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        merged: dict[str, Any] = dict(state)
        updates: dict[str, Any] = {}
        for step in (verify_step, extract_step, link_step, assess_step, cite_step):
            delta = await step(cast(RagState, merged), config)
            merged.update(delta)
            updates.update(delta)
        return updates

    return ground


__all__ = ["build_ground_node"]
