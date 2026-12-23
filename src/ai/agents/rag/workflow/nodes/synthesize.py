"""Answer generation node for the RAG workflow."""

from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from openai import APIError

from ai.agents.rag.workflow.contracts import ABSTENTION_RESPONSE, RagAgentConfig
from ai.agents.rag.workflow.prompts import (
    build_grounded_answer_prompt,
    format_evidence_block,
)
from ai.agents.rag.workflow.state import RagState
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, strip_reasoning
from ai.shared.prompting.composer import build_prompt_message


def build_synthesize_node(*, llm: ChatRunnable, agent_config: RagAgentConfig):
    del agent_config

    async def answer(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        ranked = state.get("ranked_desc") or []
        if state.get("abstain", False) or not ranked:
            return {
                "draft_answer": ABSTENTION_RESPONSE,
                "abstain": True,
                "evidence_verdict": state.get("evidence_verdict") or "insufficient",
            }
        standalone = str(state.get("standalone_query") or state.get("query") or "")
        original = str(state.get("query") or "").strip()
        prompt_messages = [
            build_prompt_message(build_grounded_answer_prompt()),
            HumanMessage(
                content=format_evidence_block(
                    query=standalone,
                    original_query=original if original and original != standalone else None,
                    passages_repacked=state.get("passages") or [],
                    ranked_desc=ranked,
                )
            ),
        ]
        try:
            response = await llm.ainvoke(prompt_messages, config=config)
        except (APIError, RuntimeError, TimeoutError, ValueError, OSError) as exc:
            # Provider failure must degrade to an auditable abstention, not fail the whole agent turn.
            return {
                "draft_answer": ABSTENTION_RESPONSE,
                "abstain": True,
                "verified": True,
                "evidence_verdict": "insufficient",
                "generation_error": type(exc).__name__,
            }
        return {
            "draft_answer": strip_reasoning(extract_text(response.content)),
            "abstain": False,
            "evidence_verdict": state.get("evidence_verdict") or "correct",
            "usage": (state.get("usage") or RunUsage()).merge(RunUsage.from_message(response)),
        }

    return answer
