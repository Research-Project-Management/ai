"""Graph adapter for bounded context planning."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.context.planner import ContextPlanner, default_context_plan
from ai.shared.contracts.control_plane import ContextPlanningMode
from ai.shared.contracts.workflow.state import WorkflowState

logger = logging.getLogger(__name__)


async def plan_context(
    state: WorkflowState,
    config: RunnableConfig,
    *,
    planner: ContextPlanner | None,
    mode: ContextPlanningMode = "adaptive",
) -> dict[str, Any]:
    """Plan the bounded context window, falling back to deterministic selection."""
    envelope = state.get("input_envelope")
    if envelope is None:
        return {"context_plan": None}
    available_keys: Sequence[str] = tuple((state.get("context") or {}).keys())
    classification = state.get("classification_result")
    intent_hint = envelope.request_context.get("intent_hint")
    explicit_direct = isinstance(intent_hint, str) and intent_hint.strip().lower() in {
        "direct",
        "answer",
        "library_agent",
        "rag_agent",
        "web_search_agent",
        "project_agent",
        "experiment_agent",
        "editor_agent",
    }
    if explicit_direct or (
        classification is not None
        and classification.execution.execution_mode == "direct"
        and classification.execution.disposition == "direct"
    ):
        return {
            "context_plan": default_context_plan(
                available_keys=available_keys, classification=classification
            )
        }
    if mode == "default" or planner is None:
        return {
            "context_plan": default_context_plan(
                available_keys=available_keys, classification=classification
            )
        }
    try:
        plan = await planner.plan(
            envelope,
            config,
            classification=classification,
            classification_context=state.get("classification_context"),
            available_keys=available_keys,
        )
    except (RuntimeError, TypeError, ValueError) as exc:
        logger.warning("LLM context planning failed; using bounded default: %s", exc)
        plan = default_context_plan(available_keys=available_keys, classification=classification)
    return {"context_plan": plan}


__all__ = ["plan_context"]
