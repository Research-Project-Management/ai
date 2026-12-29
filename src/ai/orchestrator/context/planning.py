"""Request-wide context planning at the orchestration preflight seam."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.context.context_planner import ContextPlanner, default_context_plan
from ai.shared.contracts.control_plane import ContextPlanningMode
from ai.shared.contracts.reception import InputEnvelope
from ai.shared.contracts.workflow.context_plan import ContextPlan

logger = logging.getLogger(__name__)

_DIRECT_INTENTS = frozenset(
    {
        "answer",
        "library_agent",
        "rag_agent",
        "web_search_agent",
        "project_agent",
        "experiment_agent",
        "editor_agent",
    }
)


async def plan_request_context(
    *,
    envelope: InputEnvelope | None,
    context: Mapping[str, Any] | None,
    config: RunnableConfig,
    planner: ContextPlanner | None,
    mode: ContextPlanningMode = "adaptive",
) -> ContextPlan | None:
    """Return one bounded context plan for the complete workflow turn.

    This seam deliberately runs before classification. Context selection is a
    request concern shared by every route; it is not a classifier side effect and
    must not be repeated when the supervisor replans.
    """
    if envelope is None:
        return None

    available_keys: Sequence[str] = tuple((context or {}).keys())
    intent_hint = envelope.request_context.get("intent_hint")
    if isinstance(intent_hint, str) and intent_hint.strip().lower() in _DIRECT_INTENTS:
        return default_context_plan(available_keys=available_keys)
    if mode == "default" or planner is None:
        return default_context_plan(available_keys=available_keys)

    try:
        return await planner.plan(
            envelope,
            config,
            classification=None,
            classification_context=None,
            available_keys=available_keys,
        )
    except (RuntimeError, TypeError, ValueError) as exc:
        logger.warning("Context planning failed; using bounded default: %s", exc)
        return default_context_plan(available_keys=available_keys)


__all__ = ["plan_request_context"]
