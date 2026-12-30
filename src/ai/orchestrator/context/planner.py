"""LLM-first context planning with deterministic policy bounding."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.context.planning_prompt import (
    build_context_planning_messages,
)
from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
)
from ai.shared.contracts.reception import InputEnvelope
from ai.shared.contracts.workflow.context_plan import ContextPlan
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object


class ContextPlanner(Protocol):
    """Provider that plans the minimum context needed for one workflow turn."""

    async def plan(
        self,
        envelope: InputEnvelope,
        config: RunnableConfig,
        *,
        classification: ClassificationResult | None,
        classification_context: ClassificationContext | None,
        available_keys: Sequence[str],
    ) -> ContextPlan: ...


def normalize_context_plan_payload(payload: dict[str, object]) -> dict[str, object]:
    """Keep provider-produced context budgets inside the validated contract."""
    raw_limit = payload.get("max_context_chars")
    if isinstance(raw_limit, (int, float)) and raw_limit < 1_000:
        return {**payload, "max_context_chars": 1_000}
    return payload


class LLMContextPlanner:
    """Use an LLM to identify relevant context without granting it access rights."""

    def __init__(self, llm: ChatRunnable) -> None:
        self._llm = llm

    async def plan(
        self,
        envelope: InputEnvelope,
        config: RunnableConfig,
        *,
        classification: ClassificationResult | None,
        classification_context: ClassificationContext | None,
        available_keys: Sequence[str],
    ) -> ContextPlan:
        latest_request = next(
            (
                message.content.strip()
                for message in reversed(envelope.messages)
                if message.role == "user"
            ),
            "",
        )
        response = await self._llm.ainvoke(
            build_context_planning_messages(
                available_keys=tuple(available_keys),
                classification=classification,
                classification_context=classification_context,
                latest_request=latest_request,
            ),
            config=config,
        )
        payload = parse_json_object(extract_text(response.content))
        if payload is None:
            raise ValueError("context planner returned no JSON object")
        payload = normalize_context_plan_payload(payload)
        return bound_context_plan(
            ContextPlan.model_validate(payload), available_keys=available_keys
        )


def default_context_plan(
    *,
    available_keys: Sequence[str],
    classification: ClassificationResult | None = None,
) -> ContextPlan:
    """Build a safe minimum plan when semantic planning is unavailable."""

    available = set(available_keys)
    required = tuple(
        key for key in ("active_topic", "current_artifact", "space_constraints") if key in available
    )
    optional = tuple(
        key
        for key in ("space_memory", "attached_sources", "external_sources", "target_urls")
        if key in available
    )
    evidence = ("deterministic_context_plan",)
    if classification is not None:
        evidence = (*evidence, f"intent:{classification.task.intent}")
    return ContextPlan(
        required_keys=required,
        optional_keys=optional,
        confidence=0.5,
        evidence=evidence,
    )


def bound_context_plan(plan: ContextPlan, *, available_keys: Sequence[str]) -> ContextPlan:
    """Remove unavailable keys and cap the LLM proposal before runtime use."""

    available = set(available_keys)
    required = tuple(dict.fromkeys(key for key in plan.required_keys if key in available))
    optional = tuple(
        dict.fromkeys(key for key in plan.optional_keys if key in available and key not in required)
    )
    agent_keys = {
        agent: tuple(dict.fromkeys(key for key in keys if key in available))
        for agent, keys in plan.agent_keys.items()
    }
    return plan.model_copy(
        update={"required_keys": required, "optional_keys": optional, "agent_keys": agent_keys}
    )


__all__ = [
    "ContextPlanner",
    "LLMContextPlanner",
    "bound_context_plan",
    "default_context_plan",
    "normalize_context_plan_payload",
]
