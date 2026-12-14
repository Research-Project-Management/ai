"""Deterministic workflow selection before LLM planning."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.harness.engine import MultiAgentHarness
from ai.harness.governance.policy import PolicyContext
from ai.orchestrator.governance.lifecycle import routing_event
from ai.orchestrator.governance.routing import apply_classification_to_routing
from ai.orchestrator.pipeline.planner.query import latest_user_query
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.contracts.harness import HarnessProfile, HarnessTelemetry
from ai.shared.contracts.workflow.state import WorkflowState


def select_deterministic_route(
    *,
    state: WorkflowState,
    config: RunnableConfig,
    harness: MultiAgentHarness,
    registry: AgentRegistry,
    profile: HarnessProfile,
) -> dict[str, Any]:
    """Return a route when policy can decide without an LLM; otherwise fall through."""
    request_context = state.get("context")
    has_token = bool(get_delegation_token())
    authorized_registry = harness.prepare_planner_registry(
        registry,
        request_context,
        has_delegation_token=has_token,
        config=config,
    )
    policy_context = PolicyContext(
        query=latest_user_query(state.get("messages", [])),
        request_context=request_context,
        prior_outputs=state.get("agent_outputs", []),
        registry=authorized_registry,
        intent_hint=(state.get("intent_hint") or "").strip() or None,
        has_delegation_token=has_token,
    )
    decision = harness.pre_route(policy_context, config=config)
    if decision is None:
        return {
            "harness_profile": profile,
            "selector_delegated": False,
            "governance_events": [routing_event(state, None, deferred=True)],
        }
    decision, was_adjusted = harness.intercept_plan(decision, policy_context, config=config)
    classification = state.get("classification_result")
    decision = apply_classification_to_routing(
        decision,
        classification.execution if classification else None,
    )
    targets = tuple(target.agent for target in decision.targets)
    route = ",".join(targets) if targets else "direct"
    return {
        "routing_decision": decision,
        "route": route,
        "harness_profile": profile,
        "selector_delegated": not was_adjusted,
        "harness_telemetry": HarnessTelemetry(
            llm_hops=0,
            pre_route_bypasses=1,
            policy_adjustments=int(was_adjusted),
        ),
        "governance_events": [
            routing_event(
                state,
                decision,
                policy_ids=("pre_route", "route_intercept") if was_adjusted else ("pre_route",),
            )
        ],
    }


__all__ = ["select_deterministic_route"]
