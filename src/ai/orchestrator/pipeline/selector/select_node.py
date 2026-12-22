"""Selector node and deterministic workflow selection before LLM planning."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.harness.engine import MultiAgentHarness
from ai.harness.governance.policy import PolicyContext
from ai.orchestrator.context.builder import latest_user_query
from ai.orchestrator.governance.admission import (
    apply_classification_to_routing,
    is_blocking_clarification,
)
from ai.orchestrator.governance.lifecycle import routing_event
from ai.orchestrator.governance.route_eligibility import enforce_route_eligibility
from ai.orchestrator.runtime.round import build_delegation_plan
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.contracts.harness import HarnessProfile, HarnessTelemetry
from ai.shared.contracts.routing.decision import RouteDecision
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
    context_hint = request_context.get("intent_hint") if isinstance(request_context, dict) else None
    intent_hint = str(state.get("intent_hint") or context_hint or "").strip()
    policy_context = PolicyContext(
        query=latest_user_query(state.get("messages", [])),
        request_context=request_context,
        prior_outputs=state.get("agent_outputs", []),
        registry=authorized_registry,
        intent_hint=intent_hint or None,
        has_delegation_token=has_token,
    )
    classification = state.get("classification_result")
    if classification is not None and is_blocking_clarification(classification):
        decision = apply_classification_to_routing(
            RouteDecision(
                mode="direct",
                response_tier="standard",
                reasoning="input admission requires clarification before routing",
            ),
            classification.execution,
        )
        return {
            "routing_decision": decision,
            "route": "direct",
            "harness_profile": profile,
            "selector_delegated": False,
            "harness_telemetry": HarnessTelemetry(
                llm_hops=0,
                pre_route_bypasses=1,
                policy_adjustments=0,
            ),
            "governance_events": [
                routing_event(state, decision, policy_ids=("classification_clarify",))
            ],
        }
    if isinstance(request_context, dict) and request_context.get("grounding_required") is True:
        scope = str(request_context.get("evidence_scope") or "space").strip().lower()
        agent = "web_search_agent" if scope == "web" else "rag_agent"
        query = latest_user_query(state.get("messages", []))
        assignment = AgentTaskAssignment(
            agent=agent,
            instruction=query,
            task_id="grounding-required",
            source_ids=tuple(request_context.get("document_ids") or ()),
        )
        decision = RouteDecision(
            mode="delegate",
            disposition="workflow",
            topology="single",
            response_tier="standard",
            targets=(assignment,),
            plan_summary=f"grounding_required:{agent}",
            reasoning="deterministic evidence contract requires specialist retrieval",
        )
        decision = apply_classification_to_routing(
            decision,
            classification.execution if classification else None,
        )
        decision = enforce_route_eligibility(
            decision,
            request_context=request_context,
            classification=classification,
            registry=authorized_registry,
        )
        agent = ",".join(target.agent for target in decision.targets) or "direct"
        return {
            "routing_decision": decision,
            "route": agent,
            "harness_profile": profile,
            "selector_delegated": False,
            "harness_telemetry": HarnessTelemetry(
                llm_hops=0,
                pre_route_bypasses=1,
                policy_adjustments=0,
            ),
            "governance_events": [
                routing_event(state, decision, policy_ids=("grounding_required",))
            ],
        }
    if classification is not None and classification.execution.execution_mode == "delegate":
        return {
            "harness_profile": profile,
            "selector_delegated": False,
            "governance_events": [routing_event(state, None, deferred=True)],
        }
    decision = harness.pre_route(policy_context, config=config)
    if decision is None:
        return {
            "harness_profile": profile,
            "selector_delegated": False,
            "governance_events": [routing_event(state, None, deferred=True)],
        }
    decision, was_adjusted = harness.intercept_plan(decision, policy_context, config=config)
    decision = apply_classification_to_routing(
        decision,
        classification.execution if classification else None,
    )
    decision = enforce_route_eligibility(
        decision,
        request_context=request_context,
        classification=classification,
        registry=authorized_registry,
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


def select(
    *,
    state: WorkflowState,
    config: RunnableConfig,
    harness: Any,
    registry: AgentRegistry,
    profile: HarnessProfile,
) -> dict[str, Any]:
    """Select a deterministic route before the LLM planner runs."""
    return select_deterministic_route(
        state=state,
        config=config,
        harness=harness,
        registry=registry,
        profile=profile,
    )


def materialize_plan(state: WorkflowState) -> dict[str, Any]:
    """Materialize the selected route as a delegation plan."""
    decision = state.get("routing_decision")
    if decision is None:
        return {}
    plan = build_delegation_plan(
        decision,
        objective=latest_user_query(state.get("messages", [])),
    )
    return {"delegation_plan": plan.model_dump(mode="json") if plan else None}


__all__ = ["materialize_plan", "select", "select_deterministic_route"]
