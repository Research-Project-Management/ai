"""Deterministic fast-path routing before LLM planning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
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
from ai.orchestrator.pipeline.supervisor.delegation import build_delegation_plan
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.contracts.classification import ClassificationResult
from ai.shared.contracts.harness import HarnessProfile, HarnessTelemetry
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.topology import infer_topology
from ai.shared.contracts.workflow.state import WorkflowState


@dataclass(frozen=True, slots=True)
class _RouteContext:
    state: WorkflowState
    config: RunnableConfig
    harness: MultiAgentHarness
    registry: AgentRegistry
    request_context: Any
    classification: ClassificationResult | None
    policy_context: PolicyContext


@dataclass(frozen=True, slots=True)
class _RouteMatch:
    decision: RouteDecision | None = None
    policy_ids: tuple[str, ...] = ()
    was_adjusted: bool = False
    delegated: bool = False
    enforce_eligibility: bool = True
    deferred: bool = False


_RouteRule = Callable[[_RouteContext], _RouteMatch | None]


def _route_blocking_clarification(ctx: _RouteContext) -> _RouteMatch | None:
    if ctx.classification is None or not is_blocking_clarification(ctx.classification):
        return None
    decision = RouteDecision(
        mode="answer",
        topology="single",
        response_tier="standard",
        reasoning="input admission requires clarification before routing",
    )
    return _RouteMatch(
        decision=decision,
        policy_ids=("classification_clarify",),
        enforce_eligibility=False,
    )


def _route_grounding_required(ctx: _RouteContext) -> _RouteMatch | None:
    if (
        not isinstance(ctx.request_context, dict)
        or ctx.request_context.get("grounding_required") is not True
    ):
        return None
    scope = str(ctx.request_context.get("evidence_scope") or "space").strip().lower()
    agent = "web_search_agent" if scope == "web" else "rag_agent"
    assignment = AgentTaskAssignment(
        agent=agent,
        instruction=latest_user_query(ctx.state.get("messages", [])),
        task_id="grounding-required",
        source_ids=tuple(ctx.request_context.get("document_ids") or ()),
    )
    decision = RouteDecision(
        mode="agent",
        disposition="workflow",
        topology="single",
        response_tier="standard",
        targets=(assignment,),
        plan_summary=f"grounding_required:{agent}",
        reasoning="deterministic evidence contract requires specialist retrieval",
    )
    return _RouteMatch(decision=decision, policy_ids=("grounding_required",))


def _route_delegate_to_planner(ctx: _RouteContext) -> _RouteMatch | None:
    if ctx.classification is not None and ctx.classification.requires_agent:
        return _RouteMatch(deferred=True)
    return None


def _route_explicit_intent_hint(ctx: _RouteContext) -> _RouteMatch | None:
    """Honor an API-provided specialist hint before invoking planner inference."""
    request_context = ctx.request_context
    raw_hint = request_context.get("intent_hint") if isinstance(request_context, dict) else None
    hint = str(raw_hint or ctx.state.get("intent_hint") or "").strip().lower()
    if hint in {"", "answer"}:
        return None
    if hint not in ctx.registry.names:
        return None
    assignment = AgentTaskAssignment(
        agent=hint,
        instruction=latest_user_query(ctx.state.get("messages", [])),
        task_id="explicit-intent-hint",
        source_ids=tuple(request_context.get("document_ids") or ())
        if isinstance(request_context, dict)
        else (),
    )
    return _RouteMatch(
        decision=RouteDecision(
            mode="agent",
            disposition="workflow",
            topology="single",
            response_tier="standard",
            targets=(assignment,),
            plan_summary=f"explicit_intent:{hint}",
            reasoning="API intent_hint selects the requested specialist",
        ),
        policy_ids=("explicit_intent_hint",),
    )


def _route_harness_pre_route(ctx: _RouteContext) -> _RouteMatch | None:
    decision = ctx.harness.pre_route(ctx.policy_context, config=ctx.config)
    if decision is None:
        return _RouteMatch(deferred=True)
    decision, was_adjusted = ctx.harness.intercept_plan(
        decision, ctx.policy_context, config=ctx.config
    )
    policy_ids = ("pre_route", "route_intercept") if was_adjusted else ("pre_route",)
    return _RouteMatch(
        decision=decision,
        policy_ids=policy_ids,
        was_adjusted=was_adjusted,
        delegated=not was_adjusted,
    )


_ROUTE_CHAIN: tuple[_RouteRule, ...] = (
    _route_blocking_clarification,
    _route_grounding_required,
    _route_explicit_intent_hint,
    _route_delegate_to_planner,
    _route_harness_pre_route,
)


def _finalize_route(
    ctx: _RouteContext,
    match: _RouteMatch,
    *,
    profile: HarnessProfile,
) -> dict[str, Any]:
    if match.deferred or match.decision is None:
        return {
            "harness_profile": profile,
            "selector_delegated": False,
            "governance_events": [routing_event(ctx.state, None, deferred=True)],
        }
    decision = apply_classification_to_routing(
        match.decision,
        ctx.classification.constraints if ctx.classification else None,
    )
    if match.enforce_eligibility:
        decision = enforce_route_eligibility(
            decision,
            request_context=ctx.request_context,
            classification=ctx.classification,
            registry=ctx.registry,
        )
    decision = decision.model_copy(
        update={
            "topology": infer_topology(
                mode=decision.mode,
                targets=decision.targets,
                planned_stages=decision.planned_stages,
            )
        }
    )
    targets = tuple(target.agent for target in decision.targets)
    route = ",".join(targets) if targets else "answer"
    return {
        "routing_decision": decision,
        "route": route,
        "harness_profile": profile,
        "selector_delegated": match.delegated,
        "harness_telemetry": HarnessTelemetry(
            llm_hops=0,
            pre_route_bypasses=1,
            policy_adjustments=int(match.was_adjusted),
        ),
        "governance_events": [routing_event(ctx.state, decision, policy_ids=match.policy_ids)],
    }


def fast_route(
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
    ctx = _RouteContext(
        state=state,
        config=config,
        harness=harness,
        registry=authorized_registry,
        request_context=request_context,
        classification=state.get("classification_result"),
        policy_context=policy_context,
    )
    for rule in _ROUTE_CHAIN:
        match = rule(ctx)
        if match is not None:
            return _finalize_route(ctx, match, profile=profile)
    return _finalize_route(ctx, _RouteMatch(deferred=True), profile=profile)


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


__all__ = ["fast_route", "materialize_plan"]
