"""Planner node implementation for the orchestration pipeline."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.harness.governance.governor import format_round_signature
from ai.harness.governance.policy import PolicyContext
from ai.orchestrator.governance.routing import apply_classification_to_routing
from ai.orchestrator.pipeline.planner.delegation import build_delegation_plan
from ai.orchestrator.pipeline.planner.query import latest_user_query
from ai.orchestrator.pipeline.planner.stages import advance_planned_stages
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.contracts.harness import HarnessTelemetry
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.workflow.runtime import advance_runtime


async def supervise(owner: Any, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
    """Plan round routing via zero-LLM pre-router or Supervisor `RoutePlanner`."""
    profile = owner._active_profile(state, config)
    current_round = state.get("round_count", 0) + 1
    hint = (state.get("intent_hint") or "").strip()
    latest_query = latest_user_query(state.get("messages", []))
    req_ctx = state.get("context")
    prior_outputs = state.get("agent_outputs", [])
    has_token = bool(get_delegation_token())
    router_usage = RunUsage()

    budget_decision = owner._harness.check_run_budget(state.get("usage"), config=config)
    if not budget_decision.allow_continue:
        prev_rounds = list(state.get("executed_rounds") or [])
        route = "->".join(prev_rounds) if prev_rounds else "direct"
        return {
            "round_count": current_round,
            "routing_decision": RouteDecision(
                mode="synthesize" if prior_outputs else "direct",
                reasoning=f"run budget exceeded: {budget_decision.reason}",
            ),
            "plan_summary": state.get("plan_summary", ""),
            "remaining_stages": (),
            "executed_rounds": prev_rounds,
            "route": route,
            "harness_profile": profile,
            "peer_findings_enabled": profile.handoff_blackboard,
            "planner_delegated": False,
            "verification_feedback": "",
            "harness_telemetry": HarnessTelemetry(
                llm_hops=0,
                pre_route_bypasses=1,
                policy_adjustments=0,
            ),
        }

    authorized_registry = owner._harness.prepare_planner_registry(
        owner._registry,
        req_ctx,
        has_delegation_token=has_token,
        config=config,
    )
    policy_ctx = PolicyContext(
        query=latest_query,
        request_context=req_ctx,
        prior_outputs=prior_outputs,
        registry=authorized_registry,
        intent_hint=hint or None,
        has_delegation_token=has_token,
    )

    pre_routed = owner._harness.pre_route(policy_ctx, config=config)
    llm_hops = 0
    pre_bypasses = 0
    policy_adjusted = 0
    used_planner_llm = False

    if pre_routed is not None:
        decision = pre_routed
        pre_bypasses = 1
    else:
        planner_state = {**state, "round_count": current_round}
        decision, router_usage = await owner._planner.plan(
            planner_state,
            authorized_registry,
            config,
        )
        llm_hops = 1
        used_planner_llm = True

    decision, was_adjusted = owner._harness.intercept_plan(
        decision,
        policy_ctx,
        config=config,
    )
    classification = state.get("classification_result")
    decision = apply_classification_to_routing(
        decision,
        classification.execution if classification else None,
    )
    if was_adjusted:
        policy_adjusted = 1

    prev_rounds = list(state.get("executed_rounds") or [])
    prior_remaining = state.get("remaining_stages") or ()
    prev_decision = state.get("routing_decision")
    if decision.mode == "delegate" and decision.targets:
        if owner._harness.is_duplicate_round(
            decision,
            prev_decision,
            remaining_stages=prior_remaining,
            verification_feedback=str(state.get("verification_feedback") or ""),
            config=config,
        ):
            decision = RouteDecision(
                mode="synthesize",
                reasoning="identical specialist assignment already executed; synthesizing",
            )
        else:
            prev_rounds.append(format_round_signature(decision.targets))
    route = "->".join(prev_rounds) if prev_rounds else "direct"
    plan_summary = decision.plan_summary or state.get("plan_summary", "")
    remaining_stages = advance_planned_stages(
        decision=decision,
        prior_remaining=state.get("remaining_stages") or (),
    )
    delegation_plan = build_delegation_plan(decision, objective=latest_query)

    updates: dict[str, Any] = {
        "round_count": current_round,
        "routing_decision": decision,
        "plan_summary": plan_summary,
        "remaining_stages": remaining_stages,
        "delegation_plan": delegation_plan.model_dump(mode="json") if delegation_plan else None,
        "executed_rounds": prev_rounds,
        "route": route,
        "harness_profile": profile,
        "peer_findings_enabled": profile.handoff_blackboard,
        "planner_delegated": used_planner_llm and not was_adjusted,
        "verification_feedback": "",
        "harness_telemetry": HarnessTelemetry(
            llm_hops=llm_hops,
            pre_route_bypasses=pre_bypasses,
            policy_adjustments=policy_adjusted,
        ),
    }
    runtime_snapshot = state.get("runtime_snapshot")
    runtime_events = []
    runtime_phase = "dispatched" if decision.mode == "delegate" and decision.targets else "synthesizing"
    if runtime_snapshot is not None and runtime_phase == "dispatched" and runtime_snapshot.phase in {
        "round_completed",
        "synthesizing",
    }:
        runtime_snapshot, planning_event = advance_runtime(
            runtime_snapshot,
            run_id=runtime_snapshot.run_id,
            phase="planning",
            sequence=len(state.get("runtime_events") or ()) + 1,
            round_index=current_round,
            reason="a follow-up round is required",
        )
        runtime_events.append(planning_event)
    snapshot, event = advance_runtime(
        runtime_snapshot,
        run_id=(runtime_snapshot.run_id if runtime_snapshot is not None else "workflow"),
        phase=runtime_phase,
        sequence=len(state.get("runtime_events") or ()) + 1,
        round_index=current_round,
        reason="planner produced the next execution decision",
    )
    updates["runtime_snapshot"] = snapshot
    updates["runtime_events"] = [*runtime_events, event]
    if (
        router_usage.total_tokens > 0
        or router_usage.input_tokens > 0
        or router_usage.output_tokens > 0
    ):
        updates["usage"] = router_usage
    return updates



__all__ = ["supervise"]
