"""Planner node implementation for the orchestration pipeline."""

from collections.abc import Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.context.resolve import latest_user_query
from ai.orchestrator.governance.control.round import format_round_signature
from ai.orchestrator.governance.routing import PolicyContext
from ai.orchestrator.governance.run import DEFAULT_GOVERNANCE_RUN, GovernanceRun
from ai.orchestrator.pipeline.supervisor.delegation import (
    apply_required_requests,
    build_delegation_plan,
    intake_handoff_requests,
)
from ai.orchestrator.runtime import RuntimeController
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.contracts.harness import HarnessTelemetry
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.topology import infer_topology
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState

_DOMAIN_AGENT_ALIASES: dict[str, tuple[str, ...]] = {
    "library": ("library", "rag", "web_search"),
    "literature": ("library", "rag", "web_search"),
    "experiment": ("experiment",),
    "manuscript": ("editor",),
    "editor": ("editor",),
    "project": ("project",),
    "project_management": ("project",),
}

runtime_controller = RuntimeController()


def advance_planned_stages(
    *, decision: RouteDecision, prior_remaining: Sequence[Sequence[str]] = ()
) -> list[list[str]]:
    """Compute remaining stages after dispatching the current route targets."""
    if decision.mode != "agent" or not decision.targets:
        return []
    dispatched = {target.agent for target in decision.targets}
    source = [list(stage) for stage in (decision.planned_stages or prior_remaining) if stage]
    remaining: list[list[str]] = []
    consuming_head = True
    for stage in source:
        if consuming_head:
            leftover = [agent for agent in stage if agent not in dispatched]
            if not leftover:
                continue
            consuming_head = False
            remaining.append(leftover)
            continue
        remaining.append(stage)
    return remaining


def _required_domain_stages(
    domains: tuple[str, ...], registry: AgentRegistry
) -> tuple[tuple[str, ...], ...]:
    """Materialize a conservative domain-to-agent stage plan from the registry."""
    stages: list[tuple[str, ...]] = []
    used: set[str] = set()
    for domain in domains:
        aliases = _DOMAIN_AGENT_ALIASES.get(domain.lower(), (domain.lower(),))
        match = next(
            (
                definition.name
                for definition in registry.definitions
                if definition.name not in used
                and any(
                    alias in definition.name.lower() or alias in definition.description.lower()
                    for alias in aliases
                )
            ),
            None,
        )
        if match is not None:
            stages.append((match,))
            used.add(match)
    return tuple(stages)


def _enforce_classified_stage_plan(
    decision: RouteDecision,
    *,
    classification: object,
    registry: AgentRegistry,
    prior_outputs: list[Any],
    remaining_stages: Any,
) -> RouteDecision:
    """Keep multi-domain execution from synthesizing before required agents finish."""
    if classification is None:
        return decision
    task = getattr(classification, "task", None)
    execution = getattr(classification, "constraints", None)
    domains = tuple(getattr(task, "domains", ()) or ())
    if execution is None or not bool(getattr(classification, "requires_agent", False)) or len(domains) < 2:
        return decision
    planned = tuple(tuple(stage) for stage in (remaining_stages or ()))
    if not planned and not prior_outputs:
        planned = _required_domain_stages(domains, registry)
        if execution.topology == "parallel" and planned:
            planned = (tuple(agent for stage in planned for agent in stage),)
    if not planned:
        return decision
    head = planned[0]
    if decision.mode == "agent" and {target.agent for target in decision.targets} == set(head):
        return decision.model_copy(update={"planned_stages": planned, "needs_followup": True})
    targets = tuple(
        AgentTaskAssignment(
            agent=agent,
            instruction=(
                f"Complete the requested {domains[index] if index < len(domains) else 'workflow'} "
                "stage using only verified context and return structured evidence."
            ),
        )
        for index, agent in enumerate(head)
    )
    return RouteDecision(
        mode="agent",
        disposition=execution.disposition,
        topology=execution.topology,
        response_tier="standard",
        targets=targets,
        needs_followup=True,
        planned_stages=planned,
        plan_summary="Execute every classified domain stage before synthesis.",
        reasoning="deterministic classified-domain stage guard",
        risk_level=execution.risk_level,
        requires_approval=execution.requires_approval,
    )


async def supervise(
    owner: Any,
    state: WorkflowState,
    config: RunnableConfig,
    *,
    skip_pre_route: bool = False,
    governance: GovernanceRun = DEFAULT_GOVERNANCE_RUN,
) -> dict[str, Any]:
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
        route = "->".join(prev_rounds) if prev_rounds else "answer"
        return {
            "round_count": current_round,
            # ``execution_next`` is a one-hop result from the previous
            # execution graph.  Clear it before planning a new round so an
            # old ``supervisor`` marker cannot bypass the newly selected
            # answer/agent route.
            "execution_next": "",
            "routing_decision": RouteDecision(
                mode="agent" if prior_outputs else "answer",
                status="blocked" if prior_outputs else "ready",
                reasoning=f"run budget exceeded: {budget_decision.reason}",
            ),
            "plan_summary": state.get("plan_summary", ""),
            "remaining_stages": (),
            "executed_rounds": prev_rounds,
            "route": route,
            "harness_profile": profile,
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

    pre_routed = None if skip_pre_route else owner._harness.pre_route(policy_ctx, config=config)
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
    decision = governance.authorize_route(
        decision,
        execution=classification.constraints if classification else None,
        request_context=req_ctx,
        classification=classification,
        registry=authorized_registry,
    )
    handoff_requests = intake_handoff_requests(
        state.get("blackboard") or (),
        registry=authorized_registry,
    )
    decision = apply_required_requests(decision, handoff_requests)
    decision = governance.authorize_route(
        decision,
        execution=classification.constraints if classification else None,
        request_context=req_ctx,
        classification=classification,
        registry=authorized_registry,
    )
    decision = _enforce_classified_stage_plan(
        decision,
        classification=classification,
        registry=authorized_registry,
        prior_outputs=prior_outputs,
        remaining_stages=state.get("remaining_stages"),
    )
    if was_adjusted:
        policy_adjusted = 1

    prev_rounds = list(state.get("executed_rounds") or [])
    prior_remaining = state.get("remaining_stages") or ()
    prev_decision = state.get("routing_decision")
    if decision.mode == "agent" and decision.targets:
        if owner._harness.is_duplicate_round(
            decision,
            prev_decision,
            remaining_stages=prior_remaining,
            verification_feedback=str(state.get("verification_feedback") or ""),
            config=config,
        ):
            decision = RouteDecision(
                mode="agent",
                status="blocked",
                reasoning="identical specialist assignment already executed",
            )
        else:
            prev_rounds.append(format_round_signature(decision.targets))
    route = "->".join(prev_rounds) if prev_rounds else "answer"
    decision = decision.model_copy(
        update={
            "topology": infer_topology(
                mode=decision.mode,
                targets=decision.targets,
                planned_stages=decision.planned_stages,
            )
        }
    )
    plan_summary = decision.plan_summary or state.get("plan_summary", "")
    remaining_stages = advance_planned_stages(
        decision=decision,
        prior_remaining=state.get("remaining_stages") or (),
    )
    delegation_plan = build_delegation_plan(decision, objective=latest_query)

    updates: dict[str, Any] = {
        "round_count": current_round,
        # This field is consumed by the root graph immediately after the
        # private execution graph returns; it must never survive into the next
        # supervisor planning cycle.
        "execution_next": "",
        "routing_decision": decision,
        "plan_summary": plan_summary,
        "remaining_stages": remaining_stages,
        "delegation_plan": delegation_plan.model_dump(mode="json") if delegation_plan else None,
        "executed_rounds": prev_rounds,
        "route": route,
        "harness_profile": profile,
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
    runtime_phase = (
        "dispatched" if decision.mode == "agent" and decision.targets else "synthesizing"
    )
    if runtime_snapshot is not None and runtime_phase == "dispatched":
        # A replan normally arrives from ``round_completed``.  Some execution
        # paths can re-enter the supervisor while the runtime marker is still
        # ``running`` (for example a custom specialist registry that returns a
        # follow-up immediately).  Close that in-flight round before starting
        # the next planning phase; never bypass the runtime transition graph.
        transition_phases = {
            "running": ("collecting", "round_completed", "planning"),
            "collecting": ("round_completed", "planning"),
            "round_completed": ("planning",),
            "synthesizing": ("planning",),
        }
        for phase in transition_phases.get(runtime_snapshot.phase, ()):
            runtime_snapshot, transition_event = runtime_controller.advance(
                runtime_snapshot,
                run_id=runtime_snapshot.run_id,
                phase=phase,
                sequence=len(state.get("runtime_events") or ()) + len(runtime_events) + 1,
                round_index=current_round,
                reason="closing the previous round before replanning"
                if phase != "planning"
                else "a follow-up round is required",
            )
            runtime_events.append(transition_event)
    snapshot, event = runtime_controller.advance(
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
