"""Specialist worker dispatch, round synchronization, and output normalization."""

from __future__ import annotations

from typing import Any

from langgraph.types import Send

from ai.harness.engine import MultiAgentHarness
from ai.orchestrator.context.select import scope_agent_context
from ai.orchestrator.handoff.pipeline import (
    build_cross_turn_handoff,
    build_delegation_requests,
    build_worker_handoff,
)
from ai.orchestrator.pipeline.execution.round import (
    planned_targets,
    record_round_updates,
    state_plan_completion_status,
)
from ai.shared.contracts.agents.handoff import AgentHandoff
from ai.shared.contracts.agents.invocation import project_agent_state
from ai.shared.contracts.agents.registry import AgentName, AgentRegistry
from ai.shared.contracts.control_plane import (
    ContextSelectionMode,
    FanoutMode,
    ReplanMode,
)
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.research import ResearchTask
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState

_PEER_FINDINGS_AGENTS = frozenset(
    {AgentName.EDITOR, AgentName.LIBRARY, AgentName.PROJECT, AgentName.EXPERIMENT}
)


class AgentRunner:
    """Run domain agents, synchronize their round, and decide whether to replan."""

    def __init__(
        self,
        *,
        registry: AgentRegistry,
        harness: MultiAgentHarness,
        max_rounds: int,
        max_turn_tokens: int | None = None,
        context_selection_mode: ContextSelectionMode = "scoped",
    ) -> None:
        self._registry = registry
        self._harness = harness
        self._max_rounds = max_rounds
        self._max_turn_tokens = max_turn_tokens
        self._context_selection_mode: ContextSelectionMode = context_selection_mode

    @staticmethod
    def _latest_round_has_unresolved(state: WorkflowState) -> bool:
        outputs = state.get("agent_outputs") or ()
        if not outputs:
            return False
        executed = state.get("executed_rounds") or ()
        last_spec = executed[-1] if executed else ""
        batch_len = max(1, len([part for part in last_spec.split(",") if part.strip()]))
        return any(bool(o.artifacts.get("unresolved_questions")) for o in outputs[-batch_len:])

    def dispatch(
        self,
        state: WorkflowState,
        profile: HarnessProfile,
        *,
        fanout_mode: FanoutMode = "planned",
    ) -> str | list[Send]:
        """Fan out `Send` commands to selected specialist slices, or route to direct/synthesizer."""
        decision = state.get("routing_decision")
        targets = planned_targets(state)
        if fanout_mode == "single_target":
            targets = targets[:1]
        if decision is None or decision.mode != "agent" or not targets:
            prior_outputs = state.get("agent_outputs") or ()
            if (
                decision is not None
                and decision.mode == "answer"
                and any(bool(o.artifacts.get("unresolved_questions")) for o in prior_outputs)
            ):
                return "answer"
            return "synthesizer" if prior_outputs else "answer"

        entries = state.get("blackboard") or ()
        ledger = state.get("entity_ledger") or ()
        raw_ctx = state.get("context")
        airgap_ctx, _ = self._harness.project_worker_context(
            raw_ctx,
            target_is_air_gapped=True,
            airgap_enabled=profile.scope_airgap,
        )
        airgap_outputs = (
            [
                o
                for o in (state.get("agent_outputs") or ())
                if (s := self._registry.get(o.agent)) is not None and s.air_gapped
            ]
            if profile.scope_airgap
            else []
        )
        dispatched: list[Send] = []
        # The root orchestrator owns the user-visible answer stream.  A specialist
        # may still call its model with the normal graph config, but its synthesis
        # must stay out of the SSE channel because the root synthesizer can run
        # immediately afterwards (and would otherwise duplicate the answer).
        allow_streaming = False
        for target in targets:
            spec = self._registry.get(target.agent)
            is_air_gapped = bool(spec is not None and spec.air_gapped)
            handoff, _ = build_worker_handoff(
                entries,
                target_is_air_gapped=is_air_gapped,
                include_prose=(target.agent not in _PEER_FINDINGS_AGENTS),
                enabled=profile.handoff_blackboard,
                airgap_enabled=profile.scope_airgap,
            )
            if not handoff and ledger:
                handoff = build_cross_turn_handoff(
                    ledger,
                    target_is_air_gapped=is_air_gapped,
                    enabled=profile.handoff_blackboard,
                    airgap_enabled=profile.scope_airgap,
                )
            handoff_contract = (
                AgentHandoff(
                    task_id=target.task_id or f"{target.agent}-task-{len(dispatched) + 1}",
                    source_agent="orchestrator",
                    target_agent=target.agent,
                    status="in_progress",
                    output=handoff,
                    confidence=1.0,
                    delegation_requests=build_delegation_requests(
                        entries,
                        target_is_air_gapped=is_air_gapped,
                        airgap_enabled=profile.scope_airgap,
                    ),
                )
                if handoff
                else None
            )
            context_scope = scope_agent_context(
                raw_ctx,
                target.agent,
                task_id=target.task_id,
                plan=state.get("context_plan"),
                mode=self._context_selection_mode,
            )
            base_context = context_scope.get("values") or {}
            request_id = str((raw_ctx or {}).get("request_id") or "").strip()
            research_task = ResearchTask(
                task_id=target.task_id or f"{target.agent}-task-{len(dispatched) + 1}",
                request_id=request_id or "orchestrator:request",
                agent=target.agent,
                objective=target.instruction,
                status="running",
                source_ids=target.source_ids,
                target_urls=target.target_urls,
                read_scope=target.source_ids,
                write_scope=target.target_urls,
            )
            projected_state = project_agent_state(
                state,
                active_agent=target.agent,
                active_task_id=target.task_id,
                active_source_ids=target.source_ids,
                active_target_urls=target.target_urls,
                active_instruction=target.instruction,
                research_task=research_task,
                handoff=handoff_contract,
                context_scope=context_scope,
                context=airgap_ctx if is_air_gapped and profile.scope_airgap else base_context,
                agent_outputs=(
                    airgap_outputs
                    if is_air_gapped and profile.scope_airgap
                    else list(state.get("agent_outputs") or ())
                ),
            )
            slice_state: dict[str, Any] = {
                **projected_state,
                "agent_streaming_allowed": allow_streaming,
            }
            dispatched.append(Send(target.agent, slice_state))
        return dispatched

    def terminate_round(self, state: WorkflowState, profile: HarnessProfile) -> dict[str, Any]:
        """Record structured Blackboard entries and air-gap telemetry after specialist completion."""
        return record_round_updates(
            state,
            profile=profile,
            harness=self._harness,
            registry=self._registry,
        )

    def route_after_round(
        self,
        state: WorkflowState,
        profile: HarnessProfile,
        *,
        replan_mode: ReplanMode = "enabled",
    ) -> str:
        """Continue to next supervisor round on planned stages, escalation, or reactive fallback."""
        decision = state.get("routing_decision")
        current_round = state.get("round_count", 1)
        if current_round >= self._max_rounds:
            return "synthesizer"
        if self._max_turn_tokens is not None:
            usage = state.get("usage")
            if isinstance(usage, RunUsage) and usage.total_tokens >= self._max_turn_tokens:
                return "synthesizer"
        if current_round == 1 and self._latest_round_has_unresolved(state):
            return "supervisor"
        # ``needs_followup`` is an explicit planner contract: the supervisor
        # must get another turn even when the current delegation plan is
        # empty. The max-round guard above still bounds repeated follow-ups.
        if decision is not None and decision.needs_followup:
            return "supervisor"
        # A blocked supervisor decision is terminal for the current execution
        # path.  Re-entering the supervisor while the old delegation plan is
        # still marked pending causes an unbounded supervisor -> execution
        # loop, especially after a clarification round.
        if decision is None or not decision.targets:
            return "synthesizer"
        if decision.status == "blocked":
            return "synthesizer"
        plan_status = state_plan_completion_status(state)
        if profile.execution_governor and plan_status in {"pending", "failed"}:
            return "supervisor"
        if state.get("remaining_stages"):
            return "supervisor"
        if replan_mode == "enabled" and self._harness.should_replan_after_round(
            prior_outputs=state.get("agent_outputs") or (),
            executed_rounds=state.get("executed_rounds") or (),
            request_context=state.get("context"),
            registry=self._registry,
            airgap_enabled=profile.scope_airgap,
            governor_enabled=profile.execution_governor,
        ):
            return "supervisor"
        return "synthesizer"


__all__ = ["AgentRunner"]
