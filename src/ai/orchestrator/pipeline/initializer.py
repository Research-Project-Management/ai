"""Initializer node implementation for the orchestration pipeline."""

import logging
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.context.builder import build_workflow_context
from ai.orchestrator.context.planning import plan_request_context
from ai.orchestrator.context.policy import resolve_turn_budget
from ai.orchestrator.pipeline.execution.runners.tools import resolve_space_id
from ai.shared.contracts.memory import memory_to_prompt_dict
from ai.shared.contracts.workflow.state import (
    RESET_AGENT_OUTPUTS,
    RESET_BLACKBOARD,
    RESET_GOVERNANCE_EVENTS,
    RESET_HARNESS_TELEMETRY,
    RESET_RUN_USAGE,
    WorkflowState,
)
from ai.shared.contracts.workflow.state_defaults import workflow_state_defaults
from ai.shared.workflow.lifecycle import advance_runtime

logger = logging.getLogger(__name__)


async def initialize(owner: Any, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
    """Reset transient turn accumulators and optionally enrich space preferences."""
    thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
    run_id = str(config.get("run_id") or thread_id or "workflow")
    owner._answer_runner.invalidate_thread(thread_id)

    profile = owner._harness.resolve_profile(config)
    updates: dict[str, Any] = {
        **workflow_state_defaults(state),
        "agent_outputs": RESET_AGENT_OUTPUTS,
        "blackboard": RESET_BLACKBOARD,
        "harness_telemetry": RESET_HARNESS_TELEMETRY,
        "harness_profile": profile,
        "peer_findings_enabled": profile.handoff_blackboard,
        "planner_delegated": False,
        "verification_feedback": "",
        "verification_retries": 0,
        "citations": [],
        "artifacts": {},
        "usage": RESET_RUN_USAGE,
        "runtime_events": [],
        "governance_events": RESET_GOVERNANCE_EVENTS,
        "final_response": "",
        "round_count": 0,
        "plan_summary": "",
        "remaining_stages": [],
        "delegation_plan": None,
        "routing_decision": None,
        "coordination_status": "bypass",
        "route": "",
        "execution_next": "",
        "executed_rounds": [],
        "todos": [],
        "tool_round": 0,
        "tool_messages": [],
        "selector_delegated": False,
        "classification_observation": {},
        "context_plan": None,
    }
    snapshot, event = advance_runtime(
        None,
        run_id=run_id,
        phase="planning",
        sequence=1,
        reason="request admitted and initialization completed",
    )
    updates["runtime_snapshot"] = snapshot
    updates["runtime_events"] = [event]
    raw_req_ctx = build_workflow_context(
        state.get("input_envelope"),
        existing=state.get("context"),
    )
    updates["context"] = raw_req_ctx
    space_id = resolve_space_id(state, config)
    if space_id and owner._space_memory is not None:
        raw_ctx = dict(raw_req_ctx)
        if "space_memory" not in raw_ctx:
            try:
                entries = await owner._space_memory.list(space_id, limit=12)
                if entries:
                    raw_ctx["space_memory"] = memory_to_prompt_dict(entries)
                    updates["context"] = raw_ctx
            except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                logger.debug("Long-term store preference lookup skipped: %s", exc)

    # Context planning is request preflight. It must be available to every route,
    # but it must not be coupled to input classification or rerun during replans.
    updates["context_plan"] = await plan_request_context(
        envelope=state.get("input_envelope"),
        context=updates.get("context"),
        config=config,
        planner=owner._context_planner,
        mode=owner._context_planning_mode,
    )

    messages = state.get("messages") or ()
    if messages:
        next_summary = await owner._harness.compact_turn_history(
            owner._compactor,
            messages,
            existing=state.get("session_summary"),
            config=config,
            budget=resolve_turn_budget(state),
        )
        if next_summary is not None:
            updates["session_summary"] = next_summary
    return updates


__all__ = ["initialize"]
