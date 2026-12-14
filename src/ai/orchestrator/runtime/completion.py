"""Completion decisions for bounded delegation plans."""

from __future__ import annotations

from typing import Literal

from ai.orchestrator.contracts.delegation_plan import DelegationPlan
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.workflow.state import WorkflowState

CompletionStatus = Literal["complete", "pending", "failed"]


def plan_completion_status(
    plan: DelegationPlan,
    outputs: tuple[AgentResult, ...] | list[AgentResult],
) -> CompletionStatus:
    """Classify a plan from task-level outputs without invoking an LLM or tools."""
    by_task = {output.task_id: output for output in outputs if output.task_id}
    if any(by_task.get(task.task_id, None) is not None and by_task[task.task_id].status == "error" for task in plan.tasks):
        return "failed"
    if all(task.task_id in by_task and by_task[task.task_id].status == "ok" for task in plan.tasks):
        return "complete"
    return "pending"


def state_plan_completion_status(state: WorkflowState) -> CompletionStatus | None:
    """Classify the active serialized plan, returning none when no plan is active."""
    raw_plan = state.get("delegation_plan")
    if not raw_plan:
        return None
    plan = DelegationPlan.model_validate(raw_plan)
    return plan_completion_status(plan, state.get("agent_outputs") or ())


__all__ = ["CompletionStatus", "plan_completion_status", "state_plan_completion_status"]
