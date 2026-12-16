"""Bounded state contract passed from the orchestrator to one agent invocation."""

from collections.abc import Mapping
from typing import Any

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict

from ai.shared.contracts.agents.handoff import AgentHandoff
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.harness import BlackboardEntry, HarnessProfile
from ai.shared.contracts.research import ResearchTask
from ai.shared.contracts.session import SessionSummary
from ai.shared.contracts.workflow.context import (
    AgentScopedContext,
    WorkflowContext,
    normalize_workflow_context,
)


class AgentInvocationState(TypedDict, total=False):
    """Only the task, context, handoff, and scoped identifiers an agent needs."""

    messages: list[BaseMessage]
    session_summary: SessionSummary | None
    context: WorkflowContext
    active_agent: str
    active_task_id: str
    active_instruction: str
    active_source_ids: tuple[str, ...]
    active_target_urls: tuple[str, ...]
    research_task: ResearchTask | None
    planner_delegated: bool
    handoff: AgentHandoff | None
    context_scope: AgentScopedContext | None
    peer_findings_enabled: bool
    harness_profile: HarnessProfile | None
    agent_outputs: list[AgentResult]
    blackboard: list[BlackboardEntry]
    entity_ledger: list[dict[str, Any]]


def project_agent_state(
    state: Mapping[str, Any],
    *,
    active_agent: str,
    active_task_id: str,
    active_source_ids: tuple[str, ...],
    active_target_urls: tuple[str, ...],
    active_instruction: str,
    research_task: ResearchTask | None = None,
    handoff: AgentHandoff | None = None,
    context_scope: AgentScopedContext | None = None,
    context: Mapping[str, Any] | None = None,
    agent_outputs: list[AgentResult] | None = None,
) -> AgentInvocationState:
    """Project root orchestration state into one bounded specialist invocation."""

    return {
        "messages": list(state.get("messages") or ()),
        "session_summary": state.get("session_summary"),
        "context": normalize_workflow_context(
            context if context is not None else state.get("context")
        ),
        "active_agent": active_agent,
        "active_task_id": active_task_id,
        "active_instruction": active_instruction,
        "active_source_ids": active_source_ids,
        "active_target_urls": active_target_urls,
        "research_task": research_task,
        "planner_delegated": bool(state.get("planner_delegated")),
        "handoff": handoff,
        "context_scope": context_scope,
        "peer_findings_enabled": bool(state.get("peer_findings_enabled", True)),
        "harness_profile": state.get("harness_profile"),
        "agent_outputs": list(
            agent_outputs if agent_outputs is not None else state.get("agent_outputs") or ()
        ),
        "blackboard": list(state.get("blackboard") or ()),
        "entity_ledger": [
            dict(item) for item in (state.get("entity_ledger") or ()) if isinstance(item, Mapping)
        ],
    }


__all__ = ["AgentInvocationState", "project_agent_state"]
