"""LangGraph workflow state schema and reducers."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from ai.shared.contracts.agents.handoff import AgentHandoff, BlackboardEntry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
)
from ai.shared.contracts.governance import GovernanceAuditEvent
from ai.shared.contracts.harness import (
    HarnessProfile,
    HarnessTelemetry,
)
from ai.shared.contracts.history.session import SessionSummary
from ai.shared.contracts.interaction import TodoItem
from ai.shared.contracts.reception import InputEnvelope
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.versioning import ContractSchemaVersion
from ai.shared.contracts.workflow.artifacts import WorkflowArtifacts
from ai.shared.contracts.workflow.context import WorkflowContext
from ai.shared.contracts.workflow.context_plan import ContextPlan
from ai.shared.contracts.workflow.runtime import RuntimeEvent, RuntimeSnapshot

RESET_AGENT_OUTPUTS = "__RESET__"
RESET_BLACKBOARD = "__RESET_BLACKBOARD__"
RESET_HARNESS_TELEMETRY = "__RESET_TELEMETRY__"
RESET_RUN_USAGE = "__RESET_USAGE__"
RESET_RUNTIME_EVENTS = "__RESET_RUNTIME_EVENTS__"
RESET_GOVERNANCE_EVENTS = "__RESET_GOVERNANCE_EVENTS__"

CoordinationStatus = Literal["ready", "bypass", "blocked"]


def reduce_agent_outputs(
    existing: list[AgentResult] | None, update: list[AgentResult] | str
) -> list[AgentResult]:
    if update == RESET_AGENT_OUTPUTS:
        return []
    return [*(existing or []), *update] if isinstance(update, list) else list(existing or [])


def reduce_blackboard(
    existing: list[BlackboardEntry | Mapping[str, Any]] | None,
    update: list[BlackboardEntry | Mapping[str, Any]] | str,
) -> list[BlackboardEntry]:
    if update == RESET_BLACKBOARD:
        return []
    current = [
        item if isinstance(item, BlackboardEntry) else BlackboardEntry.model_validate(item)
        for item in (existing or [])
    ]
    if isinstance(update, list):
        seen = {entry.entry_id for entry in current}
        for item in update:
            entry = (
                item if isinstance(item, BlackboardEntry) else BlackboardEntry.model_validate(item)
            )
            if entry.entry_id not in seen:
                current.append(entry)
                seen.add(entry.entry_id)
    return current


def reduce_run_usage(existing: RunUsage | None, update: RunUsage | str) -> RunUsage:
    if update == RESET_RUN_USAGE:
        return RunUsage()
    return (
        (existing or RunUsage()).merge(update)
        if isinstance(update, RunUsage)
        else existing or RunUsage()
    )


def reduce_runtime_events(
    existing: list[RuntimeEvent] | None,
    update: list[RuntimeEvent] | str,
) -> list[RuntimeEvent]:
    """Append lifecycle events once while preserving graph reducer semantics."""
    if update == RESET_RUNTIME_EVENTS:
        return []
    current = list(existing or [])
    if not isinstance(update, list):
        return current
    seen = {event.event_id for event in current}
    for event in update:
        if event.event_id not in seen:
            current.append(event)
            seen.add(event.event_id)
    return current


def reduce_governance_events(
    existing: list[GovernanceAuditEvent | Mapping[str, Any]] | None,
    update: list[GovernanceAuditEvent | Mapping[str, Any]] | str,
) -> list[GovernanceAuditEvent]:
    """Append governance decisions once while preserving audit order."""
    if update == RESET_GOVERNANCE_EVENTS:
        return []
    current = [
        item
        if isinstance(item, GovernanceAuditEvent)
        else GovernanceAuditEvent.model_validate(item)
        for item in (existing or [])
    ]
    if not isinstance(update, list):
        return current
    seen = {event.event_id for event in current}
    for item in update:
        event = (
            item
            if isinstance(item, GovernanceAuditEvent)
            else GovernanceAuditEvent.model_validate(item)
        )
        if event.event_id not in seen:
            current.append(event)
            seen.add(event.event_id)
    return current


def reduce_harness_telemetry(
    existing: HarnessTelemetry | Mapping[str, Any] | None,
    update: HarnessTelemetry | Mapping[str, Any] | str | None,
) -> HarnessTelemetry:
    if update == RESET_HARNESS_TELEMETRY:
        return HarnessTelemetry()
    base = (
        existing
        if isinstance(existing, HarnessTelemetry)
        else HarnessTelemetry.model_validate(existing or {})
    )
    if isinstance(update, (HarnessTelemetry, Mapping)):
        incoming = (
            update
            if isinstance(update, HarnessTelemetry)
            else HarnessTelemetry.model_validate(update)
        )
        return base.merge(incoming)
    return base


class WorkflowState(TypedDict, total=False):
    """State shared by the root orchestration graph and its adapters."""

    messages: Annotated[list[BaseMessage], add_messages]
    workflow_schema_version: ContractSchemaVersion
    session_summary: SessionSummary | None
    todos: list[TodoItem]
    intent_hint: str | None
    model_id: str | None
    context: WorkflowContext
    input_envelope: InputEnvelope | None
    classification_context: ClassificationContext | None
    classification_result: ClassificationResult | None
    classification_observation: dict[str, Any]
    context_plan: ContextPlan | None
    round_count: int
    plan_summary: str
    remaining_stages: list[list[str]]
    executed_rounds: list[str]
    routing_decision: RouteDecision | None
    coordination_status: CoordinationStatus
    delegation_plan: dict[str, Any] | None
    route: str
    execution_next: str
    active_agent: str
    active_task_id: str
    active_instruction: str
    handoff: AgentHandoff | None
    active_source_ids: tuple[str, ...]
    active_target_urls: tuple[str, ...]
    planner_delegated: bool
    selector_delegated: bool
    harness_profile: HarnessProfile
    harness_telemetry: Annotated[HarnessTelemetry, reduce_harness_telemetry]
    blackboard: Annotated[list[BlackboardEntry], reduce_blackboard]
    entity_ledger: list[dict[str, Any]]
    verification_feedback: str
    verification_retries: int
    agent_outputs: Annotated[list[AgentResult], reduce_agent_outputs]
    citations: list[CitationItem]
    artifacts: WorkflowArtifacts
    usage: Annotated[RunUsage, reduce_run_usage]
    runtime_snapshot: RuntimeSnapshot | None
    runtime_events: Annotated[list[RuntimeEvent], reduce_runtime_events]
    governance_events: Annotated[list[GovernanceAuditEvent], reduce_governance_events]
    final_response: str
    tool_round: int
    tool_messages: list[BaseMessage]


__all__ = [
    "RESET_AGENT_OUTPUTS",
    "RESET_BLACKBOARD",
    "RESET_GOVERNANCE_EVENTS",
    "RESET_HARNESS_TELEMETRY",
    "RESET_RUNTIME_EVENTS",
    "RESET_RUN_USAGE",
    "CoordinationStatus",
    "WorkflowState",
    "reduce_agent_outputs",
    "reduce_blackboard",
    "reduce_governance_events",
    "reduce_harness_telemetry",
    "reduce_run_usage",
    "reduce_runtime_events",
]
