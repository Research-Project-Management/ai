"""Canonical audit seam for Governance decisions.

Audit records are immutable facts about a decision.  Policy evaluation belongs
to the admission, routing, authorization, control, or verification modules;
this module only translates those decisions into the shared audit contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.shared.contracts.classification import ClassificationResult
from ai.shared.contracts.governance import GovernanceAuditEvent, GovernanceStatus
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.workflow.state import WorkflowState


def _run_id(state: WorkflowState) -> str:
    snapshot = state.get("runtime_snapshot")
    return snapshot.run_id if snapshot is not None else "workflow"


def _status_for_classification(classification: ClassificationResult) -> GovernanceStatus:
    disposition = classification.constraints.disposition
    if disposition == "human_approval":
        return "require_approval"
    if disposition == "clarify":
        return "clarify"
    if disposition == "reject":
        return "reject"
    return "allow"


def admission_event(
    state: WorkflowState, classification: ClassificationResult
) -> GovernanceAuditEvent:
    """Record the admission decision after the admission policy has run."""
    execution = classification.constraints
    return GovernanceAuditEvent(
        run_id=_run_id(state),
        phase="admission",
        status=_status_for_classification(classification),
        policy_ids=("input_admission",),
        reason=execution.clarification_reason or execution.disposition,
        metadata={
            "intent": classification.task.intent,
            "confidence": classification.task.confidence,
            "risk_level": execution.risk_level,
            "requires_approval": execution.requires_approval,
        },
    )


def routing_event(
    state: WorkflowState,
    decision: RouteDecision | None,
    *,
    deferred: bool = False,
    policy_ids: Sequence[str] = (),
) -> GovernanceAuditEvent:
    """Record route selection, including a deliberate planner defer."""
    if deferred or decision is None:
        return GovernanceAuditEvent(
            run_id=_run_id(state),
            phase="routing",
            status="defer",
            policy_ids=tuple(policy_ids),
            reason="route deferred to the planner",
        )
    status: GovernanceStatus = "require_approval" if decision.requires_approval else "allow"
    if decision.disposition == "clarify":
        status = "clarify"
    elif decision.disposition == "reject":
        status = "reject"
    return GovernanceAuditEvent(
        run_id=_run_id(state),
        phase="routing",
        status=status,
        policy_ids=tuple(policy_ids),
        reason=decision.reasoning,
        metadata={
            "mode": decision.mode,
            "disposition": decision.disposition,
            "topology": decision.topology,
            "targets": [target.agent for target in decision.targets],
            "requires_approval": decision.requires_approval,
        },
    )


def output_event(
    state: WorkflowState,
    *,
    status: GovernanceStatus,
    reason: str,
    metadata: Mapping[str, Any] | None = None,
) -> GovernanceAuditEvent:
    """Record the output decision after verification."""
    return GovernanceAuditEvent(
        run_id=_run_id(state),
        phase="output",
        status=status,
        policy_ids=("output_integrity",),
        reason=reason,
        metadata=dict(metadata or {}),
    )


def execution_event(state: WorkflowState) -> GovernanceAuditEvent:
    """Record whether coordinator validation allowed execution to proceed."""
    coordination_status = str(state.get("coordination_status") or "bypass")
    status: GovernanceStatus = "halt" if coordination_status == "blocked" else "allow"
    decision = state.get("routing_decision")
    return GovernanceAuditEvent(
        run_id=_run_id(state),
        phase="execution",
        status=status,
        policy_ids=("coordination", "dispatch"),
        reason=f"coordination status: {coordination_status}",
        metadata={
            "coordination_status": coordination_status,
            "mode": decision.mode if decision is not None else "answer",
            "targets": [target.agent for target in decision.targets]
            if decision is not None
            else [],
        },
    )


__all__ = ["admission_event", "execution_event", "output_event", "routing_event"]
