"""Per-run Governance facade joining decisions, control, and audit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ai.orchestrator.governance.audit import (
    admission_event,
    execution_event,
    output_event,
    routing_event,
)
from ai.orchestrator.governance.control.round import RoundGovernance
from ai.orchestrator.governance.pipeline import DEFAULT_GOVERNANCE_PIPELINE, GovernancePipeline
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
    ExecutionConstraints,
)
from ai.shared.contracts.governance import GovernanceAuditEvent, GovernanceStatus
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.workflow.state import WorkflowState


@dataclass(frozen=True, slots=True)
class GovernanceRun:
    """Small per-run interface for all orchestrator-owned Governance seams."""

    pipeline: GovernancePipeline = DEFAULT_GOVERNANCE_PIPELINE
    round_governance: RoundGovernance = field(default_factory=RoundGovernance)

    def admit(
        self,
        result: ClassificationResult,
        *,
        context: ClassificationContext | None = None,
    ) -> ClassificationResult:
        return self.pipeline.admit(result, context=context)

    def blocks_clarification(self, classification: ClassificationResult | None) -> bool:
        return self.pipeline.blocks_clarification(classification)

    def authorize_route(
        self,
        decision: RouteDecision,
        *,
        execution: ExecutionConstraints | None,
        request_context: Mapping[str, Any] | None,
        classification: ClassificationResult | None,
        registry: AgentRegistry,
        check_eligibility: bool = True,
    ) -> RouteDecision:
        return self.pipeline.authorize_route(
            decision,
            execution=execution,
            request_context=request_context,
            classification=classification,
            registry=registry,
            check_eligibility=check_eligibility,
        )

    def admission_event(
        self, state: WorkflowState, classification: ClassificationResult
    ) -> GovernanceAuditEvent:
        return admission_event(state, classification)

    def routing_event(
        self,
        state: WorkflowState,
        decision: RouteDecision | None,
        *,
        deferred: bool = False,
        policy_ids: Sequence[str] = (),
    ) -> GovernanceAuditEvent:
        return routing_event(state, decision, deferred=deferred, policy_ids=policy_ids)

    def execution_event(self, state: WorkflowState) -> GovernanceAuditEvent:
        return execution_event(state)

    def output_event(
        self,
        state: WorkflowState,
        *,
        status: GovernanceStatus,
        reason: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> GovernanceAuditEvent:
        return output_event(state, status=status, reason=reason, metadata=metadata)


DEFAULT_GOVERNANCE_RUN = GovernanceRun()


__all__ = ["DEFAULT_GOVERNANCE_RUN", "GovernanceRun"]
