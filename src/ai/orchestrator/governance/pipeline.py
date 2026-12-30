"""Deep orchestration seam for the Governance decision pipeline.

This module owns the order in which Governance rules are applied.  Individual
policies remain replaceable, but callers do not need to know which admission
or route-authorization rules must run first.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ai.orchestrator.governance.admission import (
    apply_input_policy,
    is_blocking_clarification,
)
from ai.orchestrator.governance.authorization import (
    apply_classification_to_routing,
    enforce_route_eligibility,
)
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
    ExecutionConstraints,
)
from ai.shared.contracts.routing.decision import RouteDecision


@dataclass(frozen=True)
class GovernancePipeline:
    """Apply Governance rules in their authoritative order.

    The interface deliberately exposes business transitions rather than the
    internal policy modules.  It is pure: no state mutation, I/O, or graph
    execution occurs here.
    """

    def admit(
        self,
        result: ClassificationResult,
        *,
        context: ClassificationContext | None = None,
    ) -> ClassificationResult:
        """Normalize classification through the admission policy."""
        return apply_input_policy(result, classification_context=context)

    def blocks_clarification(self, classification: ClassificationResult | None) -> bool:
        """Return whether the admission result must stop execution for clarification."""
        return is_blocking_clarification(classification)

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
        """Apply risk propagation and route eligibility before dispatch."""
        routed = apply_classification_to_routing(decision, execution)
        if not check_eligibility:
            return routed
        return enforce_route_eligibility(
            routed,
            request_context=request_context,
            classification=classification,
            registry=registry,
        )


DEFAULT_GOVERNANCE_PIPELINE = GovernancePipeline()


__all__ = ["DEFAULT_GOVERNANCE_PIPELINE", "GovernancePipeline"]
