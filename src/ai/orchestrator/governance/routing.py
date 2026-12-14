"""Policy projection from classified input into an executable route."""

from __future__ import annotations

from ai.shared.contracts.classification import ExecutionDecision
from ai.shared.contracts.routing.decision import RouteDecision


def apply_classification_to_routing(
    route: RouteDecision,
    execution: ExecutionDecision | None,
) -> RouteDecision:
    """Carry input risk and approval requirements into the executable route."""
    if execution is None:
        return route
    return route.model_copy(
        update={
            "risk_level": execution.risk_level,
            "requires_approval": execution.requires_approval,
            "disposition": execution.disposition,
            "topology": execution.topology,
        }
    )


__all__ = ["apply_classification_to_routing"]
