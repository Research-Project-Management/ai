"""Admission and routing policy applied after input classification."""

from __future__ import annotations

from ai.shared.contracts.classification import ClassificationResult, ExecutionDecision
from ai.shared.contracts.routing.decision import RouteDecision


def apply_input_policy(result: ClassificationResult) -> ClassificationResult:
    """Normalize approval and ambiguity signals before planning begins."""
    updates: dict[str, object] = {}
    decision = result.execution
    task = result.task
    needs_clarification = (
        task.confidence < 0.5 or task.ambiguity != "low" or bool(task.missing_slots)
    )
    if needs_clarification:
        # Resolve missing target/scope before asking for approval. Approval for an
        # unidentified write is not actionable and must never mask clarification.
        updates["clarification_reason"] = (
            decision.clarification_reason or "Additional task details are required before execution"
        )
        updates["execution_mode"] = "synthesize"
        updates["disposition"] = "clarify"
    if decision.risk_level in {"write", "destructive"}:
        updates["requires_approval"] = True
        if not needs_clarification:
            updates["disposition"] = "human_approval"
    if decision.requires_approval and decision.execution_mode == "direct":
        updates["execution_mode"] = "delegate"
    if not updates:
        return result
    return result.model_copy(update={"execution": decision.model_copy(update=updates)})


def is_blocking_clarification(classification: ClassificationResult | None) -> bool:
    """Return True only when missing slots, sub-threshold confidence, or write risk block LLM execution."""
    if classification is None or classification.execution.disposition != "clarify":
        return False
    return bool(
        classification.task.confidence < 0.5
        or classification.task.missing_slots
        or classification.execution.risk_level in {"write", "destructive"}
    )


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


__all__ = [
    "apply_classification_to_routing",
    "apply_input_policy",
    "is_blocking_clarification",
]
