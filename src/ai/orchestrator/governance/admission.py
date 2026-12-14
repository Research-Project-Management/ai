"""Admission policy applied after input classification and before routing."""

from __future__ import annotations

from ai.shared.contracts.classification import ClassificationResult


def apply_input_policy(result: ClassificationResult) -> ClassificationResult:
    """Normalize approval and ambiguity signals before planning begins."""
    updates: dict[str, object] = {}
    decision = result.execution
    task = result.task
    if decision.risk_level in {"write", "destructive"}:
        updates["requires_approval"] = True
        updates["disposition"] = "human_approval"
    if (
        task.confidence < 0.5
        or task.ambiguity != "low"
        or task.missing_slots
    ) and not decision.requires_approval:
        updates["clarification_reason"] = (
            "Additional task details are required before execution"
        )
        if decision.execution_mode == "direct":
            updates["execution_mode"] = "synthesize"
        updates["disposition"] = "clarify"
    if decision.requires_approval and decision.execution_mode == "direct":
        updates["execution_mode"] = "delegate"
    if not updates:
        return result
    return result.model_copy(update={"execution": decision.model_copy(update=updates)})


__all__ = ["apply_input_policy"]
