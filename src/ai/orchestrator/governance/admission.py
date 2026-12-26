"""Admission and routing policy applied after input classification."""

from __future__ import annotations

import re

from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
    ExecutionDecision,
)
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.topology import resolve_admission

_DOCUMENT_SLOT_TOKENS = frozenset((
    "document",
    "doc",
    "file",
    "pdf",
    "paper",
    "source",
    "attachment",
    "attached",
    "material",
))
_SPACE_SLOT_TOKENS = frozenset((
    "space",
    "project",
    "workspace",
))
_DOCUMENT_SLOT_PHRASES = (("tài", "liệu"), ("tai", "lieu"))
_SPACE_SLOT_PHRASES = (("dự", "án"), ("du", "an"))


def _contains_phrase(words: tuple[str, ...], phrases: tuple[tuple[str, ...], ...]) -> bool:
    return any(
        words[index : index + len(phrase)] == phrase
        for phrase in phrases
        for index in range(len(words) - len(phrase) + 1)
    )


def _is_satisfied_by_context(slot: str, context: ClassificationContext) -> bool:
    # Exact word matching keeps identifiers like ``doctor_id`` from matching ``doc``.
    words = tuple(re.findall(r"[^\W_]+", slot.lower(), flags=re.UNICODE))
    terms = frozenset(words)
    has_document = bool(context.attached_sources or context.document_ids)
    has_space = context.space_id is not None or context.project_name is not None
    if has_document and (
        terms.intersection(_DOCUMENT_SLOT_TOKENS)
        or _contains_phrase(words, _DOCUMENT_SLOT_PHRASES)
    ):
        return True
    if has_space and (
        terms.intersection(_SPACE_SLOT_TOKENS) or _contains_phrase(words, _SPACE_SLOT_PHRASES)
    ):
        return True
    return False


def apply_input_policy(
    result: ClassificationResult,
    *,
    classification_context: ClassificationContext | None = None,
) -> ClassificationResult:
    """Normalize approval and ambiguity signals before planning begins."""
    execution_updates: dict[str, object] = {}
    task_updates: dict[str, object] = {}
    decision = result.execution
    task = result.task
    remaining_slots = task.missing_slots
    slots_cleared_by_context = False
    if classification_context is not None and task.missing_slots:
        filtered = tuple(
            slot
            for slot in task.missing_slots
            if not _is_satisfied_by_context(slot, classification_context)
        )
        if len(filtered) < len(task.missing_slots):
            remaining_slots = filtered
            task_updates["missing_slots"] = remaining_slots
            slots_cleared_by_context = not remaining_slots
            if slots_cleared_by_context and task.ambiguity != "low":
                task_updates["ambiguity"] = "low"

    effective_ambiguity = str(task_updates.get("ambiguity", task.ambiguity))
    needs_clarification = (
        task.confidence < 0.5 or effective_ambiguity != "low" or bool(remaining_slots)
    )
    if needs_clarification:
        # Resolve missing target/scope before asking for approval. Approval for an
        # unidentified write is not actionable and must never mask clarification.
        execution_updates["clarification_reason"] = (
            decision.clarification_reason or "Additional task details are required before execution"
        )
        execution_updates["execution_mode"] = "synthesize"
        execution_updates["disposition"] = "clarify"
    elif slots_cleared_by_context and decision.disposition == "clarify":
        execution_updates["clarification_reason"] = None
        execution_updates["clarification_question"] = None
        if decision.risk_level in {"write", "destructive"}:
            execution_updates["execution_mode"] = "delegate"
            execution_updates["disposition"] = "human_approval"
        elif decision.execution_mode == "direct":
            execution_updates["disposition"] = "direct"
        else:
            execution_updates["execution_mode"] = "delegate"
            execution_updates["disposition"] = "workflow"
    if decision.risk_level in {"write", "destructive"}:
        execution_updates["requires_approval"] = True
        if not needs_clarification:
            execution_updates["disposition"] = "human_approval"
    effective_approval = bool(
        execution_updates.get("requires_approval", decision.requires_approval)
    )
    effective_mode = str(execution_updates.get("execution_mode", decision.execution_mode))
    if effective_approval and effective_mode == "direct":
        execution_updates["execution_mode"] = "delegate"
    if not execution_updates and not task_updates:
        return result
    updated_task = task.model_copy(update=task_updates) if task_updates else task
    updated_execution = (
        decision.model_copy(update=execution_updates) if execution_updates else decision
    )
    return result.model_copy(update={"task": updated_task, "execution": updated_execution})


def is_blocking_clarification(classification: ClassificationResult | None) -> bool:
    """Return True only when execution is unsafe or impossible without the missing input.

    Read-only or proposal requests that merely lack optional preferences are answered
    with sensible defaults. Blocking is reserved for: sub-threshold confidence, write or
    destructive risk without a resolved target, and evidence retrieval without a subject.
    """
    if classification is None or resolve_admission(classification.execution.disposition) != "clarify":
        return False
    execution = classification.execution
    task = classification.task
    return bool(
        task.confidence < 0.5
        or execution.risk_level in {"write", "destructive"}
        or (task.missing_slots and execution.requires_evidence)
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
