"""Privacy-preserving observations for classifier shadow evaluation."""

from __future__ import annotations

from typing import Any

from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
)
from ai.shared.contracts.reception import InputEnvelope

CLASSIFIER_VERSION = "rules-v3-l5-taxonomy"


def build_classification_observation(
    envelope: InputEnvelope,
    classification: ClassificationResult,
    context: ClassificationContext | None = None,
) -> dict[str, Any]:
    """Return metrics-safe facts without copying user content or raw messages."""
    return {
        "classifier_version": CLASSIFIER_VERSION,
        "request_id": envelope.request_id,
        "channel": envelope.channel,
        "intent": classification.task.intent,
        "domains": classification.task.domains,
        "execution_mode": classification.execution.execution_mode,
        "disposition": classification.execution.disposition,
        "topology": classification.execution.topology,
        "risk_level": classification.execution.risk_level,
        "requires_approval": classification.execution.requires_approval,
        "ambiguity": classification.task.ambiguity,
        "oos_status": classification.task.oos_status,
        "missing_slots": classification.task.missing_slots,
        "clarification_reason": classification.execution.clarification_reason,
        "classification_evidence": classification.task.classification_evidence,
        "confidence": classification.task.confidence,
        "context_fingerprint": context.fingerprint() if context is not None else None,
        "context_fact_count": (
            len(context.recent_turns)
            + len(context.unresolved_questions)
            + len(context.previous_decisions)
            + len(context.space_constraints)
            + len(context.dialogue_slots)
            + sum(
                value is not None
                for value in (
                    context.active_topic,
                    context.conversation_summary,
                    context.current_artifact,
                )
            )
            if context is not None
            else 0
        ),
    }


__all__ = ["CLASSIFIER_VERSION", "build_classification_observation"]
