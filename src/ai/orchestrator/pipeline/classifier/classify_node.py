"""Input classification graph node."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.governance.admission import apply_input_policy
from ai.orchestrator.governance.lifecycle import admission_event
from ai.orchestrator.pipeline.classifier.context import build_classification_context
from ai.orchestrator.pipeline.classifier.semantic import SemanticClassifier
from ai.orchestrator.pipeline.classifier.service import classify_input
from ai.orchestrator.pipeline.classifier.telemetry import (
    build_classification_observation,
)
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.resilience.metrics import ClassificationMetrics


async def classify(
    state: WorkflowState,
    config: RunnableConfig,
    metrics: ClassificationMetrics | None = None,
    semantic_classifier: SemanticClassifier | None = None,
) -> dict[str, Any]:
    """Classify the received envelope and apply its admission policy."""
    envelope = state.get("input_envelope")
    if envelope is None:
        return {
            "classification_context": None,
            "classification_result": None,
            "classification_observation": {},
            "governance_events": [],
        }

    classification_context = build_classification_context(state)
    classification = await classify_input(
        envelope,
        config,
        semantic_classifier=semantic_classifier,
        classification_context=classification_context,
    )
    classification = apply_input_policy(
        classification,
        classification_context=classification_context,
    )
    observation = build_classification_observation(envelope, classification, classification_context)
    if metrics is not None:
        metrics.record(
            confidence=classification.task.confidence,
            ambiguity=classification.task.ambiguity,
            risk_level=classification.constraints.risk_level,
            requires_approval=classification.constraints.requires_approval,
            intent=classification.task.intent,
            domains=classification.task.domains,
            disposition=classification.constraints.disposition,
            topology=classification.constraints.topology,
            context_fact_count=int(observation["context_fact_count"]),
        )
    return {
        "classification_context": classification_context,
        "classification_result": classification,
        "classification_observation": observation,
        "governance_events": [admission_event(state, classification)],
    }


__all__ = ["classify"]
