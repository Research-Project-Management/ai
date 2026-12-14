"""Application service for LLM-first task classification."""

from __future__ import annotations

import logging

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.pipeline.classifier.classifier import classify_input as classify_rules
from ai.shared.contracts.classification import ClassificationContext, ClassificationResult
from ai.shared.contracts.reception import InputEnvelope

from .semantic import SemanticClassifier

logger = logging.getLogger(__name__)


async def classify_input(
    envelope: InputEnvelope,
    config: RunnableConfig,
    *,
    semantic_classifier: SemanticClassifier | None,
    classification_context: ClassificationContext | None = None,
) -> ClassificationResult:
    """Use the LLM classifier first and rules only when the LLM path fails."""
    intent_hint = envelope.request_context.get("intent_hint")
    if isinstance(intent_hint, str) and intent_hint.strip().lower() in {"direct", "answer"}:
        # An explicit direct hint is already a trusted routing decision from the API.
        return classify_rules(envelope, classification_context)
    if semantic_classifier is not None:
        try:
            return await semantic_classifier.classify(
                envelope,
                config,
                classification_context,
            )
        except (RuntimeError, TypeError, ValueError) as exc:
            logger.warning("LLM classification failed; using rule fallback: %s", exc)
    return classify_rules(envelope, classification_context)


__all__ = ["classify_input"]
