"""Application service for LLM-first task classification."""

from __future__ import annotations

import logging

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.pipeline.classifier.classifier import (
    classify_input as classify_rules,
)
from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
)
from ai.shared.contracts.reception import InputEnvelope

from .semantic import SemanticClassifier

logger = logging.getLogger(__name__)

_DOMAIN_MARKERS = (
    ("library", "paper", "bài báo", "thư viện"),
    ("experiment", "thí nghiệm", "run", "benchmark"),
    ("project", "dự án", "project", "task"),
    ("editor", "trang", "bản thảo", "bài viết", "page", "latex"),
)
_MULTI_STEP_MARKERS = (
    "sau đó",
    "đồng thời",
    "then",
    "after",
    "followed by",
    "nếu",
    "and then",
)
_HARD_DIRECT_EVIDENCE = frozenset({"greeting_term", "explanation_term"})


def _latest_user_text(envelope: InputEnvelope) -> str:
    return next(
        (
            message.content.strip().lower()
            for message in reversed(envelope.messages)
            if message.role == "user" and message.content.strip()
        ),
        "",
    )


def _apply_routing_guards(
    envelope: InputEnvelope,
    classification: ClassificationResult,
) -> ClassificationResult:
    """Prevent a direct route when the request visibly spans domains and steps."""
    text = _latest_user_text(envelope)
    domain_count = sum(any(marker in text for marker in markers) for markers in _DOMAIN_MARKERS)
    multi_step = any(marker in text for marker in _MULTI_STEP_MARKERS)
    execution = classification.execution
    if domain_count < 2 or not multi_step or execution.disposition not in {"direct", "tool_use"}:
        return classification
    execution = execution.model_copy(
        update={
            "execution_mode": "delegate",
            "disposition": "multi_agent",
            "topology": "sequential" if "sau đó" in text or "then" in text else "parallel",
            "complexity": "complex",
            "requires_evidence": True,
        }
    )
    evidence = tuple(classification.task.classification_evidence)
    return classification.model_copy(
        update={
            "execution": execution,
            "task": classification.task.model_copy(
                update={"classification_evidence": (*evidence, "routing_policy_multi_domain")}
            ),
        }
    )


def _is_hard_direct(classification: ClassificationResult) -> bool:
    """Keep high-precision conversational routes out of specialist planning.

    The semantic classifier may enrich ambiguous requests, but it must not
    override deterministic admission rules for greetings and short explanations.
    This is an O(1) policy check over the already-produced evidence markers.
    """
    execution = classification.execution
    task = classification.task
    return (
        execution.execution_mode == "direct"
        and execution.disposition == "direct"
        and not execution.requires_evidence
        and not task.missing_slots
        and task.ambiguity == "low"
        and task.confidence >= 0.9
        and bool(_HARD_DIRECT_EVIDENCE.intersection(task.classification_evidence))
    )


async def classify_input(
    envelope: InputEnvelope,
    config: RunnableConfig,
    *,
    semantic_classifier: SemanticClassifier | None,
    classification_context: ClassificationContext | None = None,
) -> ClassificationResult:
    """Use the LLM classifier first and rules only when the LLM path fails."""
    if envelope.request_context.get("grounding_required") is True:
        scope = str(envelope.request_context.get("evidence_scope") or "space").strip().lower()
        forced_agent = "web_search_agent" if scope == "web" else "rag_agent"
        forced_context = dict(envelope.request_context)
        forced_context["intent_hint"] = forced_agent
        forced_envelope = envelope.model_copy(update={"request_context": forced_context})
        return classify_rules(forced_envelope, classification_context)
    intent_hint = envelope.request_context.get("intent_hint")
    if isinstance(intent_hint, str) and intent_hint.strip().lower() in {
        "direct",
        "answer",
        "library_agent",
        "rag_agent",
        "web_search_agent",
        "project_agent",
        "experiment_agent",
        "editor_agent",
    }:
        # An explicit route hint is already a trusted routing decision from the API.
        # Do not spend the planner LLM call on semantic classification: test and
        # production callers expect the specialist to receive the first model call.
        return classify_rules(envelope, classification_context)
    deterministic = classify_rules(envelope, classification_context)
    if _is_hard_direct(deterministic):
        return deterministic
    if semantic_classifier is not None:
        try:
            classification = await semantic_classifier.classify(
                envelope,
                config,
                classification_context,
            )
            return _apply_routing_guards(envelope, classification)
        except (RuntimeError, TypeError, ValueError) as exc:
            logger.warning("LLM classification failed; using rule fallback: %s", exc)
    return classify_rules(envelope, classification_context)


__all__ = ["classify_input"]
