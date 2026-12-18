from __future__ import annotations

import pytest

from ai.orchestrator.pipeline.classifier.service import classify_input
from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
)
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope


def _envelope() -> InputEnvelope:
    message = EnvelopeMessage(role="user", content="Tìm paper về RAG", sequence=0)
    return InputEnvelope(
        request_id="req-llm",
        trace_id="trace-llm",
        conversation_id="chat-llm",
        received_at="2026-12-12T00:00:00Z",
        channel="chat",
        stateless=True,
        space=EnvelopeSpace(space_id="test"),
        raw_messages=(message,),
        messages=(message,),
    )


class _PrimaryClassifier:
    async def classify(
        self,
        envelope: InputEnvelope,
        config: dict,
        classification_context: ClassificationContext | None = None,
    ) -> ClassificationResult:
        del envelope, config, classification_context
        return ClassificationResult.from_flat(
            intent="research",
            domains=("library",),
            execution_mode="delegate",
            disposition="workflow",
            topology="sequential",
            confidence=0.91,
        )


class _FailingClassifier:
    async def classify(
        self,
        envelope: InputEnvelope,
        config: dict,
        classification_context: ClassificationContext | None = None,
    ) -> ClassificationResult:
        del envelope, config, classification_context
        raise RuntimeError("classifier unavailable")


class _WrongDelegatingClassifier:
    calls = 0

    async def classify(
        self,
        envelope: InputEnvelope,
        config: dict,
        classification_context: ClassificationContext | None = None,
    ) -> ClassificationResult:
        del envelope, config, classification_context
        self.calls += 1
        return ClassificationResult.from_flat(
            intent="research",
            domains=("library",),
            execution_mode="delegate",
            disposition="workflow",
            topology="sequential",
            confidence=0.99,
        )


@pytest.mark.asyncio
async def test_llm_classifier_is_primary() -> None:
    result = await classify_input(
        _envelope(),
        {},
        semantic_classifier=_PrimaryClassifier(),
    )

    assert result.task.confidence == 0.91
    assert result.task.intent == "research"


@pytest.mark.asyncio
async def test_rules_are_fallback_when_semantic_classification_fails() -> None:
    result = await classify_input(
        _envelope(),
        {},
        semantic_classifier=_FailingClassifier(),
    )

    assert result.task.intent == "research"


@pytest.mark.asyncio
async def test_high_precision_explanation_rule_precedes_semantic_classifier() -> None:
    message = EnvelopeMessage(
        role="user",
        content="Giải thích ngắn gọn RAG là gì và khi nào nên dùng.",
        sequence=0,
    )
    envelope = _envelope().model_copy(update={"raw_messages": (message,), "messages": (message,)})
    classifier = _WrongDelegatingClassifier()

    result = await classify_input(envelope, {}, semantic_classifier=classifier)

    assert result.execution.execution_mode == "direct"
    assert result.execution.disposition == "direct"
    assert classifier.calls == 0
