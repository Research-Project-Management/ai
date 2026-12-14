"""LLM-backed structured classifier adapter."""

from __future__ import annotations

from typing import Protocol

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.prompting.classifier import build_classification_messages
from ai.shared.contracts.classification import ClassificationContext, ClassificationResult
from ai.shared.contracts.reception import InputEnvelope
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object


class SemanticClassifier(Protocol):
    """Provider that classifies every received envelope into the shared contract."""

    async def classify(
        self,
        envelope: InputEnvelope,
        config: RunnableConfig,
        classification_context: ClassificationContext | None = None,
    ) -> ClassificationResult: ...


class LLMSemanticClassifier:
    """Primary JSON-contract classifier for natural-language requests."""

    def __init__(self, llm: ChatRunnable) -> None:
        self._llm = llm

    async def classify(
        self,
        envelope: InputEnvelope,
        config: RunnableConfig,
        classification_context: ClassificationContext | None = None,
    ) -> ClassificationResult:
        latest_user_text = next(
            (
                message.content.strip()
                for message in reversed(envelope.messages)
                if message.role == "user" and message.content.strip()
            ),
            "",
        )
        response = await self._llm.ainvoke(
            build_classification_messages(
                user_text=latest_user_text,
                classification_context=classification_context,
            ),
            config=config,
        )
        payload = parse_json_object(extract_text(response.content))
        if payload is None:
            raise ValueError("semantic classifier returned no JSON object")
        classification = ClassificationResult.model_validate(payload)
        return classification.model_copy(
            update={
                "task": classification.task.model_copy(
                    update={
                        "classification_evidence": (
                            *classification.task.classification_evidence,
                            "semantic_llm",
                        )
                    }
                )
            }
        )

__all__ = ["LLMSemanticClassifier", "SemanticClassifier"]
