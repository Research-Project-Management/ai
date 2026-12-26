"""LLM-backed structured classifier adapter."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from langchain_core.runnables import RunnableConfig

from ai.orchestrator.prompting.classifier_prompt import build_classification_messages
from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
)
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

    @staticmethod
    def _normalize_enum_aliases(payload: Mapping[str, Any]) -> dict[str, Any]:
        """Normalize common provider synonyms before validating the strict contract."""
        normalized = dict(payload)
        execution = dict(normalized.get("execution") or {})
        aliases = {
            "execution_mode": {
                "direct_response": "direct",
                "single_step": "direct",
                "multi_agent": "delegate",
                "workflow": "delegate",
            },
            "disposition": {
                "execute": "direct",
                "direct_response": "direct",
                "single_agent": "direct",
            },
            "topology": {
                "direct_response": "direct",
                "single_agent": "single",
                "multi_agent": "hybrid",
                "hierarchical": "hybrid",
                "iterative": "hybrid",
                "tree": "hybrid",
                "review_loop": "hybrid",
            },
            "complexity": {"low": "simple", "medium": "moderate", "high": "complex"},
            "risk_level": {
                "low": "read",
                "medium": "propose",
                "high": "write",
                "critical": "destructive",
            },
        }
        for field, field_aliases in aliases.items():
            value = execution.get(field)
            if isinstance(value, str):
                execution[field] = field_aliases.get(value.strip().lower(), value)
        normalized["execution"] = execution
        task = dict(normalized.get("task") or {})
        confidence = task.get("confidence")
        if isinstance(confidence, str):
            task["confidence"] = {
                "high": 0.9,
                "medium": 0.65,
                "low": 0.3,
            }.get(confidence.strip().lower(), confidence)
        raw_domains = task.get("domains")
        if isinstance(raw_domains, list | tuple):
            domain_aliases = {
                "academic literature": "library",
                "literature": "library",
                "papers": "library",
                "paper": "library",
                "multi-agent systems": "library",
                "web": "web_search",
                "internet": "web_search",
                "search": "web_search",
                "manuscript": "editor",
                "writing": "editor",
                "documents": "rag",
            }
            domains: list[str] = []
            for raw_domain in raw_domains:
                domain = str(raw_domain or "").strip().lower()
                canonical = domain_aliases.get(domain, domain)
                if canonical and canonical not in domains:
                    domains.append(canonical)
            task["domains"] = tuple(domains)
        evidence = task.get("classification_evidence")
        if isinstance(evidence, list):
            task["classification_evidence"] = tuple(evidence)
        elif isinstance(evidence, str) and evidence.strip():
            task["classification_evidence"] = (evidence.strip(),)
        normalized["task"] = task
        return normalized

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
        classification = ClassificationResult.model_validate(self._normalize_enum_aliases(payload))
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
