import json
from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from ai.orchestrator.pipeline.classifier.context import build_classification_context
from ai.orchestrator.pipeline.classifier.semantic import LLMSemanticClassifier
from ai.shared.contracts.classification import ClassificationContext, ContextFact
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope
from ai.shared.contracts.session import SessionSummary


def test_classification_context_is_bounded_and_relevant() -> None:
    state = {
        "messages": [
            HumanMessage(content="Chúng ta đang nghiên cứu RAG"),
            HumanMessage(content="Viết tiếp phần này"),
        ],
        "session_summary": SessionSummary(
            text="Đang viết literature review về RAG.",
            compacted_count=2,
        ),
        "context": {
            "active_topic": "RAG",
            "current_artifact": "literature-review.md",
            "space_constraints": ["citation_required"],
        },
        "plan_summary": "Research then edit",
    }

    projected = build_classification_context(state)

    assert projected.active_topic is not None
    assert projected.active_topic.value == "RAG"
    assert projected.current_artifact is not None
    assert projected.current_artifact.value == "literature-review.md"
    assert projected.conversation_summary is not None
    assert projected.conversation_summary.value == "Đang viết literature review về RAG."
    assert projected.recent_turns[0].value == "human: Chúng ta đang nghiên cứu RAG"
    assert projected.space_constraints[0].value == "citation_required"
    assert len(projected.model_dump_json()) < 5_000


def test_expired_context_is_excluded_from_prompt_payload() -> None:
    expired = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    context = ClassificationContext(
        active_topic=ContextFact(
            value="stale-topic",
            source="system_derived",
            scope="thread",
            expires_at=expired,
        )
    )

    assert context.prompt_payload() == {}


def _envelope() -> InputEnvelope:
    message = EnvelopeMessage(role="user", content="Viết tiếp phần này", sequence=0)
    return InputEnvelope(
        request_id="req-context",
        trace_id="trace-context",
        conversation_id="chat-context",
        received_at="2026-12-12T00:00:00Z",
        channel="chat",
        stateless=False,
        space=EnvelopeSpace(space_id="research"),
        raw_messages=(message,),
        messages=(message,),
    )


@pytest.mark.asyncio
async def test_llm_classifier_receives_context_for_ambiguous_follow_up() -> None:
    prompts: list[str] = []

    def respond(messages: LanguageModelInput) -> AIMessage:
        prompts.append(str(messages[-1].content))
        return AIMessage(
            content=json.dumps(
                {
                    "task": {
                        "intent": "edit_document",
                        "domains": ["editor"],
                        "capabilities": ["document_propose_edit"],
                        "ambiguity": "low",
                        "oos_status": "in_scope",
                        "missing_slots": [],
                        "classification_evidence": [],
                        "confidence": 0.9,
                    },
                    "execution": {
                        "execution_mode": "delegate",
                        "disposition": "workflow",
                        "topology": "sequential",
                        "complexity": "moderate",
                        "risk_level": "propose",
                        "requires_evidence": False,
                        "requires_approval": True,
                        "clarification_reason": None,
                    },
                }
            )
        )

    classifier = LLMSemanticClassifier(RunnableLambda(respond))
    await classifier.classify(
        _envelope(),
        {},
        ClassificationContext(
            active_topic=ContextFact(value="RAG", source="user_explicit", scope="thread"),
            current_artifact=ContextFact(value="review.md", source="space", scope="space"),
        ),
    )
    await classifier.classify(
        _envelope(),
        {},
        ClassificationContext(
            active_topic=ContextFact(value="multi-agent", source="user_explicit", scope="thread"),
            current_artifact=ContextFact(value="paper.tex", source="space", scope="space"),
        ),
    )

    assert '"active_topic": {"value": "RAG"' in prompts[0]
    assert '"active_topic": {"value": "multi-agent"' in prompts[1]


@pytest.mark.asyncio
async def test_llm_classifier_normalizes_provider_aliases_at_contract_boundary() -> None:
    def respond(messages: LanguageModelInput) -> AIMessage:
        del messages
        return AIMessage(
            content=json.dumps(
                {
                    "task": {
                        "intent": "conversation",
                        "classification_evidence": "The request is conversational.",
                        "confidence": 0.8,
                    },
                    "execution": {
                        "execution_mode": "direct_response",
                        "disposition": "execute",
                        "topology": "single_agent",
                        "complexity": "low",
                        "risk_level": "low",
                    },
                }
            )
        )

    result = await LLMSemanticClassifier(RunnableLambda(respond)).classify(_envelope(), {})

    assert result.execution.execution_mode == "direct"
    assert result.execution.disposition == "direct"
    assert result.execution.topology == "single"
    assert result.execution.complexity == "simple"
    assert result.execution.risk_level == "read"
    assert result.task.classification_evidence == (
        "The request is conversational.",
        "semantic_llm",
    )


@pytest.mark.asyncio
async def test_llm_classifier_normalizes_confidence_and_domain_aliases() -> None:
    def respond(messages: LanguageModelInput) -> AIMessage:
        del messages
        return AIMessage(
            content=json.dumps(
                {
                    "task": {
                        "intent": "research",
                        "domains": ["academic literature", "web", "academic literature"],
                        "confidence": "high",
                    },
                    "execution": {
                        "execution_mode": "delegate",
                        "disposition": "workflow",
                        "topology": "sequential",
                        "complexity": "moderate",
                        "risk_level": "read",
                    },
                }
            )
        )

    result = await LLMSemanticClassifier(RunnableLambda(respond)).classify(_envelope(), {})

    assert result.task.confidence == 0.9
    assert result.task.domains == ("library", "web_search")


def test_classification_context_projects_attached_sources_documents_and_space() -> None:
    state = {
        "messages": [HumanMessage(content="tạo cho tôi 5 task từ tài liệu này")],
        "context": {
            "space_id": "space-abc",
            "project_name": "Thesis RAG",
            "document_ids": ["doc-1810"],
            "attached_sources": [
                {"id": "doc-1810", "filename": "1810.04805v2.pdf"},
            ],
        },
    }

    projected = build_classification_context(state)
    payload = projected.prompt_payload()

    assert projected.space_id is not None and projected.space_id.value == "space-abc"
    assert projected.project_name is not None and projected.project_name.value == "Thesis RAG"
    assert tuple(f.value for f in projected.document_ids) == ("doc-1810",)
    assert tuple(f.value for f in projected.attached_sources) == ("1810.04805v2.pdf (id=doc-1810)",)
    assert "attached_sources" in payload
    assert "document_ids" in payload
    assert "space_id" in payload
