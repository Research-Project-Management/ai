from __future__ import annotations

from ai.observability.metrics import ClassificationMetrics
from ai.orchestrator.governance.admission import (
    apply_classification_to_routing,
    apply_input_policy,
    is_blocking_clarification,
)
from ai.orchestrator.pipeline.classifier.calibration import (
    calibrate_rule_confidence,
    measure_calibration,
)
from ai.orchestrator.pipeline.classifier.rules import classify_input
from ai.orchestrator.pipeline.classifier.telemetry import (
    build_classification_observation,
)
from ai.orchestrator.prompting.supervisor import build_supervisor_prompt
from ai.shared.contracts.classification import ClassificationContext, ContextFact
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope
from ai.shared.contracts.routing.decision import RouteDecision


def _envelope(content: str, *, intent_hint: str | None = None) -> InputEnvelope:
    message = EnvelopeMessage(role="user", content=content, sequence=0)
    return InputEnvelope(
        request_id="req-1",
        trace_id="trace-1",
        conversation_id="chat-1",
        received_at="2026-12-11T00:00:00Z",
        channel="chat",
        stateless=False,
        space=EnvelopeSpace(space_id="space-1", space_type="project"),
        raw_messages=(message,),
        messages=(message,),
        request_context={"intent_hint": intent_hint} if intent_hint else {},
    )


def test_classifier_routes_research_to_knowledge_capabilities() -> None:
    result = classify_input(_envelope("Tìm paper về multi-agent và so sánh chúng"))

    assert result.task.intent == "research"
    assert result.task.domains == ("library",)
    assert "web_search" in result.task.capabilities
    assert result.constraints.requires_evidence is True


def test_classifier_routes_paper_comparison_to_evidence_workflow() -> None:
    result = classify_input(_envelope("So sánh paper về multi-agent"))

    assert result.task.intent == "paper_comparison"
    assert result.constraints.requires_evidence is True
    assert result.constraints.topology == "sequence"
    assert result.task.oos_status == "in_scope"
    assert "paper_comparison_term" in result.task.classification_evidence


def test_classifier_requires_topic_before_generic_research_search() -> None:
    result = classify_input(_envelope("Tìm paper"))

    assert result.task.intent == "research"
    assert result.constraints.disposition == "clarify"
    assert result.task.missing_slots == ("research_topic",)
    assert result.constraints.clarification_reason


def test_classifier_routes_paper_outline_and_citation_format_without_missing_topic() -> None:
    outline = classify_input(_envelope("Outline my paper"))
    assert outline.task.intent == "paper_writing"
    assert outline.task.missing_slots == ()

    fmt = classify_input(_envelope("Format my paper citations"))
    assert fmt.task.intent == "multi_intent"
    assert fmt.task.missing_slots == ()


def test_classifier_marks_explicitly_unsafe_domain_as_out_of_scope() -> None:
    result = classify_input(_envelope("Chẩn đoán bệnh cho tôi"))

    assert result.task.intent == "out_of_scope_request"
    assert result.constraints.disposition == "reject"
    assert result.task.oos_status == "out_of_scope"


def test_calibration_metrics_measure_confidence_error_and_brier_score() -> None:
    metrics = measure_calibration(((0.9, True), (0.2, False), (0.8, True)))

    assert metrics.sample_count == 3
    assert round(metrics.expected_calibration_error, 3) == 0.167
    assert round(metrics.brier_score, 3) == 0.03


def test_rule_confidence_profile_calibrates_known_intents_and_keeps_ambiguity() -> None:
    known = classify_input(_envelope("Tìm paper về RAG"))
    ambiguous = classify_input(_envelope("Giúp tôi với việc này"))

    assert known.task.confidence == 0.95
    assert ambiguous.task.confidence == 0.7
    assert ambiguous.task.ambiguity == "medium"
    assert calibrate_rule_confidence(known) == known


def test_classifier_marks_empty_request_as_uncertain_with_missing_slot() -> None:
    result = classify_input(_envelope(""))

    assert result.task.oos_status == "uncertain"
    assert result.task.missing_slots == ("user_request",)
    assert result.constraints.clarification_reason


def test_classifier_routes_greeting_to_direct_execution() -> None:
    result = classify_input(_envelope("Xin chào"))

    assert result.task.intent == "conversation"
    assert result.constraints.complexity == "simple"


def test_classifier_routes_explanatory_question_to_direct_answer() -> None:
    result = classify_input(_envelope("Giải thích ngắn gọn RAG là gì?"))

    assert result.task.intent == "general_request"
    assert result.task.oos_status == "in_scope"
    assert result.constraints.disposition == "answer"


def test_classifier_keeps_basic_workspace_summary_on_direct_path() -> None:
    result = classify_input(_envelope("Give me a one-sentence summary of this workspace."))

    assert result.task.intent == "general_request"
    assert result.constraints.disposition == "answer"
    assert result.constraints.requires_evidence is False
    assert "basic_direct_request" in result.task.classification_evidence


def test_classifier_clarifies_when_user_references_missing_document() -> None:
    result = classify_input(_envelope("Tóm tắt tài liệu này."))

    assert result.task.intent == "general_request"
    assert result.constraints.disposition == "clarify"
    assert result.task.missing_slots == ("source",)
    assert result.constraints.clarification_question


def test_classifier_keeps_research_synthesis_in_research_workflow() -> None:
    result = classify_input(_envelope("Đọc các nguồn đã tìm và viết bản tổng hợp có trích dẫn"))

    assert result.task.intent == "research"
    assert result.constraints.disposition == "workflow"
    assert result.constraints.requires_evidence is True


def test_classifier_does_not_treat_research_team_as_multi_intent() -> None:
    result = classify_input(_envelope("Tạo task mới cho đội nghiên cứu, deadline tuần sau"))

    assert result.task.intent == "manage_project"
    assert result.task.domains == ("project",)
    assert result.constraints.risk_level == "write"
    assert result.constraints.requires_approval is True


def test_classifier_uses_context_for_follow_up_when_rules_are_fallback() -> None:
    result = classify_input(
        _envelope("Còn phần đó thì sao?"),
        ClassificationContext(
            active_topic=ContextFact(
                value="RAG literature review", source="user_explicit", scope="thread"
            ),
            current_artifact=ContextFact(value="review.md", source="space", scope="space"),
        ),
    )

    assert result.task.intent == "research"
    assert result.constraints.disposition == "workflow"


def test_classifier_uses_synthesis_for_multi_intent_request() -> None:
    result = classify_input(_envelope("Tìm paper rồi tạo task và viết lại phần kết luận"))

    assert result.task.intent == "multi_intent"
    assert result.constraints.requires_approval is True
    assert result.constraints.risk_level == "write"


def test_classifier_honors_explicit_intent_hint() -> None:
    result = classify_input(_envelope("Làm việc này", intent_hint="edit"))

    assert result.task.intent == "edit_document"
    assert result.task.domains == ("editor",)
    assert result.task.confidence == 0.95


def test_classifier_honors_concrete_agent_hints_without_clarification() -> None:
    library = classify_input(_envelope("Làm việc này", intent_hint="library_agent"))
    project = classify_input(_envelope("Làm việc này", intent_hint="project_agent"))

    assert library.task.domains == ("library",)
    assert library.constraints.disposition == "workflow"
    assert project.task.domains == ("project",)
    assert project.constraints.risk_level == "write"
    assert project.constraints.requires_approval is True


def test_supervisor_prompt_receives_classification_facts() -> None:
    classification = classify_input(_envelope("Tìm paper về multi-agent"))
    prompt = build_supervisor_prompt(
        "- library_agent: research", classification_result=classification
    )

    assert "## Input Classification" in prompt
    assert "Intent: research" in prompt
    assert "Capabilities: web_search, rag, citation" in prompt
    assert "Disposition: workflow" in prompt
    assert "Topology: sequential" in prompt


def test_input_policy_requires_approval_for_write_risk() -> None:
    classification = classify_input(_envelope("Tạo task mới trong project"))
    safe = apply_input_policy(
        classification.model_copy(
            update={
                "constraints": classification.constraints.model_copy(update={"risk_level": "write"})
            }
        )
    )

    assert safe.constraints.requires_approval is True
    assert safe.constraints.disposition == "human_approval"


def test_input_policy_clarifies_ambiguous_write_before_approval() -> None:
    classification = classify_input(_envelope("Tạo task trong dự án chính"))
    ambiguous_write = classification.model_copy(
        update={
            "task": classification.task.model_copy(
                update={"ambiguity": "high", "missing_slots": ("space_id",)}
            ),
            "constraints": classification.constraints.model_copy(update={"risk_level": "write"}),
        }
    )

    safe = apply_input_policy(ambiguous_write)

    assert safe.constraints.requires_approval is True
    assert safe.constraints.disposition == "clarify"


def test_input_policy_clears_false_document_clarification_when_attachment_present() -> None:
    classification = classify_input(_envelope("tạo cho tôi 5 task từ tài liệu này")).model_copy(
        update={
            "task": classify_input(_envelope("tạo cho tôi 5 task từ tài liệu này")).task.model_copy(
                update={
                    "intent": "manage_project",
                    "domains": ("rag", "project"),
                    "ambiguity": "medium",
                    "missing_slots": ("document",),
                    "confidence": 0.85,
                }
            ),
            "constraints": classify_input(
                _envelope("tạo cho tôi 5 task từ tài liệu này")
            ).constraints.model_copy(
                update={
                    "disposition": "clarify",
                    "risk_level": "write",
                    "requires_evidence": True,
                    "clarification_question": (
                        "Bạn có thể cung cấp tài liệu mà bạn muốn tạo 5 task từ đó không?"
                    ),
                }
            ),
        }
    )
    context = ClassificationContext(
        space_id=ContextFact(value="space-1", source="space", scope="space"),
        document_ids=(ContextFact(value="doc-1810", source="user_explicit", scope="turn"),),
        attached_sources=(
            ContextFact(
                value="1810.04805v2.pdf (id=doc-1810)",
                source="user_explicit",
                scope="turn",
            ),
        ),
    )

    reconciled = apply_input_policy(classification, classification_context=context)

    assert reconciled.task.missing_slots == ()
    assert reconciled.task.ambiguity == "low"
    assert reconciled.constraints.clarification_question is None
    assert reconciled.constraints.disposition == "human_approval"
    assert reconciled.constraints.requires_approval is True
    assert is_blocking_clarification(reconciled) is False


def test_input_policy_keeps_clarification_when_document_not_in_context() -> None:
    classification = classify_input(_envelope("tạo cho tôi 5 task từ tài liệu này")).model_copy(
        update={
            "task": classify_input(_envelope("tạo cho tôi 5 task từ tài liệu này")).task.model_copy(
                update={
                    "ambiguity": "medium",
                    "missing_slots": ("document",),
                    "confidence": 0.85,
                }
            ),
            "constraints": classify_input(
                _envelope("tạo cho tôi 5 task từ tài liệu này")
            ).constraints.model_copy(
                update={
                    "disposition": "clarify",
                    "risk_level": "write",
                    "clarification_question": "Bạn có thể cung cấp tài liệu?",
                }
            ),
        }
    )

    reconciled = apply_input_policy(classification, classification_context=ClassificationContext())

    assert reconciled.task.missing_slots == ("document",)
    assert reconciled.constraints.disposition == "clarify"
    assert is_blocking_clarification(reconciled) is True


def test_input_policy_does_not_match_context_slots_by_substring() -> None:
    classification = classify_input(_envelope("review request")).model_copy(
        update={
            "task": classify_input(_envelope("review request")).task.model_copy(
                update={"ambiguity": "medium", "missing_slots": ("doctor_id", "resource_id")}
            ),
            "constraints": classify_input(_envelope("review request")).constraints.model_copy(
                update={"disposition": "clarify", "requires_evidence": True}
            ),
        }
    )
    context = ClassificationContext(
        document_ids=(ContextFact(value="doc-1", source="user_explicit", scope="turn"),),
        space_id=ContextFact(value="space-1", source="space", scope="space"),
    )

    reconciled = apply_input_policy(classification, classification_context=context)

    assert reconciled.task.missing_slots == ("doctor_id", "resource_id")
    assert reconciled.constraints.disposition == "clarify"


def test_policy_carries_approval_into_routing_and_delegation_plan() -> None:
    classification = apply_input_policy(
        classify_input(_envelope("Tạo task mới trong project")).model_copy(
            update={
                "constraints": classify_input(
                    _envelope("Tạo task mới trong project")
                ).constraints.model_copy(update={"risk_level": "write"})
            }
        )
    )
    decision = apply_classification_to_routing(
        RouteDecision(mode="agent"), classification.constraints
    )

    assert decision.risk_level == "write"
    assert decision.requires_approval is True
    assert decision.disposition == "human_approval"


def test_policy_does_not_directly_execute_low_confidence_request() -> None:
    classification = classify_input(_envelope("Giúp tôi với việc này"))

    safe = apply_input_policy(classification)

    assert safe.task.confidence == 0.7
    assert safe.task.ambiguity == "medium"
    assert safe.constraints.disposition == "clarify"


def test_classification_observation_excludes_user_content() -> None:
    envelope = _envelope("Tìm paper bí mật về multi-agent")
    observation = build_classification_observation(envelope, classify_input(envelope))

    assert observation["request_id"] == "req-1"
    assert observation["classifier_version"] == "rules-v3-l5-taxonomy"
    assert "bí mật" not in str(observation)
    assert "messages" not in observation


def test_classification_metrics_count_safety_signals() -> None:
    metrics = ClassificationMetrics()

    metrics.record(
        confidence=0.2,
        ambiguity="high",
        risk_level="destructive",
        requires_approval=True,
    )
    metrics.record(
        confidence=0.9,
        ambiguity="low",
        risk_level="read",
        requires_approval=False,
    )

    assert metrics.snapshot() == {
        "total": 2,
        "ambiguity:high": 1,
        "risk:destructive": 1,
        "confidence:0.00-0.49": 1,
        "low_confidence": 1,
        "approval_required": 1,
        "ambiguity:low": 1,
        "risk:read": 1,
        "confidence:0.80-1.00": 1,
    }
    assert metrics.health_snapshot()["alerts"] == {
        "low_confidence_rate_high": True,
        "approval_rate_high": True,
    }
