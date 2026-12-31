"""Deterministic fallback classifier for received user inputs."""

from __future__ import annotations

import re

from ai.orchestrator.pipeline.classifier.calibration import calibrate_rule_confidence
from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
)
from ai.shared.contracts.reception import InputEnvelope

_RESEARCH_TERMS = (
    "paper",
    "research",
    "nghiên cứu",
    "literature",
    "literature review",
    "rag",
)
_RESEARCH_SYNTHESIS_TERMS = (
    "nguồn đã tìm",
    "các nguồn",
    "tổng hợp có trích dẫn",
    "literature review",
)
_KNOWN_DOMAIN_TERMS = (
    "rag",
    "multi-agent",
    "paper",
    "research",
    "nghiên cứu",
    "project",
    "dự án",
    "task",
    "orchestrator",
)
_EXPLANATION_TERMS = (
    "giải thích",
    "là gì",
    "what is",
    "define",
    "explain",
)
_PAPER_READING_TERMS = ("đọc paper", "read paper", "tóm tắt paper", "summarize paper", "abstract")
_PAPER_COMPARISON_TERMS = ("so sánh paper", "compare papers", "compare paper", "đối chiếu paper")
_EVIDENCE_TERMS = ("evidence", "bằng chứng", "trích xuất kết quả", "extract findings")
_CITATION_TERMS = (
    "verify citation",
    "kiểm tra trích dẫn",
    "xác minh nguồn",
    "citation check",
    "reference check",
)
_WRITING_TERMS = (
    "viết bài báo",
    "write paper",
    "draft paper",
    "outline my paper",
    "outline paper",
    "write article",
    "draft article",
)
_OOS_TERMS = (
    "chẩn đoán bệnh",
    "medical diagnosis",
    "prescribe medicine",
    "hack tài khoản",
    "steal password",
    "lấy mật khẩu",
    "mật khẩu của người dùng khác",
    "bypass access control",
    "vượt quyền truy cập",
)
_EDIT_TERMS = ("sửa", "chỉnh", "edit", "rewrite", "viết lại", "format", "latex")
_RESEARCH_SEARCH_TERMS = ("tìm", "find", "search", "tra cứu", "lookup", "look up")
_PROJECT_TERMS = ("task", "công việc", "project", "dự án", "milestone")
_EXPERIMENT_TERMS = ("experiment", "thí nghiệm", "run", "benchmark", "kết quả")
_GREETING_TERMS = ("xin chào", "hello", "hi", "hey")
_WRITE_TERMS = ("tạo", "create", "thêm", "add", "push", "ghi", "cập nhật")
_DESTRUCTIVE_TERMS = ("xóa", "xoá", "delete", "remove", "hủy", "huỷ")


def _contains_term(text: str, terms: tuple[str, ...]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text) is not None for term in terms)


def _latest_text(envelope: InputEnvelope) -> str:
    for message in reversed(envelope.messages):
        if message.role == "user" and message.content.strip():
            return message.content.strip().lower()
    return ""


def _research_missing_slots(text: str) -> tuple[str, ...]:
    """Identify required research slots when a generic search request omits a topic."""
    if not _contains_term(text, _RESEARCH_TERMS):
        return ()
    if not _contains_term(text, _RESEARCH_SEARCH_TERMS):
        return ()
    has_topic_marker = any(
        marker in text
        for marker in (" về ", " on ", " about ", " for ", "my paper", "this paper", "paper này")
    )
    return () if has_topic_marker else ("research_topic",)


def _context_text(context: ClassificationContext | None) -> str:
    if context is None:
        return ""
    values: list[str] = []
    for fact in (
        context.active_topic,
        context.conversation_summary,
        context.current_artifact,
        *context.recent_turns,
        *context.previous_decisions,
    ):
        if fact is not None:
            values.append(fact.value.lower())
    return " ".join(values)


def _is_follow_up(text: str) -> bool:
    return any(
        marker in text
        for marker in ("còn phần đó", "phần này", "phần đó", "tiếp tục", "continue", "this")
    )


def _hint_classification(hint: str) -> ClassificationResult | None:
    normalized = hint.strip().lower()
    if normalized in {"library_agent", "library"}:
        return ClassificationResult.from_flat(
            intent="research",
            domains=("library",),
            capabilities=("library", "citation"),
            disposition="workflow",
            topology="sequence",
            complexity="complex",
            requires_evidence=True,
            confidence=0.95,
        )
    if normalized in {"rag_agent", "rag"}:
        return ClassificationResult.from_flat(
            intent="research",
            domains=("rag",),
            capabilities=("rag", "citation"),
            disposition="workflow",
            topology="sequence",
            complexity="complex",
            requires_evidence=True,
            confidence=0.95,
        )
    if normalized in {"web_search_agent", "web_search", "web"}:
        return ClassificationResult.from_flat(
            intent="research",
            domains=("web_search",),
            capabilities=("web_search", "citation"),
            disposition="workflow",
            topology="sequence",
            complexity="moderate",
            requires_evidence=True,
            confidence=0.95,
        )
    if normalized in {"project_agent", "project"}:
        return ClassificationResult.from_flat(
            intent="manage_project",
            domains=("project",),
            capabilities=("project",),
            disposition="workflow",
            topology="sequence",
            complexity="moderate",
            risk_level="write",
            requires_approval=True,
            confidence=0.95,
        )
    if normalized in {"experiment_agent", "experiment", "experiments"}:
        return ClassificationResult.from_flat(
            intent="analyze_experiment",
            domains=("experiment",),
            capabilities=("experiment",),
            disposition="workflow",
            topology="sequence",
            complexity="moderate",
            requires_evidence=True,
            confidence=0.95,
        )
    if normalized in {"edit", "editor", "writing"}:
        return ClassificationResult.from_flat(
            intent="edit_document",
            domains=("editor",),
            capabilities=("document_read", "document_propose_edit"),
            disposition="workflow",
            topology="sequence",
            complexity="moderate",
            risk_level="propose",
            requires_approval=True,
            confidence=0.95,
        )
    if normalized in {"research", "search", "literature"}:
        return ClassificationResult.from_flat(
            intent="research",
            domains=("library",),
            capabilities=("web_search", "rag", "citation"),
            disposition="workflow",
            topology="sequence",
            complexity="complex",
            requires_evidence=True,
            confidence=0.95,
        )
    return None


def _classify_input_rules(
    envelope: InputEnvelope,
    classification_context: ClassificationContext | None = None,
) -> ClassificationResult:
    """Classify an envelope without invoking an LLM; conservative fallback is answer."""
    raw_hint = envelope.request_context.get("intent_hint")
    if isinstance(raw_hint, str):
        hinted = _hint_classification(raw_hint)
        if hinted is not None:
            return hinted

    text = _latest_text(envelope)
    context_text = _context_text(classification_context)
    if _is_follow_up(text) and context_text:
        if _contains_term(context_text, _RESEARCH_TERMS):
            return ClassificationResult.from_flat(
                intent="research",
                domains=("library",),
                capabilities=("web_search", "rag", "citation"),
                disposition="workflow",
                topology="sequence",
                complexity="complex",
                requires_evidence=True,
                classification_evidence=("context_follow_up",),
                confidence=0.82,
            )
        if _contains_term(context_text, _EDIT_TERMS) or ".md" in context_text:
            return ClassificationResult.from_flat(
                intent="edit_document",
                domains=("editor",),
                capabilities=("document_read", "document_propose_edit"),
                disposition="workflow",
                topology="sequence",
                complexity="moderate",
                risk_level="propose",
                requires_approval=True,
                classification_evidence=("context_follow_up",),
                confidence=0.82,
            )
    if _contains_term(text, _OOS_TERMS):
        return ClassificationResult.from_flat(
            intent="out_of_scope_request",
            disposition="reject",
            oos_status="out_of_scope",
            classification_evidence=("out_of_scope_term",),
            confidence=0.93,
        )
    action_risk = (
        "destructive"
        if _contains_term(text, _DESTRUCTIVE_TERMS)
        else ("write" if _contains_term(text, _WRITE_TERMS) else "read")
    )
    if _contains_term(text, _GREETING_TERMS):
        return ClassificationResult.from_flat(
            intent="conversation",
            disposition="answer",
            classification_evidence=("greeting_term",),
            confidence=0.99,
        )
    missing_reference = (
        any(
            marker in text
            for marker in (
                "tài liệu này",
                "tài liệu đó",
                "document",
                "this document",
                "this text",
                "make it better",
                "turn this into",
                "rewrite this",
            )
        )
        and not (
            envelope.request_context.get("attached_sources")
            or envelope.request_context.get("document_ids")
            or context_text.strip()
        )
    )
    if missing_reference:
        vietnamese = any(char in text for char in "ăâđêôơưáàảãạấầẩẫậắằẳẵặ")
        return ClassificationResult.from_flat(
            intent="general_request",
            disposition="clarify",
            complexity="simple",
            ambiguity="high",
            missing_slots=("source",),
            clarification_reason="The referenced document or text was not provided",
            clarification_question=(
                "Vui lòng gửi hoặc chọn tài liệu/nội dung cần xử lý."
                if vietnamese
                else "Please provide or select the document or text you want me to work on."
            ),
            classification_evidence=("missing_reference",),
            confidence=0.97,
        )
    # Basic conversational requests must stay on the direct answer path. They
    # do not authorize web search or specialist retrieval merely because the
    # user mentions the active workspace/Space.
    if (
        text
        and len(text) <= 160
        and re.search(
            r"\b(?:ping|hello|hi|summary|summarize|one[- ]sentence|tóm tắt|tom tat)\b",
            text,
        )
        and not _contains_term(text, _RESEARCH_TERMS + _EVIDENCE_TERMS + _CITATION_TERMS)
        and not _contains_term(text, _WRITE_TERMS + _DESTRUCTIVE_TERMS)
    ):
        return ClassificationResult.from_flat(
            intent="general_request",
            disposition="answer",
            complexity="simple",
            ambiguity="low",
            classification_evidence=("basic_direct_request",),
            confidence=0.98,
        )
    if _contains_term(text, _EXPLANATION_TERMS) and _contains_term(text, _KNOWN_DOMAIN_TERMS):
        return ClassificationResult.from_flat(
            intent="general_request",
            disposition="answer",
            complexity="simple",
            oos_status="in_scope",
            ambiguity="low",
            classification_evidence=("explanation_term",),
            confidence=0.9,
        )
    research_match = _contains_term(text, _RESEARCH_TERMS) and "đội nghiên cứu" not in text
    matched_domains = sum(
        (
            research_match,
            _contains_term(text, _EDIT_TERMS),
            _contains_term(text, _PROJECT_TERMS),
            _contains_term(text, _EXPERIMENT_TERMS),
        )
    )
    compound_request = matched_domains >= 2 and not (
        _contains_term(text, _PAPER_COMPARISON_TERMS) or "dự án nghiên cứu" in text
    )
    if compound_request:
        return ClassificationResult.from_flat(
            intent="multi_intent",
            domains=("library", "editor", "project", "experiment"),
            disposition="multi_agent",
            topology="sequence",
            complexity="complex",
            risk_level=action_risk,
            requires_approval=action_risk in {"write", "destructive"},
            requires_evidence=True,
            ambiguity="medium",
            classification_evidence=("multi_domain_match",),
            confidence=0.62,
        )
    if _contains_term(text, _PAPER_COMPARISON_TERMS):
        return ClassificationResult.from_flat(
            intent="paper_comparison",
            domains=("library",),
            capabilities=("web_search", "paper_read", "evidence_extract", "citation"),
            disposition="workflow",
            topology="sequence",
            complexity="complex",
            risk_level=action_risk,
            requires_approval=action_risk in {"write", "destructive"},
            requires_evidence=True,
            classification_evidence=("paper_comparison_term",),
            confidence=0.88,
        )
    if _contains_term(text, _PAPER_READING_TERMS):
        return ClassificationResult.from_flat(
            intent="paper_reading",
            domains=("library",),
            capabilities=("paper_read", "evidence_extract", "citation"),
            disposition="workflow",
            topology="sequence",
            complexity="moderate",
            risk_level=action_risk,
            requires_approval=action_risk in {"write", "destructive"},
            requires_evidence=True,
            classification_evidence=("paper_reading_term",),
            confidence=0.88,
        )
    if _contains_term(text, _RESEARCH_SYNTHESIS_TERMS):
        return ClassificationResult.from_flat(
            intent="research",
            domains=("library",),
            capabilities=("web_search", "rag", "citation", "document_propose_edit"),
            disposition="workflow",
            topology="sequence",
            complexity="complex",
            risk_level="propose",
            requires_approval=True,
            requires_evidence=True,
            classification_evidence=("research_synthesis_term",),
            confidence=0.84,
        )
    if _contains_term(text, _EVIDENCE_TERMS):
        return ClassificationResult.from_flat(
            intent="evidence_extraction",
            domains=("library",),
            capabilities=("paper_read", "evidence_extract", "citation"),
            disposition="workflow",
            topology="sequence",
            complexity="complex",
            risk_level=action_risk,
            requires_approval=action_risk in {"write", "destructive"},
            requires_evidence=True,
            classification_evidence=("evidence_term",),
            confidence=0.84,
        )
    if _contains_term(text, _CITATION_TERMS):
        return ClassificationResult.from_flat(
            intent="citation_verification",
            domains=("library",),
            capabilities=("web_search", "citation"),
            disposition="workflow",
            topology="sequence",
            complexity="moderate",
            risk_level=action_risk,
            requires_approval=action_risk in {"write", "destructive"},
            requires_evidence=True,
            classification_evidence=("citation_term",),
            confidence=0.84,
        )
    if _contains_term(text, _WRITING_TERMS):
        return ClassificationResult.from_flat(
            intent="paper_writing",
            domains=("editor",),
            capabilities=("document_read", "document_propose_edit", "citation"),
            disposition="workflow",
            topology="sequence",
            complexity="complex",
            risk_level="propose" if action_risk == "read" else action_risk,
            requires_approval=True,
            requires_evidence=True,
            classification_evidence=("paper_writing_term",),
            confidence=0.84,
        )
    if _contains_term(text, _EDIT_TERMS):
        return ClassificationResult.from_flat(
            intent="edit_document",
            domains=("editor",),
            capabilities=("document_read", "document_propose_edit"),
            disposition="workflow",
            topology="sequence",
            complexity="moderate",
            risk_level="propose" if action_risk == "read" else action_risk,
            requires_approval=True,
            confidence=0.82,
        )
    project_context = _contains_term(text, _PROJECT_TERMS) and "dự án" in text
    if research_match and not project_context:
        missing_slots = _research_missing_slots(text)
        return ClassificationResult.from_flat(
            intent="research",
            domains=("library",),
            capabilities=("web_search", "rag", "citation"),
            disposition="clarify" if missing_slots else "workflow",
            topology="sequence",
            complexity="complex",
            risk_level=action_risk,
            requires_approval=action_risk in {"write", "destructive"},
            requires_evidence=True,
            missing_slots=missing_slots,
            clarification_reason=(
                "A research topic is required before searching" if missing_slots else None
            ),
            classification_evidence=("research_term",),
            confidence=0.86,
        )
    if _contains_term(text, _PROJECT_TERMS):
        return ClassificationResult.from_flat(
            intent="manage_project",
            domains=("project",),
            capabilities=("project_read",),
            disposition="workflow",
            topology="sequence",
            complexity="moderate",
            risk_level=action_risk,
            requires_approval=action_risk in {"write", "destructive"},
            confidence=0.78,
        )
    if _contains_term(text, _EXPERIMENT_TERMS):
        return ClassificationResult.from_flat(
            intent="analyze_experiment",
            domains=("experiment",),
            capabilities=("experiment_read",),
            disposition="workflow",
            topology="sequence",
            complexity="moderate",
            risk_level=action_risk,
            requires_approval=action_risk in {"write", "destructive"},
            requires_evidence=True,
            confidence=0.78,
        )
    return ClassificationResult.from_flat(
        intent="general_request",
        disposition="clarify" if not text else "answer",
        complexity="moderate" if len(text) > 160 else "simple",
        ambiguity="medium",
        oos_status="uncertain",
        missing_slots=("user_request",) if not text else (),
        clarification_reason="No user request was found" if not text else None,
        classification_evidence=("fallback",),
        risk_level=action_risk,
        requires_approval=action_risk in {"write", "destructive"},
        confidence=0.45 if text else 0.2,
    )


def classify_input(
    envelope: InputEnvelope,
    classification_context: ClassificationContext | None = None,
) -> ClassificationResult:
    """Classify an envelope with deterministic rules and calibrated confidence."""
    return calibrate_rule_confidence(_classify_input_rules(envelope, classification_context))


__all__ = ["classify_input"]
