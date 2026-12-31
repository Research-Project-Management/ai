"""Tests for workflow context construction, scoping, and updates."""

from datetime import UTC, datetime

from ai.harness.security.airgap import scrub_airgap_context
from ai.orchestrator.context.resolve import resolve_business_context
from ai.orchestrator.context.select import scope_agent_context, select_agent_context
from ai.orchestrator.context.update import apply_context_updates
from ai.shared.contracts.business_context import BusinessContext
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope


def _envelope() -> InputEnvelope:
    message = EnvelopeMessage(role="user", content="continue", sequence=0)
    return InputEnvelope(
        request_id="req-1",
        trace_id="trace-1",
        conversation_id="chat-1",
        received_at=datetime.now(UTC),
        channel="chat",
        stateless=False,
        space=EnvelopeSpace(
            space_id="space-1", space_type="project", page_id="page-1", document_ids=("doc-1",)
        ),
        raw_messages=(message,),
        messages=(message,),
        request_context={"active_file_path": "main.tex", "locale": "vi"},
    )


def test_builder_uses_envelope_scope_as_authoritative() -> None:
    context = resolve_business_context(
        _envelope(),
        existing={"space_id": "spoofed", "active_topic": "methods"},
    )

    assert context["space_id"] == "space-1"
    assert context["page_id"] == "page-1"
    assert context["active_file_path"] == "main.tex"
    assert context["locale"] == "vi"


def test_business_context_resolver_has_one_authoritative_scope() -> None:
    resolved = BusinessContext.resolve(
        _envelope(),
        existing={"space_id": "spoofed", "space_type": "personal", "active_topic": "methods"},
    )

    assert resolved.space.space_id == "space-1"
    assert resolved.space.space_type == "project"
    assert resolved.facts["active_topic"] == "methods"
    assert "space_id" not in resolved.facts
    assert "space_type" not in resolved.facts


def test_builder_preserves_context_page_when_space_scope_is_empty() -> None:
    envelope = _envelope().model_copy(
        update={
            "space": EnvelopeSpace(
                space_id="space-1",
                space_type="project",
                page_id=None,
                document_ids=(),
            ),
            "request_context": {"page_id": "page-from-context"},
        }
    )

    context = resolve_business_context(envelope)

    assert context["page_id"] == "page-from-context"


def test_selector_keeps_role_relevant_context_and_hides_unrelated_context() -> None:
    context = select_agent_context(
        {
            "space_id": "space-1",
            "file_content": "content",
            "target_urls": ("https://example.com",),
            "secret_token": "do-not-forward",
        },
        "editor_agent",
        task_id="task-1",
    )

    assert context["file_content"] == "content"
    assert context["space_id"] == "space-1"
    assert context["task_id"] == "task-1"
    assert "target_urls" not in context
    assert "secret_token" not in context


def test_scoped_context_records_redactions_for_audit() -> None:
    scoped = scope_agent_context(
        {"space_id": "space-1", "file_content": "content", "secret_token": "hidden"},
        "editor_agent",
        task_id="task-1",
    )

    assert scoped["agent"] == "editor_agent"
    assert scoped["values"]["file_content"] == "content"
    assert scoped["redacted_keys"] == ("secret_token",)


def test_common_only_context_selection_is_an_explicit_ablation() -> None:
    selected = select_agent_context(
        {"space_id": "space-1", "file_content": "content", "secret_token": "hidden"},
        "editor_agent",
        task_id="task-1",
        mode="common_only",
    )

    assert selected == {"space_id": "space-1", "task_id": "task-1"}


def test_context_updates_cannot_overwrite_request_scope() -> None:
    context = apply_context_updates(
        {"space_id": "space-1", "extensions": {"old": True}},
        {"space_id": "space-2", "active_topic": "results", "extensions": {"new": True}},
        source="planner",
    )

    assert context["space_id"] == "space-1"
    assert context["active_topic"] == "results"
    assert context["extensions"] == {"old": True, "new": True, "last_update_source": "planner"}


def test_selector_preserves_reader_and_editor_ide_fields_and_redacts_for_airgap() -> None:
    full_context = {
        "space_id": "space-1",
        "active_file_id": "file-123",
        "user_selection": "x = y + z",
        "cursor_column": 14,
        "cursor_context": "surrounding text",
        "selection_start_line": 10,
        "selection_end_line": 12,
        "context_before": "before text",
        "context_after": "after text",
        "current_section": "Methodology",
        "current_environment": "equation",
        "document_structure_summary": "1 Intro, 2 Methods",
        "use_rag": True,
        "reader_context": {"doc_id": "doc-1", "page": 4, "selected_text": "theorem"},
        "source_types": ["file", "library"],
        "allowed_domains": ("arxiv.org",),
    }

    rag_ctx = select_agent_context(full_context, "rag_agent")
    assert rag_ctx["reader_context"] == {"doc_id": "doc-1", "page": 4, "selected_text": "theorem"}
    assert rag_ctx["source_types"] == ["file", "library"]

    editor_ctx = select_agent_context(full_context, "editor_agent")
    assert editor_ctx["active_file_id"] == "file-123"
    assert editor_ctx["user_selection"] == "x = y + z"
    assert editor_ctx["cursor_column"] == 14
    assert editor_ctx["cursor_context"] == "surrounding text"
    assert editor_ctx["selection_start_line"] == 10
    assert editor_ctx["selection_end_line"] == 12
    assert editor_ctx["context_before"] == "before text"
    assert editor_ctx["context_after"] == "after text"
    assert editor_ctx["current_section"] == "Methodology"
    assert editor_ctx["current_environment"] == "equation"
    assert editor_ctx["document_structure_summary"] == "1 Intro, 2 Methods"
    assert editor_ctx["use_rag"] is True

    web_ctx = select_agent_context(full_context, "web_search_agent")
    assert "reader_context" not in web_ctx
    assert "user_selection" not in web_ctx
    assert "context_before" not in web_ctx
    assert "context_after" not in web_ctx
    assert "document_structure_summary" not in web_ctx

    cleaned, scrubbed = scrub_airgap_context(full_context, target_is_air_gapped=True)
    assert scrubbed == 7
    for key in (
        "active_file_id",
        "user_selection",
        "cursor_context",
        "context_before",
        "context_after",
        "document_structure_summary",
        "reader_context",
    ):
        assert key not in cleaned
    assert cleaned["allowed_domains"] == ("arxiv.org",)
