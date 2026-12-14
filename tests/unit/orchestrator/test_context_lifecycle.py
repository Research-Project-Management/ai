"""Tests for workflow context construction, scoping, and updates."""

from datetime import UTC, datetime

from ai.orchestrator.context.builder import build_workflow_context
from ai.orchestrator.context.selector import scope_agent_context, select_agent_context
from ai.orchestrator.context.updates import apply_context_updates
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeWorkspace, InputEnvelope


def _envelope() -> InputEnvelope:
    message = EnvelopeMessage(role="user", content="continue", sequence=0)
    return InputEnvelope(
        request_id="req-1",
        trace_id="trace-1",
        conversation_id="chat-1",
        received_at=datetime.now(UTC),
        channel="chat",
        stateless=False,
        workspace=EnvelopeWorkspace(space_id="space-1", page_id="page-1", document_ids=("doc-1",)),
        raw_messages=(message,),
        messages=(message,),
        request_context={"active_file_path": "main.tex", "locale": "vi"},
    )


def test_builder_uses_envelope_scope_as_authoritative() -> None:
    context = build_workflow_context(
        _envelope(),
        existing={"space_id": "spoofed", "active_topic": "methods"},
    )

    assert context["space_id"] == "space-1"
    assert context["page_id"] == "page-1"
    assert context["active_file_path"] == "main.tex"
    assert context["locale"] == "vi"


def test_builder_preserves_context_page_when_workspace_scope_is_empty() -> None:
    envelope = _envelope().model_copy(
        update={
            "workspace": EnvelopeWorkspace(
                space_id="space-1",
                page_id=None,
                document_ids=(),
            ),
            "request_context": {"page_id": "page-from-context"},
        }
    )

    context = build_workflow_context(envelope)

    assert context["page_id"] == "page-from-context"


def test_selector_keeps_role_relevant_context_and_hides_unrelated_context() -> None:
    context = select_agent_context(
        {
            "space_id": "space-1",
            "file_content": "content",
            "target_urls": ("https://example.com",),
            "project_id": "project-1",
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


def test_context_updates_cannot_overwrite_request_scope() -> None:
    context = apply_context_updates(
        {"space_id": "space-1", "extensions": {"old": True}},
        {"space_id": "space-2", "active_topic": "results", "extensions": {"new": True}},
        source="planner",
    )

    assert context["space_id"] == "space-1"
    assert context["active_topic"] == "results"
    assert context["extensions"] == {"old": True, "new": True, "last_update_source": "planner"}
