"""Bounded context projection for task classification."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ai.shared.contracts.classification import (
    ClassificationContext,
    ContextFact,
    ContextScope,
    ContextSource,
)
from ai.shared.contracts.space_identity import read_space_identity
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.output import extract_text

_MAX_ITEM_CHARS = 500


def _bounded_text(value: Any, *, limit: int = _MAX_ITEM_CHARS) -> str | None:
    text = extract_text(value).strip()
    return text[:limit] or None


def _bounded_items(values: Any, *, limit: int) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple, set)):
        return ()
    items: list[str] = []
    for value in values:
        text = _bounded_text(value)
        if text and text not in items:
            items.append(text)
        if len(items) >= limit:
            break
    return tuple(items)


def _fact(
    value: Any,
    *,
    source: ContextSource,
    scope: ContextScope,
    confidence: float = 1.0,
    updated_at: str | None = None,
) -> ContextFact | None:
    text = _bounded_text(value)
    if not text:
        return None
    return ContextFact(
        value=text,
        source=source,
        scope=scope,
        confidence=confidence,
        updated_at=updated_at,
    )


def _fact_items(
    values: Any,
    *,
    source: ContextSource,
    scope: ContextScope,
    limit: int,
    updated_at: str | None = None,
) -> tuple[ContextFact, ...]:
    return tuple(
        item
        for item in (
            _fact(
                value,
                source=source,
                scope=scope,
                updated_at=updated_at,
            )
            for value in _bounded_items(values, limit=limit)
        )
        if item
    )


def _format_attached_source(value: Any) -> str | None:
    if isinstance(value, Mapping):
        for key in (
            "title",
            "name",
            "filename",
            "file_name",
            "label",
            "url",
            "source_id",
            "file_id",
            "id",
            "document_id",
        ):
            candidate = _bounded_text(value.get(key))
            if candidate:
                source_id = _bounded_text(
                    value.get("source_id")
                    or value.get("file_id")
                    or value.get("id")
                    or value.get("document_id")
                )
                if source_id and source_id != candidate:
                    return f"{candidate} (id={source_id})"[:_MAX_ITEM_CHARS]
                return candidate
        return None
    return _bounded_text(value)


def _attached_source_items(values: Any, *, limit: int) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple, set)):
        return ()
    items: list[str] = []
    for value in values:
        text = _format_attached_source(value)
        if text and text not in items:
            items.append(text)
        if len(items) >= limit:
            break
    return tuple(items)


def build_classification_context(state: WorkflowState) -> ClassificationContext:
    """Project bounded, relevant state into classifier context without raw history."""
    raw_context = state.get("context")
    request_context: Mapping[str, Any] = raw_context if isinstance(raw_context, Mapping) else {}
    summary = state.get("session_summary")
    envelope = state.get("input_envelope")
    updated_at = envelope.received_at.isoformat() if envelope is not None else None
    identity = read_space_identity(request_context)
    raw_document_ids = request_context.get("document_ids") or ()
    attached_source_values = _attached_source_items(
        request_context.get("attached_sources"), limit=10
    )
    recent_messages = state.get("messages", [])[-6:]
    recent_turn_values = tuple(
        item
        for item in (
            _bounded_text(
                f"{getattr(message, 'type', getattr(message, 'role', 'message'))}: "
                f"{extract_text(getattr(message, 'content', ''))}"
            )
            for message in recent_messages[:-1]
        )
        if item
    )
    outputs = state.get("agent_outputs", [])
    unresolved = [
        question
        for output in outputs
        for question in _bounded_items(output.artifacts.get("unresolved_questions"), limit=8)
    ]
    route = state.get("routing_decision")
    previous_decisions = _bounded_items(
        (
            route.plan_summary if route is not None else None,
            route.reasoning if route is not None else None,
            state.get("plan_summary"),
        ),
        limit=6,
    )
    slots = request_context.get("dialogue_slots")
    return ClassificationContext(
        active_topic=_fact(
            request_context.get("active_topic"),
            source="user_explicit",
            scope="thread",
            updated_at=updated_at,
        ),
        space_id=_fact(
            identity.space_id if identity is not None else None,
            source="space",
            scope="space",
            updated_at=updated_at,
        ),
        space_type=_fact(
            identity.space_type if identity is not None else None,
            source="space",
            scope="space",
            updated_at=updated_at,
        ),
        project_name=_fact(
            request_context.get("project_name"),
            source="space",
            scope="space",
            updated_at=updated_at,
        ),
        document_ids=_fact_items(
            raw_document_ids,
            source="user_explicit",
            scope="turn",
            limit=10,
            updated_at=updated_at,
        ),
        attached_sources=_fact_items(
            attached_source_values,
            source="user_explicit",
            scope="turn",
            limit=10,
            updated_at=updated_at,
        ),
        conversation_summary=_fact(
            summary.text if summary else None,
            source="system_derived",
            scope="thread",
            updated_at=updated_at,
        ),
        current_artifact=_fact(
            request_context.get("current_artifact"),
            source="space",
            scope="space",
            updated_at=updated_at,
        ),
        recent_turns=_fact_items(
            recent_turn_values,
            source="conversation",
            scope="thread",
            limit=6,
            updated_at=updated_at,
        ),
        unresolved_questions=_fact_items(
            tuple(dict.fromkeys(unresolved)),
            source="agent",
            scope="thread",
            limit=8,
            updated_at=updated_at,
        ),
        previous_decisions=_fact_items(
            previous_decisions,
            source="system_derived",
            scope="thread",
            limit=6,
            updated_at=updated_at,
        ),
        space_constraints=_fact_items(
            request_context.get("space_constraints"),
            source="space",
            scope="space",
            limit=8,
            updated_at=updated_at,
        ),
        dialogue_slots=_fact_items(
            slots,
            source="user_explicit",
            scope="thread",
            limit=12,
            updated_at=updated_at,
        ),
    )


__all__ = ["build_classification_context"]
