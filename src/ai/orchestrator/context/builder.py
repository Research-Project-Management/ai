"""Build canonical workflow context and extract user queries at the orchestration boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

from langchain_core.messages import HumanMessage

from ai.shared.contracts.reception import InputEnvelope
from ai.shared.contracts.versioning import CURRENT_CONTRACT_SCHEMA_VERSION
from ai.shared.contracts.workflow.context import (
    WorkflowContext,
    normalize_workflow_context,
)
from ai.shared.llm.output import extract_text


def latest_user_query(messages: Sequence[Any]) -> str:
    """Return the most recent non-empty user message as plain text."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            text = extract_text(message.content).strip()
        elif isinstance(message, Mapping) and message.get("role") == "user":
            text = extract_text(message.get("content", "")).strip()
        else:
            continue
        if text:
            return text
    return ""


def build_workflow_context(
    envelope: InputEnvelope | None,
    *,
    existing: Mapping[str, Any] | None = None,
) -> WorkflowContext:
    """Merge request context with authoritative envelope and space metadata."""

    base = normalize_workflow_context(existing)
    if envelope is None:
        return base
    request_context = normalize_workflow_context(envelope.request_context)
    context: dict[str, Any] = {**base, **request_context}
    page_id = envelope.space.page_id or context.get("page_id")
    context.update(
        {
            "schema_version": CURRENT_CONTRACT_SCHEMA_VERSION,
            "request_id": envelope.request_id,
            "trace_id": envelope.trace_id,
            "chat_id": envelope.conversation_id,
            "space_id": envelope.space.space_id,
            "space_type": envelope.space.space_type,
            "page_id": page_id,
            "document_ids": envelope.space.document_ids,
        }
    )
    return cast(WorkflowContext, context)


__all__ = ["build_workflow_context", "latest_user_query"]
