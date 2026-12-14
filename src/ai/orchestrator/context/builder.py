"""Build the canonical workflow context at the orchestration boundary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from ai.shared.contracts.reception import InputEnvelope
from ai.shared.contracts.versioning import CURRENT_CONTRACT_SCHEMA_VERSION
from ai.shared.contracts.workflow.context import WorkflowContext, normalize_workflow_context


def build_workflow_context(
    envelope: InputEnvelope | None,
    *,
    existing: Mapping[str, Any] | None = None,
) -> WorkflowContext:
    """Merge request context with authoritative envelope and workspace metadata."""

    base = normalize_workflow_context(existing)
    if envelope is None:
        return base
    request_context = normalize_workflow_context(envelope.request_context)
    context: dict[str, Any] = {**base, **request_context}
    page_id = envelope.workspace.page_id or context.get("page_id")
    context.update(
        {
            "schema_version": CURRENT_CONTRACT_SCHEMA_VERSION,
            "request_id": envelope.request_id,
            "trace_id": envelope.trace_id,
            "chat_id": envelope.conversation_id,
            "space_id": envelope.workspace.space_id,
            "page_id": page_id,
            "document_ids": envelope.workspace.document_ids,
        }
    )
    return cast(WorkflowContext, context)


__all__ = ["build_workflow_context"]
