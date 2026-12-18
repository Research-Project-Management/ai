"""Controlled context updates emitted by orchestration rounds."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from ai.shared.contracts.workflow.context import (
    WorkflowContext,
    normalize_workflow_context,
)


def apply_context_updates(
    context: Mapping[str, Any] | None,
    updates: Mapping[str, Any] | None,
    *,
    source: str,
) -> WorkflowContext:
    """Apply a bounded update and record its producer in context extensions."""

    if not source.strip():
        raise ValueError("source must not be empty")
    current = normalize_workflow_context(context)
    if not updates:
        return current
    next_context = {**current}
    extensions = dict(current.get("extensions") or {})
    for key, value in updates.items():
        if key == "extensions" and isinstance(value, Mapping):
            extensions.update(value)
        elif key in {"request_id", "trace_id", "chat_id", "space_id", "page_id", "document_ids"}:
            continue
        else:
            next_context[key] = value
    extensions["last_update_source"] = source
    next_context["extensions"] = extensions
    return cast(WorkflowContext, next_context)


__all__ = ["apply_context_updates"]
