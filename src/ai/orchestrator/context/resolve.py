"""Resolve canonical business context and extract user queries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

from langchain_core.messages import HumanMessage

from ai.shared.contracts.business_context import BusinessContext
from ai.shared.contracts.reception import InputEnvelope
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


def resolve_business_context(
    envelope: InputEnvelope | None,
    *,
    existing: Mapping[str, Any] | None = None,
) -> WorkflowContext:
    """Project the canonical business context into the current flat seam."""

    base = normalize_workflow_context(existing)
    if envelope is None:
        return base
    resolved = BusinessContext.resolve(envelope, existing=base)
    return cast(WorkflowContext, resolved.to_workflow_context())


__all__ = ["resolve_business_context", "latest_user_query"]
