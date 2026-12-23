"""Least-privilege context projection for specialist agents."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from ai.shared.contracts.control_plane import ContextSelectionMode
from ai.shared.contracts.workflow.context import (
    AgentScopedContext,
    WorkflowContext,
    normalize_workflow_context,
)
from ai.shared.contracts.workflow.context_plan import ContextPlan

_COMMON_KEYS = frozenset(
    {
        "schema_version",
        "request_id",
        "trace_id",
        "chat_id",
        "space_id",
        "page_id",
        "document_ids",
        "intent_hint",
        "active_topic",
        "space_constraints",
        "dialogue_slots",
        "current_artifact",
    }
)

_AGENT_KEYS: dict[str, frozenset[str]] = {
    "editor_agent": frozenset(
        {
            "active_file_id",
            "active_file_path",
            "filename",
            "file_content",
            "selection",
            "user_selection",
            "cursor_line",
            "cursor_column",
            "cursor_context",
            "selection_start_line",
            "selection_end_line",
            "selection_start_column",
            "selection_end_column",
            "context_before",
            "context_after",
            "current_section",
            "current_environment",
            "document_structure",
            "document_structure_summary",
            "compile_errors",
            "use_rag",
            "space_memory",
        }
    ),
    "rag_agent": frozenset(
        {
            "documents",
            "attached_sources",
            "images",
            "external_sources",
            "scope_type",
            "source_types",
            "reader_context",
            "space_memory",
            "search_mode",
            "allowed_domains",
            "blocked_domains",
            "target_urls",
        }
    ),
    "web_search_agent": frozenset(
        {
            "external_sources",
            "allowed_domains",
            "blocked_domains",
            "target_urls",
            "search_mode",
        }
    ),
    "library_agent": frozenset({"documents", "attached_sources", "space_memory", "search_mode"}),
    "project_agent": frozenset(
        {
            "space_id",
            "project_name",
            "active_module",
            "scope_type",
            "experiments",
            "space_memory",
        }
    ),
    "experiment_agent": frozenset(
        {"space_id", "active_module", "scope_type", "experiments", "space_memory"}
    ),
}


def scope_agent_context(
    context: Mapping[str, Any] | None,
    agent: str,
    *,
    task_id: str = "",
    plan: ContextPlan | None = None,
    mode: ContextSelectionMode = "scoped",
) -> AgentScopedContext:
    """Return a scoped context together with redaction metadata."""

    normalized = normalize_workflow_context(context)
    role_keys = _AGENT_KEYS.get(agent, frozenset())
    planned_keys = frozenset(plan.agent_keys.get(agent, ())) if plan is not None else frozenset()
    allowed = (
        _COMMON_KEYS
        if mode == "common_only"
        else _COMMON_KEYS | role_keys | (planned_keys & role_keys)
    )
    selected = {key: value for key, value in normalized.items() if key in allowed}
    extension_values = normalized.get("extensions")
    if isinstance(extension_values, Mapping):
        selected["extensions"] = {
            key: value
            for key, value in extension_values.items()
            if key in _AGENT_KEYS.get(agent, ())
        }
    if task_id:
        selected["task_id"] = task_id
    redacted = tuple(sorted(key for key in normalized if key not in selected))
    return cast(
        AgentScopedContext,
        {
            "schema_version": selected.get("schema_version", "1"),
            "agent": agent,
            "task_id": task_id,
            "values": selected,
            "redacted_keys": redacted,
        },
    )


def select_agent_context(
    context: Mapping[str, Any] | None,
    agent: str,
    *,
    task_id: str = "",
    plan: ContextPlan | None = None,
    mode: ContextSelectionMode = "scoped",
) -> WorkflowContext:
    """Return only common and role-relevant context for one agent."""

    scoped = scope_agent_context(context, agent, task_id=task_id, plan=plan, mode=mode)
    return cast(WorkflowContext, scoped.get("values") or {})


__all__ = ["scope_agent_context", "select_agent_context"]
