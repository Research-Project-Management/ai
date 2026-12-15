"""Typed context contract shared by the orchestration workflow and agents."""

from collections.abc import Mapping
from typing import Any, cast

from typing_extensions import TypedDict

from ai.shared.contracts.versioning import ContractSchemaVersion


class WorkflowContext(TypedDict, total=False):
    """Context values available to routing, planning, and specialist agents.

    Named fields are the stable cross-agent vocabulary. Agent-specific values
    belong under ``extensions`` so the shared workflow does not grow a new
    top-level key for every capability.
    """

    schema_version: ContractSchemaVersion
    request_id: str
    trace_id: str
    space_id: str
    chat_id: str
    page_id: str | None
    document_ids: tuple[str, ...]
    project_id: str
    project_name: str
    user_id: str
    active_file_id: str | None
    active_file_path: str
    filename: str
    file_content: str
    selection: str
    user_selection: str | dict[str, Any]
    cursor_line: int
    cursor_column: int
    cursor_context: str
    selection_start_line: int
    selection_end_line: int
    selection_start_column: int
    selection_end_column: int
    context_before: str
    context_after: str
    current_section: str
    current_environment: str
    document_structure: str | list[dict[str, Any]]
    document_structure_summary: str
    compile_errors: Any
    use_rag: bool
    active_module: str
    allowed_domains: tuple[str, ...]
    blocked_domains: tuple[str, ...]
    target_urls: tuple[str, ...]
    attached_sources: list[dict[str, Any]] | tuple[dict[str, Any], ...]
    external_sources: list[dict[str, Any]] | tuple[dict[str, Any], ...]
    space_memory: dict[str, Any]
    active_topic: str
    current_artifact: dict[str, Any]
    space_constraints: tuple[str, ...]
    dialogue_slots: dict[str, Any]
    intent_hint: str
    plan_mode: bool | str
    preset_id: str
    search_mode: str
    scope_type: str
    source_types: list[str] | tuple[str, ...]
    experiments: dict[str, Any]
    reader_context: dict[str, Any]
    user_profile: dict[str, Any]
    extensions: dict[str, Any]


class AgentScopedContext(TypedDict, total=False):
    """Context projection delivered to one specialist invocation."""

    schema_version: ContractSchemaVersion
    agent: str
    task_id: str
    values: WorkflowContext
    redacted_keys: tuple[str, ...]


def normalize_workflow_context(raw: Mapping[str, Any] | None) -> WorkflowContext:
    """Normalize inbound context while preserving namespaced extension keys."""

    if not raw:
        return {}
    normalized = dict(raw)
    if isinstance(raw.get("extensions"), Mapping):
        normalized["extensions"] = dict(raw["extensions"])
    return cast(WorkflowContext, normalized)


__all__ = ["AgentScopedContext", "WorkflowContext", "normalize_workflow_context"]
