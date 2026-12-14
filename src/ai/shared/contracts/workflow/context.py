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
    active_file_path: str
    filename: str
    file_content: str
    selection: str
    active_module: str
    allowed_domains: tuple[str, ...]
    blocked_domains: tuple[str, ...]
    target_urls: tuple[str, ...]
    attached_sources: list[dict[str, Any]] | tuple[dict[str, Any], ...]
    external_sources: list[dict[str, Any]] | tuple[dict[str, Any], ...]
    workspace_memory: dict[str, Any]
    active_topic: str
    current_artifact: dict[str, Any]
    workspace_constraints: tuple[str, ...]
    dialogue_slots: dict[str, Any]
    intent_hint: str
    plan_mode: str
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
