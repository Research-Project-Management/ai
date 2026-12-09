"""Internal LangGraph JSON/msgpack-safe state definition for `experiment_agent` (Ring 2a)."""

from typing import Any

from typing_extensions import TypedDict

from ai.shared.contracts.agent_spec import CitationItem
from ai.shared.contracts.run_control import RunUsage


class ExperimentState(TypedDict, total=False):
    """Typed state flowing through the 5-node `experiment_agent` StateGraph."""

    query: str
    conversation_tail: list[str]
    peer_findings: list[dict[str, Any]]
    space_id: str
    effective_space_id: str
    scope_type: str
    project_id: str | None
    user_id: str
    selected_group_id: str | None
    active_experiment_id: str | None
    active_run_id: str | None
    selected_run_ids: list[str]
    raw_context: dict[str, Any]
    context_snapshot_text: str
    experiments_cache: list[dict[str, Any]]
    runs_cache: list[dict[str, Any]]
    exported_assets: list[dict[str, Any]]
    widgets: list[dict[str, Any]]
    step: int
    pending_calls: list[dict[str, Any]]
    approved_calls: list[dict[str, Any]]
    clarify_questions: list[str]
    observations: list[dict[str, Any]]
    citations: list[CitationItem]
    draft_answer: str
    final_answer: str
    usage: RunUsage
    done: bool
