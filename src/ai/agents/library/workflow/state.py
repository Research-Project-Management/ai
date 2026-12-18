"""Internal LangGraph state definition for the `library_agent` subgraph."""

from typing import Any, Literal

from typing_extensions import TypedDict

from ai.agents.library.application.contracts import (
    LibraryLifecycleEvent,
    LibraryOperation,
)
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.run_control import RunUsage


class LibraryState(TypedDict, total=False):
    """JSON/msgpack-safe state passing through `plan_and_act -> policy_gate -> execute_and_verify -> synthesize_response`."""

    query: str
    conversation_tail: list[str]
    space_id: str
    user_id: str
    scope_type: Literal["auto", "personal", "project"]
    attached_items: list[dict[str, Any]]
    peer_findings: list[dict[str, Any]]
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
    operation: LibraryOperation
    lifecycle_events: list[LibraryLifecycleEvent]
    verification: dict[str, Any]
