"""External entrypoint for `library_agent`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from ai.agents.library.application.contracts import LibraryOperation
from ai.agents.library.application.service import LibraryApplication
from ai.agents.library.manifest import AGENT_CAPABILITIES, AGENT_DESCRIPTION, AGENT_NAME
from ai.agents.library.workflow.graph import build_library_subgraph
from ai.shared.agent_runtime.entrypoint import build_tool_agent_entrypoint
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.hooks import ToolHook
from ai.shared.contracts.sources import parse_attached_sources
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.events import ToolEventPublisher
from ai.shared.workflow.plan import ToolAgentConfig
from ai.shared.workflow.turn import extract_peer_findings

_DEFAULT_LIBRARY_AGENT_CONFIG = ToolAgentConfig(max_steps=5, timeout_seconds=60.0)


def _parse_space_type(raw_space_type: str) -> Literal["personal", "project"]:
    if raw_space_type == "personal":
        return "personal"
    if raw_space_type == "project":
        return "project"
    raise ValueError("AI Library requires a verified space_type")


def build_library_agent_definition(
    llm: ChatRunnable,
    application: LibraryApplication,
    *,
    config: ToolAgentConfig | None = None,
    event_publisher: ToolEventPublisher | None = None,
    hooks: Sequence[ToolHook] = (),
) -> AgentDefinition:
    """Build the pluggable `library_agent` definition with HITL-gated write actions."""
    agent_config = config or _DEFAULT_LIBRARY_AGENT_CONFIG
    subgraph = build_library_subgraph(
        llm,
        application,
        config=agent_config,
        event_publisher=event_publisher,
        hooks=hooks,
    )

    def _extra_state(
        state: WorkflowState, context: dict[str, Any], configurable: dict[str, Any]
    ) -> dict[str, Any]:
        raw_space_type = (
            str(context.get("space_type") or configurable.get("space_type") or "")
            .strip()
            .lower()
        )
        space_type = _parse_space_type(raw_space_type)
        attached = parse_attached_sources(context.get("attached_sources"))
        attached_items = [
            {
                "item_id": src.item_id,
                "title": src.title or "Untitled",
                "has_pdf": bool(src.has_pdf or src.file_id),
                "indexed": bool(src.indexed),
            }
            for src in attached
            if src.kind in ("library", "paper") and src.item_id
        ]
        peer_findings = extract_peer_findings(
            state, exclude_agent="library_agent", include_citations=True
        )
        request_id = str(
            state.get("trace_id")
            or configurable.get("run_id")
            or configurable.get("thread_id")
            or "library-request"
        )
        operation_id = str(configurable.get("idempotency_key") or request_id)
        return {
            "space_type": space_type,
            "attached_items": attached_items,
            "peer_findings": peer_findings,
            "operation": LibraryOperation(
                request_id=request_id,
                operation_id=operation_id,
                user_id=str(context.get("user_id") or configurable.get("user_id") or ""),
                space_id=str(configurable.get("space_id") or context.get("space_id") or ""),
            ),
            "lifecycle_events": [],
            "verification": {},
        }

    def _extra_artifacts(result: Mapping[str, Any]) -> dict[str, Any]:
        operation = result.get("operation")
        events = result.get("lifecycle_events") or ()
        verification = result.get("verification") or {}
        return {
            "library_operation": (
                operation.model_dump(mode="json") if isinstance(operation, LibraryOperation) else {}
            ),
            "library_lifecycle": [
                event.model_dump(mode="json") for event in events if hasattr(event, "model_dump")
            ],
            "postcondition_verification": dict(verification)
            if isinstance(verification, dict)
            else {},
        }

    return build_tool_agent_entrypoint(
        name=AGENT_NAME,
        description=AGENT_DESCRIPTION,
        capabilities=AGENT_CAPABILITIES,
        timeout_seconds=agent_config.timeout_seconds,
        workflow=subgraph,
        empty_query_message="Yêu cầu thư viện đang trống.",
        build_extra_state=_extra_state,
        build_extra_artifacts=_extra_artifacts,
    )
