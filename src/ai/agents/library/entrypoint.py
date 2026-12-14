"""External entrypoint for `library_agent`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from ai.agents.library.capabilities.tools.application import LibraryApplication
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


def _parse_scope_type(raw: str) -> Literal["auto", "personal", "project"]:
    if raw == "personal":
        return "personal"
    if raw == "project":
        return "project"
    return "auto"


def build_library_agent_definition(
    llm: ChatRunnable,
    app: LibraryApplication,
    *,
    config: ToolAgentConfig | None = None,
    event_publisher: ToolEventPublisher | None = None,
    hooks: Sequence[ToolHook] = (),
) -> AgentDefinition:
    """Build the pluggable `library_agent` definition with HITL-gated write actions."""
    cfg = config or _DEFAULT_LIBRARY_AGENT_CONFIG
    subgraph = build_library_subgraph(
        llm,
        app,
        config=cfg,
        event_publisher=event_publisher,
        hooks=hooks,
    )

    def _extra_state(
        state: WorkflowState, context: dict[str, Any], configurable: dict[str, Any]
    ) -> dict[str, Any]:
        raw_scope = (
            str(context.get("scope_type") or configurable.get("scope_type") or "auto")
            .strip()
            .lower()
        )
        scope_type = _parse_scope_type(raw_scope)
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
        return {
            "scope_type": scope_type,
            "attached_items": attached_items,
            "peer_findings": peer_findings,
        }

    return build_tool_agent_entrypoint(
        name=AGENT_NAME,
        description=AGENT_DESCRIPTION,
        capabilities=AGENT_CAPABILITIES,
        timeout_seconds=cfg.timeout_seconds,
        workflow=subgraph,
        empty_query_message="Yêu cầu thư viện đang trống.",
        build_extra_state=_extra_state,
    )
