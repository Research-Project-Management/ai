"""External entrypoint for `project_agent`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.agents.project.application.service import ProjectApplication
from ai.agents.project.manifest import AGENT_CAPABILITIES, AGENT_DESCRIPTION, AGENT_NAME
from ai.agents.project.workflow.graph import build_project_subgraph
from ai.shared.agent_runtime.entrypoint import build_tool_agent_entrypoint
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.hooks import ToolHook
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.plan import ToolAgentConfig
from ai.shared.workflow.turn import extract_peer_findings


def build_project_agent_definition(
    llm: ChatRunnable,
    app: ProjectApplication,
    *,
    config: ToolAgentConfig | None = None,
    hooks: Sequence[ToolHook] = (),
) -> AgentDefinition:
    """Build the pluggable `project_agent` definition with entity resolution & HITL gates."""
    cfg = config or ToolAgentConfig()
    subgraph = build_project_subgraph(
        llm,
        app,
        config=cfg,
        hooks=hooks,
    )

    def _extra_state(
        state: WorkflowState, context: dict[str, Any], configurable: dict[str, Any]
    ) -> dict[str, Any]:
        # The graph configurable scope is authoritative. Request context may
        # contain a legacy project_id and must never overwrite canonical space_id.
        raw_space = configurable.get("space_id") or context.get("space_id")
        space_id = (
            str(raw_space).strip() if isinstance(raw_space, str) and raw_space.strip() else None
        )
        return {
            "peer_findings": extract_peer_findings(
                state, exclude_agent="project_agent", include_citations=True
            ),
            "space_id": space_id,
            "raw_context": context,
            "widgets": [],
        }

    def _extra_artifacts(result: Mapping[str, Any]) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        space_id = result.get("space_id")
        if isinstance(space_id, str) and space_id.strip():
            extra["space_id"] = space_id.strip()
        widgets = list(result.get("widgets") or ())
        if widgets:
            extra["widgets"] = widgets
        return extra

    return build_tool_agent_entrypoint(
        name=AGENT_NAME,
        description=AGENT_DESCRIPTION,
        capabilities=AGENT_CAPABILITIES,
        timeout_seconds=cfg.timeout_seconds,
        workflow=subgraph,
        empty_query_message="Yêu cầu quản lý dự án đang trống.",
        build_extra_state=_extra_state,
        build_extra_artifacts=_extra_artifacts,
    )
