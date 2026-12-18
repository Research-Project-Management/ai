"""External entrypoint for `experiment_agent`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.agents.experiment.application.service import ExperimentApplication
from ai.agents.experiment.manifest import (
    AGENT_CAPABILITIES,
    AGENT_DESCRIPTION,
    AGENT_NAME,
)
from ai.agents.experiment.workflow.graph import build_experiment_subgraph
from ai.shared.agent_runtime.entrypoint import build_tool_agent_entrypoint
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.hooks import ToolHook
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.plan import ToolAgentConfig
from ai.shared.workflow.turn import extract_peer_findings


def build_experiment_agent_definition(
    llm: ChatRunnable,
    application: ExperimentApplication,
    *,
    config: ToolAgentConfig | None = None,
    hooks: Sequence[ToolHook] = (),
) -> AgentDefinition:
    """Build the pluggable `experiment_agent` definition projecting IDs & LaTeX assets to Blackboard."""
    agent_config = config or ToolAgentConfig()
    subgraph = build_experiment_subgraph(
        llm, application, config=agent_config, hooks=hooks
    )

    def _extra_state(
        state: WorkflowState, context: dict[str, Any], configurable: dict[str, Any]
    ) -> dict[str, Any]:
        raw_space = context.get("space_id") or configurable.get("space_id")
        space_id = (
            str(raw_space).strip()
            if isinstance(raw_space, str) and raw_space.strip()
            else None
        )
        return {
            "peer_findings": extract_peer_findings(
                state, exclude_agent="experiment_agent", include_citations=True
            ),
            "space_id": space_id,
            "raw_context": context,
            "exported_assets": [],
            "widgets": [],
        }

    def _extra_artifacts(result: Mapping[str, Any]) -> dict[str, Any]:
        artifacts: dict[str, Any] = {}
        exp_id = result.get("active_experiment_id") or result.get("selected_group_id")
        if isinstance(exp_id, str) and exp_id.strip():
            artifacts["experiment_id"] = exp_id.strip()
        run_id = result.get("active_run_id")
        if isinstance(run_id, str) and run_id.strip():
            artifacts["run_id"] = run_id.strip()
        exported = list(result.get("exported_assets") or ())
        if exported:
            artifacts["exported_assets"] = exported
        widgets = list(result.get("widgets") or ())
        if widgets:
            artifacts["widgets"] = widgets
        return artifacts

    return build_tool_agent_entrypoint(
        name=AGENT_NAME,
        description=AGENT_DESCRIPTION,
        capabilities=AGENT_CAPABILITIES,
        timeout_seconds=agent_config.timeout_seconds,
        workflow=subgraph,
        empty_query_message="Yêu cầu quản lý thực nghiệm đang trống.",
        build_extra_state=_extra_state,
        build_extra_artifacts=_extra_artifacts,
    )
