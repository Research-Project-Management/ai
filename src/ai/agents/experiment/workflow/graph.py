"""Subgraph compiler and `AgentSpec` factory for `experiment_agent` (Ring 2a — Zero-Skip)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langgraph.graph.state import CompiledStateGraph

from ai.agents.experiment.application.hydration import ExperimentApplication
from ai.agents.experiment.workflow.nodes import build_experiment_nodes
from ai.agents.experiment.workflow.state import ExperimentState
from ai.shared.contracts.agent_spec import AgentSpec, RootState
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.graph import build_tool_agent_spec, compile_tool_agent_graph
from ai.shared.workflow.plan import ToolAgentConfig
from ai.shared.workflow.turn import extract_peer_findings


def build_experiment_subgraph(
    llm: ChatRunnable,
    app: ExperimentApplication,
    *,
    config: ToolAgentConfig | None = None,
    hooks: Sequence[ToolHook] = (),
) -> CompiledStateGraph:
    """Compile `hydrate_context -> plan_and_act -> policy_gate -> execute_and_verify -> synthesize_response`."""
    cfg = config or ToolAgentConfig()
    nodes = build_experiment_nodes(
        llm=llm,
        app=app,
        agent_config=cfg,
        hooks=hooks,
    )
    return compile_tool_agent_graph(ExperimentState, nodes, max_steps=cfg.max_steps)


def build_experiment_agent_spec(
    llm: ChatRunnable,
    app: ExperimentApplication,
    *,
    config: ToolAgentConfig | None = None,
    hooks: Sequence[ToolHook] = (),
) -> AgentSpec:
    """Build the pluggable `experiment_agent` AgentSpec projecting IDs & LaTeX assets to Blackboard."""
    cfg = config or ToolAgentConfig()
    subgraph = build_experiment_subgraph(llm, app, config=cfg, hooks=hooks)

    def _extra_state(
        state: RootState, context: dict[str, Any], configurable: dict[str, Any]
    ) -> dict[str, Any]:
        raw_pid = context.get("project_id") or configurable.get("project_id")
        project_id = str(raw_pid).strip() if isinstance(raw_pid, str) and raw_pid.strip() else None
        return {
            "peer_findings": extract_peer_findings(
                state, exclude_agent="experiment_agent", include_citations=True
            ),
            "project_id": project_id,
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

    return build_tool_agent_spec(
        name="experiment_agent",
        description=(
            "Manages Flux scientific experiments, hypotheses, runs, time-series metrics, logs, "
            "evaluations, deterministic multi-seed statistics (Welford, Ablation, Pareto, Power/TOST, "
            "Rliable IQM), LaTeX table/figure/macro exports & manuscript sync, versioned CAS "
            "artifacts with run lineage, protocols, hyperparameter sweeps, and reproducibility capsules."
        ),
        capabilities=(
            "experiment_tracking",
            "run_telemetry",
            "statistical_rigor",
            "latex_manuscript_export",
            "artifact_lineage",
            "reproducibility_governance",
            "hitl_actions",
        ),
        timeout_seconds=cfg.timeout_seconds,
        subgraph=subgraph,
        empty_query_message="Yêu cầu quản lý thực nghiệm đang trống.",
        build_extra_state=_extra_state,
        build_extra_artifacts=_extra_artifacts,
    )
