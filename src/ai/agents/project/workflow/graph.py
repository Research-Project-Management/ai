"""Workflow graph for `project_agent`."""

from __future__ import annotations

from collections.abc import Sequence

from langgraph.graph.state import CompiledStateGraph

from ai.agents.project.capabilities.tools.application import ProjectApplication
from ai.agents.project.workflow.nodes import build_project_nodes
from ai.agents.project.workflow.state import ProjectState
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.graph import compile_tool_agent_graph
from ai.shared.workflow.plan import ToolAgentConfig


def build_project_subgraph(
    llm: ChatRunnable,
    app: ProjectApplication,
    *,
    config: ToolAgentConfig | None = None,
    hooks: Sequence[ToolHook] = (),
) -> CompiledStateGraph:
    """Compile `hydrate_context -> plan_and_act -> policy_gate -> execute_and_verify -> synthesize_response`."""
    cfg = config or ToolAgentConfig()
    nodes = build_project_nodes(
        llm=llm,
        app=app,
        agent_config=cfg,
        hooks=hooks,
    )

    return compile_tool_agent_graph(ProjectState, nodes, max_steps=cfg.max_steps)
