"""Workflow graph for `experiment_agent`."""

from __future__ import annotations

from collections.abc import Sequence

from langgraph.graph.state import CompiledStateGraph

from ai.agents.experiment.application.service import ExperimentApplication
from ai.agents.experiment.workflow.nodes import build_experiment_nodes
from ai.agents.experiment.workflow.state import ExperimentState
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.graph import compile_tool_agent_graph
from ai.shared.workflow.plan import ToolAgentConfig


def build_experiment_subgraph(
    llm: ChatRunnable,
    application: ExperimentApplication,
    *,
    config: ToolAgentConfig | None = None,
    hooks: Sequence[ToolHook] = (),
) -> CompiledStateGraph:
    """Compile `hydrate_context -> plan_and_act -> policy_gate -> execute_and_verify -> synthesize_response`."""
    agent_config = config or ToolAgentConfig()
    nodes = build_experiment_nodes(
        llm=llm,
        application=application,
        agent_config=agent_config,
        hooks=hooks,
    )
    return compile_tool_agent_graph(
        ExperimentState, nodes, max_steps=agent_config.max_steps
    )
