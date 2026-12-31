"""Workflow graph for `editor_agent`."""

from __future__ import annotations

from collections.abc import Sequence

from langgraph.graph.state import CompiledStateGraph

from ai.agent_runtime.workflow.graph import compile_tool_agent_graph
from ai.agents.editor.application.config import EditorAgentConfig
from ai.agents.editor.application.service import EditorApplication
from ai.agents.editor.workflow.nodes import build_editor_nodes
from ai.agents.editor.workflow.state import EditorState
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable


def build_editor_subgraph(
    llm: ChatRunnable,
    app: EditorApplication,
    *,
    config: EditorAgentConfig | None = None,
    hooks: Sequence[ToolHook] = (),
) -> CompiledStateGraph:
    """Compile `hydrate_context -> plan_and_act -> policy_gate -> execute_and_verify -> synthesize_response`."""
    cfg = config or EditorAgentConfig()
    nodes = build_editor_nodes(
        llm=llm,
        app=app,
        agent_config=cfg,
        hooks=hooks,
    )

    return compile_tool_agent_graph(EditorState, nodes, max_steps=cfg.max_steps)
