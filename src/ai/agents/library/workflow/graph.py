"""Workflow graph for `library_agent`."""

from __future__ import annotations

from collections.abc import Sequence

from langgraph.graph.state import CompiledStateGraph

from ai.agents.library.capabilities.tools.application import LibraryApplication
from ai.agents.library.workflow.nodes import LibraryWorkflowNodes
from ai.agents.library.workflow.state import LibraryState
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.events import ToolEventPublisher
from ai.shared.workflow.graph import compile_tool_agent_graph
from ai.shared.workflow.plan import ToolAgentConfig

_DEFAULT_LIBRARY_AGENT_CONFIG = ToolAgentConfig(max_steps=5, timeout_seconds=60.0)


def build_library_subgraph(
    llm: ChatRunnable,
    app: LibraryApplication,
    *,
    config: ToolAgentConfig | None = None,
    event_publisher: ToolEventPublisher | None = None,
    hooks: Sequence[ToolHook] = (),
) -> CompiledStateGraph:
    """Compile the `plan_and_act -> policy_gate -> execute_and_verify -> synthesize_response` StateGraph."""
    cfg = config or _DEFAULT_LIBRARY_AGENT_CONFIG
    nodes = LibraryWorkflowNodes(
        llm=llm,
        app=app,
        agent_config=cfg,
        event_publisher=event_publisher,
        hooks=hooks,
    ).as_node_map()

    return compile_tool_agent_graph(LibraryState, nodes, max_steps=cfg.max_steps)
