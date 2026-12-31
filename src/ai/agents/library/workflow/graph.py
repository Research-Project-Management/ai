"""Workflow graph for `library_agent`."""

from __future__ import annotations

from collections.abc import Sequence

from langgraph.graph.state import CompiledStateGraph

from ai.agent_runtime.workflow.events import ToolEventPublisher
from ai.agent_runtime.workflow.graph import compile_tool_agent_graph
from ai.agent_runtime.workflow.plan import ToolAgentConfig
from ai.agents.library.application.service import LibraryApplication
from ai.agents.library.workflow.runner import LibraryWorkflowRunner
from ai.agents.library.workflow.state import LibraryState
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable

_DEFAULT_LIBRARY_AGENT_CONFIG = ToolAgentConfig(max_steps=5, timeout_seconds=60.0)


def build_library_subgraph(
    llm: ChatRunnable,
    application: LibraryApplication,
    *,
    config: ToolAgentConfig | None = None,
    event_publisher: ToolEventPublisher | None = None,
    hooks: Sequence[ToolHook] = (),
) -> CompiledStateGraph:
    """Compile the `plan_and_act -> policy_gate -> execute_and_verify -> synthesize_response` StateGraph."""
    agent_config = config or _DEFAULT_LIBRARY_AGENT_CONFIG
    workflow_runner = LibraryWorkflowRunner(
        llm=llm,
        application=application,
        agent_config=agent_config,
        event_publisher=event_publisher,
        hooks=hooks,
    )

    return compile_tool_agent_graph(
        LibraryState, workflow_runner.as_node_map(), max_steps=agent_config.max_steps
    )
