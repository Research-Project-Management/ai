"""Internal execution subgraph for answer, tool, and agent work."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.workflow.state import WorkflowState


def build_execution_graph(nodes: Any, registry: AgentRegistry) -> CompiledStateGraph:
    """Build the private execution graph hidden behind the root `execution` node."""
    builder = StateGraph(WorkflowState)
    builder.add_node("dispatch", nodes.prepare_execution)
    builder.add_node("answer", nodes.answer)
    builder.add_node("tool_runner", nodes.tool_runner)

    builder.add_edge(START, "dispatch")
    builder.add_conditional_edges(
        "dispatch",
        nodes.dispatch_execution,
        {"answer": "answer", "synthesizer": END},
    )
    builder.add_conditional_edges(
        "answer",
        nodes.route_after_answer,
        {"tool_runner": "tool_runner", "done": END},
    )
    builder.add_edge("tool_runner", "answer")

    if not registry.is_empty:
        builder.add_node("round_joiner", nodes.join_round)
        for definition in registry.definitions:
            builder.add_node(
                definition.name,
                nodes.agent_node(definition),
            )
            builder.add_edge(definition.name, "round_joiner")
        builder.add_edge("round_joiner", END)

    return builder.compile()


__all__ = ["build_execution_graph"]
