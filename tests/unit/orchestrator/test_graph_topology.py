"""Topology invariants for the root orchestration graph."""

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from ai.orchestrator.graph import build_root_graph
from ai.shared.contracts.agents.registry import AgentRegistry


def test_root_graph_keeps_control_plane_nodes_and_edges_explicit() -> None:
    graph = build_root_graph(
        llm=RunnableLambda(lambda _: AIMessage(content="ok")),
        registry=AgentRegistry(),
    ).get_graph()

    assert {
        "initializer",
        "classifier",
        "context_planner",
        "selector",
        "selection_plan",
        "planner",
        "coordinator",
        "direct_executor",
        "direct_tool_executor",
        "synthesizer",
        "validator",
    } <= set(graph.nodes)

    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert ("__start__", "initializer") in edges
    assert ("initializer", "classifier") in edges
    assert ("classifier", "context_planner") in edges
    assert ("context_planner", "selector") in edges
    assert ("selector", "selection_plan") in edges
    assert ("planner", "coordinator") in edges
    assert ("coordinator", "direct_executor") in edges
    assert ("coordinator", "synthesizer") in edges
    assert ("synthesizer", "validator") in edges
    assert ("validator", "__end__") in edges


def test_root_graph_static_edges_match_the_transition_inventory() -> None:
    graph = build_root_graph(
        llm=RunnableLambda(lambda _: AIMessage(content="ok")),
        registry=AgentRegistry(),
    ).get_graph()

    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert edges == {
        ("__start__", "initializer"),
        ("initializer", "classifier"),
        ("classifier", "context_planner"),
        ("context_planner", "selector"),
        ("selector", "selection_plan"),
        ("selection_plan", "planner"),
        ("selection_plan", "direct_executor"),
        ("selection_plan", "synthesizer"),
        ("planner", "coordinator"),
        ("coordinator", "direct_executor"),
        ("coordinator", "synthesizer"),
        ("direct_executor", "direct_tool_executor"),
        ("direct_executor", "validator"),
        ("direct_tool_executor", "direct_executor"),
        ("synthesizer", "validator"),
        ("validator", "planner"),
        ("validator", "__end__"),
    }
