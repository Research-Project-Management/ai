"""Topology invariants for the root orchestration graph."""

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from ai.orchestrator.graph import build_root_graph
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.routing.topology import infer_topology, resolve_admission


def test_root_graph_keeps_control_plane_nodes_and_edges_explicit() -> None:
    graph = build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="ok")),
        registry=AgentRegistry(),
    ).get_graph()

    assert {
        "initializer",
        "classifier",
        "supervisor",
        "direct",
        "direct_tools",
        "synthesizer",
        "validator",
    } <= set(graph.nodes)

    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert ("__start__", "initializer") in edges
    assert ("initializer", "classifier") in edges
    assert ("classifier", "supervisor") in edges
    assert ("supervisor", "direct") in edges
    assert ("supervisor", "synthesizer") in edges
    assert ("direct", "validator") in edges
    assert ("synthesizer", "validator") in edges
    assert ("validator", "__end__") in edges


def test_root_graph_static_edges_match_the_transition_inventory() -> None:
    graph = build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="ok")),
        registry=AgentRegistry(),
    ).get_graph()

    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert edges == {
        ("__start__", "initializer"),
        ("initializer", "classifier"),
        ("classifier", "supervisor"),
        ("supervisor", "direct"),
        ("supervisor", "synthesizer"),
        ("direct", "direct_tools"),
        ("direct", "validator"),
        ("direct_tools", "direct"),
        ("synthesizer", "validator"),
        ("validator", "supervisor"),
        ("validator", "__end__"),
    }


def test_infer_topology_covers_all_five_canonical_runtime_modes() -> None:
    assert infer_topology(mode="direct") == "direct"
    assert infer_topology(mode="delegate", targets=()) == "direct"
    assert infer_topology(mode="delegate", targets=("rag_agent",)) == "single"
    assert (
        infer_topology(
            mode="delegate",
            targets=("rag_agent", "web_search_agent"),
        )
        == "parallel"
    )
    assert (
        infer_topology(
            mode="delegate",
            targets=("rag_agent",),
            planned_stages=(("rag_agent",), ("project_agent",)),
        )
        == "sequential"
    )
    assert (
        infer_topology(
            mode="delegate",
            targets=("rag_agent", "web_search_agent"),
            planned_stages=(("rag_agent", "web_search_agent"), ("project_agent",)),
        )
        == "hybrid"
    )


def test_resolve_admission_maps_dispositions_onto_canonical_axis() -> None:
    assert resolve_admission("clarify") == "clarify"
    assert resolve_admission("reject") == "reject"
    assert resolve_admission("human_approval") == "human_approval"
    assert resolve_admission("direct") == "allow"
    assert resolve_admission("workflow") == "allow"
    assert resolve_admission("parallel_workflow") == "allow"
    assert resolve_admission("multi_agent") == "allow"
