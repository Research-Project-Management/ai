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
        "execution",
        "synthesizer",
        "validator",
    } <= set(graph.nodes)

    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert ("__start__", "initializer") in edges
    assert ("initializer", "classifier") in edges
    assert ("classifier", "supervisor") in edges
    assert ("supervisor", "execution") in edges
    assert ("execution", "synthesizer") in edges
    assert ("execution", "validator") in edges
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
        ("supervisor", "execution"),
        ("execution", "supervisor"),
        ("execution", "validator"),
        ("execution", "synthesizer"),
        ("synthesizer", "validator"),
        ("validator", "supervisor"),
        ("validator", "__end__"),
    }


def test_infer_topology_covers_canonical_runtime_modes() -> None:
    assert infer_topology(mode="answer") == "single"
    assert infer_topology(mode="agent", targets=()) == "single"
    assert infer_topology(mode="agent", targets=("rag_agent",)) == "single"
    assert (
        infer_topology(
            mode="agent",
            targets=("rag_agent", "web_search_agent"),
        )
        == "parallel"
    )
    assert (
        infer_topology(
            mode="agent",
            targets=("rag_agent",),
            planned_stages=(("rag_agent",), ("project_agent",)),
        )
        == "sequence"
    )
    assert (
        infer_topology(
            mode="agent",
            targets=("rag_agent", "web_search_agent"),
            planned_stages=(("rag_agent", "web_search_agent"), ("project_agent",)),
        )
        == "sequence"
    )


def test_resolve_admission_maps_dispositions_onto_canonical_axis() -> None:
    assert resolve_admission("clarify") == "clarify"
    assert resolve_admission("reject") == "reject"
    assert resolve_admission("human_approval") == "human_approval"
    assert resolve_admission("answer") == "allow"
    assert resolve_admission("workflow") == "allow"
    assert resolve_admission("parallel_workflow") == "allow"
    assert resolve_admission("multi_agent") == "allow"
