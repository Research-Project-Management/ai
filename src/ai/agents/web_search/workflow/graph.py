"""Workflow graph for `web_search_agent`."""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ai.agents.web_search.capabilities.fetch.ladder import UrlFetchLadder
from ai.agents.web_search.capabilities.search.registry import SearchProviderRegistry
from ai.agents.web_search.workflow.contracts import WebSearchAgentConfig
from ai.agents.web_search.workflow.nodes.suite import WebSearchNodes
from ai.agents.web_search.workflow.state import WebSearchState
from ai.shared.llm.factory import ChatRunnable


def build_web_search_subgraph(
    llm: ChatRunnable,
    search_registry: SearchProviderRegistry,
    fetch_ladder: UrlFetchLadder,
    *,
    config: WebSearchAgentConfig | None = None,
) -> CompiledStateGraph:
    """Compile the iterative external search and safe-fetch workflow."""
    cfg = config or WebSearchAgentConfig()
    nodes = WebSearchNodes(
        llm=llm,
        search_registry=search_registry,
        fetch_ladder=fetch_ladder,
        agent_config=cfg,
    )

    def _route_after_grade(state: WebSearchState) -> str:
        return state.get("next_route", "synthesize")

    builder = StateGraph(WebSearchState)
    builder.add_node("plan", nodes.plan)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("grade", nodes.grade)
    builder.add_node("synthesize", nodes.synthesize)
    builder.add_node("ground", nodes.ground)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        _route_after_grade,
        {"retry": "plan", "synthesize": "synthesize"},
    )
    builder.add_edge("synthesize", "ground")
    builder.add_edge("ground", END)
    return builder.compile()
