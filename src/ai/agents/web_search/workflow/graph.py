"""Workflow graph for `web_search_agent`."""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ai.agents.web_search.capabilities.fetch.ladder import UrlFetchLadder
from ai.agents.web_search.capabilities.search.registry import SearchProviderRegistry
from ai.agents.web_search.workflow.contracts import WebSearchAgentConfig
from ai.agents.web_search.workflow.nodes import WebSearchNodes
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

    def _route_after_eval(state: WebSearchState) -> str:
        return state.get("next_route", "answer")

    builder = StateGraph(WebSearchState)
    builder.add_node("plan_search", nodes.plan_search)
    builder.add_node("execute_search_and_fetch", nodes.execute_search_and_fetch)
    builder.add_node("evaluate_coverage", nodes.evaluate_coverage)
    builder.add_node("synthesize_answer", nodes.synthesize_answer)
    builder.add_node("assess_grounding", nodes.assess_grounding)
    builder.add_node("release_answer", nodes.release_answer)
    builder.add_edge(START, "plan_search")
    builder.add_edge("plan_search", "execute_search_and_fetch")
    builder.add_edge("execute_search_and_fetch", "evaluate_coverage")
    builder.add_conditional_edges(
        "evaluate_coverage",
        _route_after_eval,
        {"retry": "plan_search", "answer": "synthesize_answer"},
    )
    builder.add_edge("synthesize_answer", "assess_grounding")
    builder.add_edge("assess_grounding", "release_answer")
    builder.add_edge("release_answer", END)
    return builder.compile()
