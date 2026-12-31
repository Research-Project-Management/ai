"""Compile the isolated `rag_agent` workflow graph."""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.workflow.contracts import RagAgentConfig
from ai.agents.rag.workflow.nodes.grade import build_grade_node
from ai.agents.rag.workflow.nodes.ground import build_ground_node
from ai.agents.rag.workflow.nodes.plan import build_plan_node
from ai.agents.rag.workflow.nodes.retrieve import build_retrieve_node
from ai.agents.rag.workflow.nodes.synthesize import build_synthesize_node
from ai.agents.rag.workflow.policies.grading import EvidenceGrader, build_grader
from ai.agents.rag.workflow.policies.verification import AnswerVerifier, build_verifier
from ai.agents.rag.workflow.state import RagState
from ai.shared.llm.factory import ChatRunnable


def build_rag_graph(
    llm: ChatRunnable,
    retrieval_engine: RetrievalEngine,
    *,
    config: RagAgentConfig | None = None,
    grader: EvidenceGrader | None = None,
    verifier: AnswerVerifier | None = None,
) -> CompiledStateGraph:
    """Compile the bounded 5-stage RAG workflow (`plan -> retrieve -> grade -> synthesize -> ground`)."""
    agent_config = config or RagAgentConfig()
    active_grader = build_grader(llm, agent_config, complex_grader=grader)
    active_verifier = verifier or build_verifier(llm, agent_config)

    def route_after_grade(state: RagState) -> str:
        return state.get("next_route", "synthesize")

    def route_after_synthesize(state: RagState) -> str:
        return "local_finalize" if state.get("local_reader_fast_path") else "ground"

    async def finalize_local_reader(state: RagState) -> dict[str, object]:
        """Release a quote-scoped answer without blocking on heavyweight post-checks."""
        return {
            "final_answer": str(state.get("draft_answer") or ""),
            "verified": True,
            "grounding_status": "partial",
            "faithfulness_issues": [],
        }

    builder = StateGraph(RagState)
    builder.add_node("plan", build_plan_node(llm=llm, agent_config=agent_config))
    builder.add_node(
        "retrieve",
        build_retrieve_node(retrieval_engine=retrieval_engine, agent_config=agent_config),
    )
    builder.add_node(
        "grade",
        build_grade_node(
            retrieval_engine=retrieval_engine,
            agent_config=agent_config,
            grader=active_grader,
        ),
    )
    builder.add_node("synthesize", build_synthesize_node(llm=llm, agent_config=agent_config))
    builder.add_node(
        "ground",
        build_ground_node(llm=llm, verifier=active_verifier, agent_config=agent_config),
    )
    builder.add_node("local_finalize", finalize_local_reader)

    builder.add_edge(START, "plan")
    builder.add_edge("plan", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        route_after_grade,
        {"retry": "plan", "synthesize": "synthesize"},
    )
    builder.add_conditional_edges(
        "synthesize",
        route_after_synthesize,
        {"ground": "ground", "local_finalize": "local_finalize"},
    )
    builder.add_edge("local_finalize", END)
    builder.add_edge("ground", END)
    return builder.compile()


__all__ = ["build_rag_graph"]
