"""Compile the isolated `rag_agent` workflow graph."""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.workflow.contracts import RagAgentConfig
from ai.agents.rag.workflow.nodes.answer import build_answer_node
from ai.agents.rag.workflow.nodes.assess_support import build_assess_support_node
from ai.agents.rag.workflow.nodes.build_citations import build_citations_node
from ai.agents.rag.workflow.nodes.extract_claims import build_extract_claims_node
from ai.agents.rag.workflow.nodes.grade import build_grade_node
from ai.agents.rag.workflow.nodes.link_evidence import build_link_evidence_node
from ai.agents.rag.workflow.nodes.prepare import build_prepare_node
from ai.agents.rag.workflow.nodes.retrieve import build_retrieve_node
from ai.agents.rag.workflow.nodes.verify_answer import build_verify_answer_node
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
    """Compile the bounded RAG workflow from query preparation to verification."""
    agent_config = config or RagAgentConfig()
    active_grader = build_grader(llm, agent_config, complex_grader=grader)
    active_verifier = verifier or build_verifier(llm, agent_config)

    def route_after_grade(state: RagState) -> str:
        return state.get("next_route", "answer")

    builder = StateGraph(RagState)
    builder.add_node("prepare", build_prepare_node(llm=llm, agent_config=agent_config))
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
    builder.add_node("answer", build_answer_node(llm=llm, agent_config=agent_config))
    builder.add_node("extract_claims", build_extract_claims_node())
    builder.add_node("link_evidence", build_link_evidence_node())
    builder.add_node(
        "verify_answer",
        build_verify_answer_node(verifier=active_verifier, agent_config=agent_config),
    )
    builder.add_node("assess_support", build_assess_support_node(llm=llm))
    builder.add_node("build_citations", build_citations_node())

    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        route_after_grade,
        {"retry": "prepare", "answer": "answer"},
    )
    builder.add_edge("answer", "verify_answer")
    builder.add_edge("verify_answer", "extract_claims")
    builder.add_edge("extract_claims", "link_evidence")
    builder.add_edge("link_evidence", "assess_support")
    builder.add_edge("assess_support", "build_citations")
    builder.add_edge("build_citations", END)
    return builder.compile()


__all__ = ["build_rag_graph"]
