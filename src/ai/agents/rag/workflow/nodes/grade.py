"""Evidence grading node for the RAG workflow."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agents.rag.capabilities.retrieval.coverage_matrix import RetrievalCoverageMatrix
from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.workflow.contracts import RagAgentConfig
from ai.agents.rag.workflow.policies.complexity import classify_complexity
from ai.agents.rag.workflow.policies.coverage import (
    enforce_missing_source_rescue,
    resolve_source_title_map,
)
from ai.agents.rag.workflow.policies.grading import (
    AdaptiveEvidenceGrader,
    EvidenceGrader,
    HeuristicGrader,
    LlmEvidenceGrader,
)
from ai.agents.rag.workflow.state import RagState
from ai.shared.contracts.run_control import RunUsage


def build_grade_node(
    *,
    retrieval_engine: RetrievalEngine,
    agent_config: RagAgentConfig,
    grader: EvidenceGrader,
):
    async def grade(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        ranked = state.get("ranked_desc") or []
        attempt = state.get("attempt", 1)
        query = str(state.get("standalone_query") or state.get("query") or "")
        source_ids = tuple(
            dict.fromkeys(item.strip() for item in (state.get("source_ids") or ()) if item.strip())
        )
        search_queries = tuple(state.get("search_queries") or ([query] if query else ()))
        scoped_titles = tuple(state.get("scoped_source_titles") or ())
        title_map = resolve_source_title_map(
            source_ids, scoped_titles, state.get("source_title_map")
        )
        matrix = RetrievalCoverageMatrix.from_passages(
            ranked,
            scoped_source_ids=source_ids,
            sub_queries=search_queries,
            min_chunks_per_scoped_doc=retrieval_engine.min_chunks_per_scoped_doc,
        )
        complexity = state.get("complexity") or classify_complexity(
            query=query, source_ids=source_ids
        )
        if isinstance(grader, AdaptiveEvidenceGrader):
            verdict = await grader.grade_for_complexity(
                complexity=complexity,
                query=query,
                passages=ranked,
                attempt=attempt,
                config=config,
                coverage_matrix=matrix,
                scoped_source_titles=scoped_titles,
                source_title_map=title_map,
            )
        elif isinstance(grader, (HeuristicGrader, LlmEvidenceGrader)):
            verdict = await grader.grade(
                query=query,
                passages=ranked,
                attempt=attempt,
                config=config,
                coverage_matrix=matrix,
                scoped_source_titles=scoped_titles,
                source_title_map=title_map,
            )
        else:
            verdict = await grader.grade(
                query=query, passages=ranked, attempt=attempt, config=config
            )
        if attempt <= 1 and len(source_ids) > 1 and matrix.missing_sources:
            verdict = enforce_missing_source_rescue(
                verdict,
                query=query,
                passages=ranked,
                matrix=matrix,
                scoped_titles=scoped_titles,
                title_map=title_map,
                max_queries=agent_config.max_queries,
            )
        usage = (state.get("usage") or RunUsage()).merge(verdict.usage)
        confidence = verdict.effective_confidence
        if verdict.sufficient:
            return {
                "abstain": False,
                "evidence_verdict": "correct",
                "complexity": complexity,
                "next_route": "synthesize",
                "missing_info": "",
                "follow_up_queries": [],
                "usage": usage,
            }
        if attempt < agent_config.max_attempts:
            return {
                "abstain": False,
                "evidence_verdict": confidence,
                "complexity": complexity,
                "next_route": "retry",
                "missing_info": verdict.missing,
                "follow_up_queries": list(verdict.follow_up_queries),
                "usage": usage,
            }
        # Ambiguous evidence may still support a useful partial answer; the
        # answer/faithfulness/support stages must qualify or reject its claims.
        # Only no evidence or explicitly incorrect evidence is an abstention.
        abstain = not bool(ranked) or confidence == "incorrect"
        return {
            "abstain": abstain,
            "evidence_verdict": "incorrect" if abstain else confidence,
            "complexity": complexity,
            "next_route": "synthesize",
            "missing_info": verdict.missing,
            "follow_up_queries": [],
            "usage": usage,
        }

    return grade
