"""Build the shared citation output from grounded evidence."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agents.rag.grounding.citation import to_citation
from ai.agents.rag.grounding.evidence import from_passage
from ai.agents.rag.grounding.policy import is_citeable, resolve_grounding_status
from ai.agents.rag.workflow.state import RagState
from ai.shared.citations.markers import extract_cited_indices


def build_citations_node():
    """Build citations while preserving the passage indices used in the answer."""

    async def build_citations(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        del config
        ranked = state.get("ranked_desc") or []
        evidence = state.get("evidence") or [from_passage(passage) for passage in ranked]
        candidates = [to_citation(item, index=index) for index, item in enumerate(evidence, start=1)]
        answer = str(state.get("final_answer") or state.get("draft_answer") or "")
        links = state.get("support_links") or []
        assessment_complete = bool(links) and all(link.status != "pending" for link in links)
        if not assessment_complete:
            # A source reference is not a citation until every claim has a support verdict.
            # Do not fall back to arbitrary passages: unknown support is not scientific support.
            citations = []
        else:
            supported_ids = {
                evidence_id
                for link in links
                if is_citeable(link)
                for evidence_id in link.evidence_ids
            }
            citations = [
                candidates[index - 1]
                for index in extract_cited_indices(
                    answer, max_index=len(candidates)
                )
                if evidence[index - 1].evidence_id in supported_ids
            ]
        return {
            "citations": citations,
            "grounding_status": resolve_grounding_status(links),
        }

    return build_citations
