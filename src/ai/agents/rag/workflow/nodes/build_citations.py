"""Build the shared citation output from grounded evidence."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agents.rag.workflow.state import RagState
from ai.shared.citations.markers import extract_cited_indices
from ai.shared.contracts.citation_integrity import sanitize_citation_markers
from ai.shared.grounding.citation import to_citation
from ai.shared.grounding.evidence import from_passage
from ai.shared.grounding.policy import (
    is_citeable,
    resolve_grounding_status,
    summarize_support_links,
)


def build_citations_node():
    """Build citations while preserving the passage indices used in the answer."""

    async def build_citations(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        del config
        ranked = state.get("ranked_desc") or []
        evidence = state.get("evidence") or [from_passage(passage) for passage in ranked]
        candidates = [
            to_citation(item, index=index) for index, item in enumerate(evidence, start=1)
        ]
        answer = str(state.get("final_answer") or state.get("draft_answer") or "")
        requested_indices = extract_cited_indices(answer, max_index=len(candidates))
        links = state.get("support_links") or []
        assessment_complete = bool(links) and all(link.status != "pending" for link in links)
        if not assessment_complete:
            # A source reference is not a citation until every claim has a support verdict.
            # Do not fall back to arbitrary passages: unknown support is not scientific support.
            citations = []
            cleaned_answer, _, removed_count = sanitize_citation_markers(
                answer, valid_indices=frozenset()
            )
        else:
            supported_ids = {
                evidence_id
                for link in links
                if is_citeable(link)
                for evidence_id in link.evidence_ids
            }
            evidence_index_by_id = {
                item.evidence_id: index for index, item in enumerate(evidence, start=1)
            }
            # Reattach assessed evidence when the model used a repacked/display
            # index that is not a canonical ranked index.
            repaired_answer = answer
            for claim, link in zip(state.get("claims") or (), links, strict=False):
                if not is_citeable(link):
                    continue
                valid_indices = tuple(
                    evidence_index_by_id[evidence_id]
                    for evidence_id in link.evidence_ids
                    if evidence_id in supported_ids and evidence_id in evidence_index_by_id
                )
                if not valid_indices or claim.text not in repaired_answer:
                    continue
                if not any(
                    index in extract_cited_indices(claim.text, max_index=len(candidates))
                    for index in valid_indices
                ):
                    repaired_answer = repaired_answer.replace(
                        claim.text,
                        f"{claim.text} [[cite:{valid_indices[0]}]]",
                        1,
                    )
            answer = repaired_answer
            requested_indices = extract_cited_indices(answer, max_index=len(candidates))
            citations = [
                candidates[index - 1]
                for index in requested_indices
                if evidence[index - 1].evidence_id in supported_ids
            ]
            supported_indices = {
                citation.index for citation in citations if citation.index is not None
            }
            cleaned_answer, _, removed_count = sanitize_citation_markers(
                answer,
                valid_indices=frozenset(supported_indices),
            )
        return {
            "citations": citations,
            "final_answer": cleaned_answer,
            "grounding_status": resolve_grounding_status(links),
            "grounding_counts": summarize_support_links(links),
            "citation_markers_requested": len(requested_indices),
            "citation_markers_emitted": len(citations),
            "citation_markers_removed": removed_count,
        }

    return build_citations
