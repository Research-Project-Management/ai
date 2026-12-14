"""Link answer claims to the retrieved evidence they cite."""

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agents.rag.grounding.evidence import from_passage
from ai.agents.rag.grounding.support import SupportLink
from ai.agents.rag.workflow.state import RagState


def build_link_evidence_node():
    """Build the citation-index-to-evidence linking node."""

    async def link_evidence(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        del config
        evidence = [from_passage(passage) for passage in (state.get("ranked_desc") or [])]
        links = [
            SupportLink(
                claim_id=claim.claim_id,
                evidence_ids=tuple(
                    evidence[index - 1].evidence_id
                    for index in claim.citation_indices
                    if 1 <= index <= len(evidence)
                ),
                status="pending",
            )
            for claim in (state.get("claims") or [])
        ]
        return {"evidence": evidence, "support_links": links}

    return link_evidence
