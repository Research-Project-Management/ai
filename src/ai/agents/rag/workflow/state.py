"""Internal LangGraph state definition for the `rag_agent` subgraph."""

from typing import Literal

from typing_extensions import TypedDict

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage
from ai.agents.rag.workflow.contracts import CragConfidence
from ai.orchestrator.governance.grounding_policy import GroundingStatus
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.run_control import RunUsage
from ai.shared.grounding.claim import Claim
from ai.shared.grounding.evidence import Evidence
from ai.shared.grounding.support import SupportLink


class RagState(TypedDict, total=False):
    """State passing through query preparation, evidence evaluation, answer and verification."""

    query: str
    standalone_query: str
    conversation_tail: list[str]
    space_id: str
    space_type: Literal["personal", "project"]
    source_ids: tuple[str, ...]
    source_types: tuple[str, ...]
    scoped_source_titles: tuple[str, ...]
    source_title_map: dict[str, str]
    query_prepared: bool
    local_reader_fast_path: bool
    attempt: int
    search_queries: list[str]
    follow_up_queries: list[str]
    missing_info: str
    passages: list[RankedPassage]
    ranked_desc: list[RankedPassage]
    seen_passages: list[RankedPassage]
    total_candidates: int
    viewport_passages: list[RankedPassage]
    abstain: bool
    evidence_verdict: CragConfidence
    faithfulness_issues: list[str]
    complexity: Literal["simple", "complex"]
    verified: bool
    next_route: Literal["retry", "synthesize"]
    usage: RunUsage
    final_answer: str
    draft_answer: str
    citations: list[CitationItem]
    citation_markers_requested: int
    citation_markers_emitted: int
    citation_markers_removed: int
    evidence: list[Evidence]
    claims: list[Claim]
    support_links: list[SupportLink]
    grounding_counts: dict[str, int]
    grounding_status: GroundingStatus
