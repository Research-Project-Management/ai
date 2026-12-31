"""LangGraph state definition isolated inside the `web_search_agent` subgraph."""

from typing import Literal

from typing_extensions import TypedDict

from ai.agents.web_search.capabilities.fetch.contracts import ClientSourcePayload
from ai.agents.web_search.capabilities.ranking.contracts import (
    BlockedSourceReport,
    RankedWebEvidence,
)
from ai.agents.web_search.capabilities.search.contracts import SearchHit
from ai.agents.web_search.workflow.contracts import SearchMode
from ai.orchestrator.governance.grounding_policy import (
    AnswerOutcome,
    GroundingStatus,
    ReleaseDecision,
)
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.run_control import RunUsage
from ai.shared.grounding.claim import Claim
from ai.shared.grounding.evidence import Evidence
from ai.shared.grounding.support import SupportLink


class WebSearchState(TypedDict, total=False):
    """Subgraph state for planning, searching, fetching, evaluating, and citing."""

    query: str
    conversation_tail: list[str]
    seed_urls: list[str]
    allowed_domains: list[str]
    blocked_domains: list[str]
    client_sources: list[ClientSourcePayload]
    search_mode_override: SearchMode | None

    round_index: int
    standalone_query: str
    planned_mode: SearchMode
    sub_queries: list[str]
    executed_queries: list[str]
    follow_up_queries: list[str]
    missing_info: str
    raw_hits: list[SearchHit]
    repacked_evidence: list[RankedWebEvidence]
    ranked_desc: list[RankedWebEvidence]
    blocked_sources: list[BlockedSourceReport]
    search_status: Literal["not_applicable", "results", "no_results", "provider_unavailable"]
    search_provider_failures: list[str]
    abstain: bool
    verified: bool
    next_route: Literal["retry", "synthesize"]
    usage: RunUsage
    final_answer: str
    citations: list[CitationItem]
    claims: list[Claim]
    evidence: list[Evidence]
    support_links: list[SupportLink]
    grounding_status: GroundingStatus
    grounding_counts: dict[str, int]
    answer_outcome: AnswerOutcome
    release_decision: ReleaseDecision
    citation_markers_requested: int
    citation_markers_emitted: int
    citation_markers_removed: int
