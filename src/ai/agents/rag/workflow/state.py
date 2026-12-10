"""Internal LangGraph state definition for the `rag_agent` subgraph."""

from typing import Literal

from typing_extensions import TypedDict

from ai.agents.rag.retrieval.contracts import RankedPassage
from ai.agents.rag.workflow.contracts import CragConfidence
from ai.shared.contracts.citations import CitationItem
from ai.shared.contracts.run_control import RunUsage


class RagState(TypedDict, total=False):
    """State passing through `transform_query -> retrieve -> evaluate_crag -> generate_answer`."""

    query: str
    standalone_query: str
    conversation_tail: list[str]
    space_id: str
    source_ids: tuple[str, ...]
    source_types: tuple[str, ...]
    scoped_source_titles: tuple[str, ...]
    source_title_map: dict[str, str]
    supervisor_delegated: bool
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
    crag_verdict: CragConfidence
    faithfulness_issues: list[str]
    complexity: Literal["simple", "complex"]
    verified: bool
    next_route: Literal["retry", "answer"]
    usage: RunUsage
    final_answer: str
    citations: list[CitationItem]
