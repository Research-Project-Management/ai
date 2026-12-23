"""Ground node for `web_search_agent`: assess claim support and release grounded answer."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agents.web_search.workflow.grounding import (
    WebGrounding,
    claims_from_answer,
    evidence_from_web,
    links_from_citations,
)
from ai.agents.web_search.workflow.state import WebSearchState
from ai.shared.contracts.run_control import RunUsage


async def run_ground(
    state: WebSearchState,
    config: RunnableConfig,
    *,
    grounding: WebGrounding,
) -> dict[str, Any]:
    """Assess every generated claim against cited evidence and project release decision."""
    answer = str(state.get("final_answer") or "")
    evidence = evidence_from_web(state.get("ranked_desc") or [])
    claims = claims_from_answer(answer, max_index=len(evidence))
    links = links_from_citations(claims, evidence)
    assessed, usage = await grounding.assess(
        claims=claims, evidence=evidence, links=links, config=config
    )
    release_update = grounding.release(
        answer=answer,
        claims=claims,
        evidence=evidence,
        links=assessed,
        abstained=bool(state.get("abstain", False)),
    )
    return {
        **release_update,
        "claims": claims,
        "evidence": evidence,
        "support_links": assessed,
        "usage": (state.get("usage") or RunUsage()).merge(usage),
    }


__all__ = ["run_ground"]
