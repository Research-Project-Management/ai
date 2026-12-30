"""Grade node for `web_search_agent`: evaluate evidence coverage and decide retry."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agents.web_search.capabilities.fetch.contracts import TERMINAL_SECURITY_BLOCKS
from ai.agents.web_search.workflow.contracts import WebSearchAgentConfig
from ai.agents.web_search.workflow.grader import CoverageGrader
from ai.agents.web_search.workflow.state import WebSearchState
from ai.shared.contracts.run_control import RunUsage


async def run_grade(
    state: WebSearchState,
    config: RunnableConfig,
    *,
    grader: CoverageGrader,
    agent_config: WebSearchAgentConfig,
) -> dict[str, Any]:
    """Decide whether curated evidence satisfies coverage threshold or warrants retry."""
    ranked = state.get("ranked_desc") or []
    round_index = int(state.get("round_index", 1))
    query = str(state.get("standalone_query") or state.get("query") or "")
    search_status = str(state.get("search_status") or "")
    if not ranked and search_status in {"provider_unavailable", "no_results"}:
        return {
            "abstain": True,
            "next_route": "synthesize",
            "missing_info": "Không có bằng chứng truy xuất được từ nguồn ngoài.",
            "follow_up_queries": [],
            "usage": state.get("usage") or RunUsage(),
        }
    verdict = await grader.grade(
        query=query, evidence=ranked, round_index=round_index, config=config
    )
    merged_usage = (state.get("usage") or RunUsage()).merge(verdict.usage)

    if verdict.sufficient:
        return {
            "abstain": False,
            "next_route": "synthesize",
            "missing_info": "",
            "follow_up_queries": [],
            "usage": merged_usage,
        }

    blocked = state.get("blocked_sources") or []
    if not ranked and blocked and all(item.reason in TERMINAL_SECURITY_BLOCKS for item in blocked):
        return {
            "abstain": True,
            "next_route": "synthesize",
            "missing_info": verdict.missing,
            "follow_up_queries": [],
            "usage": merged_usage,
        }

    if round_index < agent_config.max_rounds:
        return {
            "abstain": False,
            "next_route": "retry",
            "missing_info": verdict.missing,
            "follow_up_queries": list(verdict.follow_up_queries),
            "usage": merged_usage,
        }
    return {
        "abstain": not bool(ranked),
        "next_route": "synthesize",
        "missing_info": verdict.missing,
        "follow_up_queries": [],
        "usage": merged_usage,
    }


__all__ = ["run_grade"]
