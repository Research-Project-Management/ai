"""Plan node for `web_search_agent`: choose search mode and decompose sub-queries."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.agent_runtime.workflow.synthesize import format_conversation_tail
from ai.agent_runtime.workflow.turn import dedupe_str_list
from ai.agents.web_search.prompting.prompts import build_search_planner_prompt
from ai.agents.web_search.workflow.contracts import SearchMode, WebSearchAgentConfig
from ai.agents.web_search.workflow.plan_parser import parse_search_plan
from ai.agents.web_search.workflow.state import WebSearchState
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, with_nostream
from ai.shared.prompting.composer import build_prompt_message


async def run_plan(
    state: WebSearchState,
    config: RunnableConfig,
    *,
    llm: ChatRunnable,
    agent_config: WebSearchAgentConfig,
) -> dict[str, Any]:
    """Determine search strategy (`direct_url` / `scholar` / `web` / `hybrid`) and sub-queries."""
    query = str(state.get("query") or "").strip()
    round_index = int(state.get("round_index", 0)) + 1
    seed_urls = state.get("seed_urls") or []
    mode_override = state.get("search_mode_override")

    if round_index == 1 and mode_override == "direct_url" and seed_urls:
        return {
            "round_index": round_index,
            "standalone_query": query,
            "planned_mode": "direct_url",
            "sub_queries": [],
        }

    follow_up = dedupe_str_list(
        list(state.get("follow_up_queries") or ()), max_items=agent_config.max_sub_queries
    )
    if round_index > 1 and follow_up:
        prior_mode: SearchMode = state.get("planned_mode") or "hybrid"
        return {
            "round_index": round_index,
            "standalone_query": str(state.get("standalone_query") or query).strip() or query,
            "planned_mode": "hybrid" if prior_mode == "direct_url" else prior_mode,
            "sub_queries": follow_up,
            "follow_up_queries": [],
        }

    tail_block = format_conversation_tail(state.get("conversation_tail") or [])
    sys_prompt = build_search_planner_prompt(
        round_index=round_index,
        max_sub_queries=agent_config.max_sub_queries,
        has_seed_urls=bool(seed_urls),
        prior_queries=state.get("sub_queries") or [],
        mode_override=mode_override,
        missing_info=str(state.get("missing_info") or "").strip(),
    )
    response = await llm.ainvoke(
        [
            build_prompt_message(sys_prompt),
            HumanMessage(content=f"{tail_block}Current request: {query}"),
        ],
        config=with_nostream(config),
    )
    parsed = parse_search_plan(
        extract_text(response.content),
        fallback_query=query,
        max_sub_queries=agent_config.max_sub_queries,
        has_seed_urls=bool(seed_urls),
        mode_override=mode_override if round_index == 1 else None,
    )
    prior_usage = state.get("usage") or RunUsage()
    return {
        "round_index": round_index,
        "standalone_query": parsed.standalone_query,
        "planned_mode": parsed.mode,
        "sub_queries": list(parsed.sub_queries),
        "follow_up_queries": [],
        "usage": prior_usage.merge(RunUsage.from_message(response)),
    }


__all__ = ["run_plan"]
