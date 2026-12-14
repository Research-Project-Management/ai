"""Query preparation node for the RAG workflow."""

from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.rag.workflow.contracts import QueryPreparationResult, RagAgentConfig
from ai.agents.rag.workflow.policies.complexity import classify_complexity
from ai.agents.rag.workflow.prompts import build_query_preparation_prompt
from ai.agents.rag.workflow.state import RagState
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object, with_nostream
from ai.shared.prompting.composer import build_prompt_message
from ai.shared.workflow.synthesize import format_conversation_tail
from ai.shared.workflow.turn import dedupe_str_list


def _parse_query_preparation(
    raw_text: str, *, fallback_query: str, max_queries: int
) -> QueryPreparationResult:
    payload = parse_json_object(raw_text)
    if payload is None:
        return QueryPreparationResult(
            standalone_query=fallback_query, search_queries=(fallback_query,)
        )
    standalone = str(payload.get("standalone_query") or fallback_query).strip() or fallback_query
    queries = dedupe_str_list(payload.get("search_queries"), max_items=max_queries)
    return QueryPreparationResult(
        standalone_query=standalone,
        search_queries=tuple(queries or [standalone]),
    )


def build_prepare_node(*, llm: ChatRunnable, agent_config: RagAgentConfig):
    async def prepare(state: RagState, config: RunnableConfig) -> dict[str, Any]:
        query = str(state.get("query") or "")
        attempt = state.get("attempt", 0) + 1
        follow_ups = state.get("follow_up_queries") or []
        if attempt > 1 and follow_ups:
            return {
                "attempt": attempt,
                "standalone_query": str(state.get("standalone_query") or query),
                "search_queries": list(follow_ups[: agent_config.max_queries]),
                "follow_up_queries": [],
            }

        scoped_ids = state.get("source_ids") or ()
        if (
            attempt == 1
            and agent_config.enable_adaptive_routing
            and bool(state.get("query_prepared"))
            and query.strip()
            and query.isascii()
            and classify_complexity(query=query, source_ids=scoped_ids) == "simple"
        ):
            clean_query = query.strip()
            return {
                "attempt": attempt,
                "standalone_query": clean_query,
                "search_queries": [clean_query],
                "complexity": "simple",
            }

        prior_queries = state.get("search_queries") or []
        scoped_titles = state.get("scoped_source_titles") or ()
        scoped_block = (
            f"Scoped attached document(s): {', '.join(scoped_titles)}\n"
            if scoped_titles
            else ""
        )
        response = await llm.ainvoke(
            [
                build_prompt_message(
                    build_query_preparation_prompt(
                        attempt=attempt,
                        max_queries=agent_config.max_queries,
                        prior_queries=prior_queries,
                        missing_info=str(state.get("missing_info") or ""),
                    )
                ),
                HumanMessage(
                    content=(
                        f"{format_conversation_tail(state.get('conversation_tail') or [])}"
                        f"{scoped_block}Current request: {query}"
                    )
                ),
            ],
            config=with_nostream(config),
        )
        parsed = _parse_query_preparation(
            extract_text(response.content),
            fallback_query=query,
            max_queries=agent_config.max_queries,
        )
        return {
            "attempt": attempt,
            "standalone_query": parsed.standalone_query,
            "search_queries": list(parsed.search_queries),
            "follow_up_queries": [],
            "usage": (state.get("usage") or RunUsage()).merge(RunUsage.from_message(response)),
        }

    return prepare
