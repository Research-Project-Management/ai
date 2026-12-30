"""Synthesize node for `web_search_agent`: generate cited answer from ranked evidence."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.web_search.capabilities.ranking.contracts import BlockedSourceReport
from ai.agents.web_search.prompting.prompts import (
    build_web_synthesis_prompt,
    format_web_evidence_block,
)
from ai.agents.web_search.workflow.contracts import WEB_ABSTENTION_RESPONSE
from ai.agents.web_search.workflow.state import WebSearchState
from ai.shared.citations.markers import sanitize_citation_markers, select_indexed_citations
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.errors import classify_upstream_failure
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, strip_reasoning
from ai.shared.prompting.composer import build_prompt_message


def _format_abstention_with_blocks(blocked_sources: Sequence[BlockedSourceReport]) -> str:
    if not blocked_sources:
        return WEB_ABSTENTION_RESPONSE
    details = "\n".join(f"- {b.url} ({b.reason})" for b in blocked_sources)
    return (
        f"{WEB_ABSTENTION_RESPONSE}\n\n"
        f"Các nguồn bị chặn hoặc không thể truy cập trực tiếp:\n{details}"
    )


async def run_synthesize(
    state: WebSearchState,
    config: RunnableConfig,
    *,
    llm: ChatRunnable,
) -> dict[str, Any]:
    """Synthesize cited answer from ranked evidence or return transparent abstention."""
    ranked_desc = state.get("ranked_desc") or []
    repacked = state.get("repacked_evidence") or []
    blocked = state.get("blocked_sources") or []
    if state.get("abstain", False) or not ranked_desc:
        return {
            "final_answer": _format_abstention_with_blocks(blocked),
            "citations": [],
            "abstain": True,
            "verified": True,
        }

    raw_query = str(state.get("query") or "").strip()
    standalone = str(state.get("standalone_query") or "").strip()
    missing_info = str(state.get("missing_info") or "").strip()
    if raw_query and standalone and raw_query.lower() != standalone.lower():
        query = f"{raw_query}\n(Resolved search context: {standalone})"
    else:
        query = raw_query or standalone
    user_prompt = format_web_evidence_block(
        query=query,
        repacked=repacked,
        ranked_desc=ranked_desc,
        blocked_sources=blocked,
        missing_info=missing_info,
    )
    sys_prompt = build_web_synthesis_prompt(
        has_blocked_sources=bool(blocked),
        has_partial_coverage=bool(missing_info),
    )
    try:
        response = await llm.ainvoke(
            [build_prompt_message(sys_prompt), HumanMessage(content=user_prompt)],
            config=config,
        )
    except Exception as exc:
        failure = classify_upstream_failure(exc)
        if not (
            failure.retryable
            or isinstance(exc, (RuntimeError, ValueError, TypeError, TimeoutError, OSError))
        ):
            raise
        # External search evidence can still be reported as unavailable without
        # inventing a synthesized answer when the optional writer is rate-limited.
        return {
            "final_answer": _format_abstention_with_blocks(blocked),
            "citations": [],
            "abstain": True,
            "verified": True,
            "generation_error": type(exc).__name__,
        }
    raw_answer = strip_reasoning(extract_text(response.content))
    answer_text, _, phantom_count = sanitize_citation_markers(
        raw_answer, valid_indices=frozenset(range(1, len(ranked_desc) + 1))
    )
    citations = select_indexed_citations(
        answer_text,
        [item.to_citation() for item in ranked_desc],
    )
    prior_usage = state.get("usage") or RunUsage()
    return {
        "final_answer": answer_text,
        "citations": citations,
        "abstain": False,
        "verified": phantom_count == 0,
        "usage": prior_usage.merge(RunUsage.from_message(response)),
    }


__all__ = ["run_synthesize"]
