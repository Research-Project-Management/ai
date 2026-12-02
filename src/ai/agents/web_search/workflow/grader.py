"""Coverage graders (Strategy + Fallback) and O(|answer|) citation sanitizer for `web_search_agent`."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.web_search.ranking.contracts import RankedWebEvidence
from ai.agents.web_search.workflow.contracts import (
    CoverageVerdict,
    WebSearchAgentConfig,
    dedupe_query_list,
)
from ai.shared.citations import sanitize_citation_bounds
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object, with_nostream

logger = logging.getLogger(__name__)

_MAX_SNIPPET_CHARS = 360

__all__ = [
    "CoverageGrader",
    "HeuristicCoverageGrader",
    "LlmCoverageGrader",
    "build_coverage_grader",
    "sanitize_citation_bounds",
]


class CoverageGrader(Protocol):
    """Strategy interface grading whether fetched web evidence sufficiently answers a query."""

    async def grade(
        self,
        *,
        query: str,
        evidence: Sequence[RankedWebEvidence],
        round_index: int,
        config: RunnableConfig,
    ) -> CoverageVerdict:
        """Return sufficiency verdict, missing gap, and optional follow-up queries."""
        ...


class HeuristicCoverageGrader:
    """O(1) evidence-count grader used as fast default or resilience fallback."""

    def __init__(self, *, min_evidence_count: int = 1) -> None:
        self._min_count = max(1, min_evidence_count)

    async def grade(
        self,
        *,
        query: str,
        evidence: Sequence[RankedWebEvidence],
        round_index: int,
        config: RunnableConfig,
    ) -> CoverageVerdict:
        del query, round_index, config
        ok = len(evidence) >= self._min_count
        return CoverageVerdict(
            sufficient=ok,
            missing="" if ok else "Insufficient verified web evidence.",
        )


def _build_coverage_prompt(*, max_queries: int) -> str:
    return (
        "You are a strict web evidence coverage grader.\n"
        "Check whether the fetched web snippets contain enough verified facts to answer "
        "the Question accurately (not just paywalls, homepages, or navigation menus).\n"
        "If key facts are missing, set `sufficient` to false, describe what is missing in `missing`, "
        f"and propose 1 to {max_queries} targeted `follow_up_queries`.\n"
        "Respond with a JSON object only (no markdown fences, no `<think>` blocks):\n"
        '{"sufficient": true, "missing": "", "follow_up_queries": []}'
    )


def _format_evidence_input(
    query: str,
    evidence: Sequence[RankedWebEvidence],
    *,
    max_items: int,
) -> str:
    lines: list[str] = [f"Question: {query}", "", "Fetched evidence:"]
    for idx, item in enumerate(evidence[:max_items], start=1):
        snippet = item.content.strip().replace("\n", " ")[:_MAX_SNIPPET_CHARS]
        lines.append(f"[{idx}] ({item.title or item.url}) {snippet}")
    return "\n".join(lines)


def _parse_verdict(raw_text: str, *, max_queries: int) -> CoverageVerdict | None:
    payload = parse_json_object(raw_text)
    if payload is None or "sufficient" not in payload:
        return None

    sufficient = bool(payload.get("sufficient"))
    missing = str(payload.get("missing") or "").strip()
    queries = dedupe_query_list(payload.get("follow_up_queries"), max_items=max_queries)

    return CoverageVerdict(
        sufficient=sufficient,
        missing="" if sufficient else missing,
        follow_up_queries=() if sufficient else tuple(queries),
    )


class LlmCoverageGrader:
    """Semantic web coverage grader with fallback to HeuristicCoverageGrader."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        max_items: int = 5,
        max_queries: int = 3,
        fallback: CoverageGrader | None = None,
    ) -> None:
        self._llm = llm
        self._max_items = max(1, max_items)
        self._max_queries = max(1, max_queries)
        self._fallback: CoverageGrader = fallback or HeuristicCoverageGrader()

    async def grade(
        self,
        *,
        query: str,
        evidence: Sequence[RankedWebEvidence],
        round_index: int,
        config: RunnableConfig,
    ) -> CoverageVerdict:
        if not evidence:
            return CoverageVerdict(sufficient=False, missing="No web evidence fetched.")

        try:
            response = await self._llm.ainvoke(
                [
                    SystemMessage(content=_build_coverage_prompt(max_queries=self._max_queries)),
                    HumanMessage(
                        content=_format_evidence_input(
                            query, evidence, max_items=self._max_items
                        )
                    ),
                ],
                config=with_nostream(config),
            )
        except (RuntimeError, ValueError, TypeError, TimeoutError, OSError) as exc:
            logger.warning("Web coverage grader failed (%s); falling back", type(exc).__name__)
            return await self._fallback.grade(
                query=query, evidence=evidence, round_index=round_index, config=config
            )

        usage = RunUsage.from_message(response)
        parsed = _parse_verdict(extract_text(response.content), max_queries=self._max_queries)
        if parsed is None:
            fb = await self._fallback.grade(
                query=query, evidence=evidence, round_index=round_index, config=config
            )
            return fb.model_copy(update={"usage": usage})
        return parsed.model_copy(update={"usage": usage})


def build_coverage_grader(llm: ChatRunnable, cfg: WebSearchAgentConfig) -> CoverageGrader:
    """Factory creating the configured CoverageGrader strategy."""
    heuristic = HeuristicCoverageGrader(min_evidence_count=cfg.min_evidence_count)
    if not cfg.enable_semantic_grading:
        return heuristic
    return LlmCoverageGrader(
        llm=llm,
        max_items=cfg.max_grade_evidence,
        max_queries=cfg.max_sub_queries,
        fallback=heuristic,
    )
