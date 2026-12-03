"""Evidence sufficiency graders (Strategy + Fallback) for Corrective & Multi-Hop RAG."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.rag.retrieval.contracts import RankedPassage
from ai.agents.rag.workflow.contracts import GradeResult, RagAgentConfig
from ai.agents.rag.workflow.prompts import (
    build_grade_prompt,
    format_passage_snippets,
)
from ai.agents.rag.workflow.router import classify_complexity
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object, with_nostream
from ai.shared.workflow.turn import dedupe_str_list

logger = logging.getLogger(__name__)


class EvidenceGrader(Protocol):
    """Strategy interface evaluating whether retrieved passages sufficiently answer a query."""

    async def grade(
        self,
        *,
        query: str,
        passages: Sequence[RankedPassage],
        attempt: int,
        config: RunnableConfig,
    ) -> GradeResult:
        """Return sufficiency verdict, missing gap, and optional follow-up queries."""
        ...


class HeuristicGrader:
    """O(1) passage-count grader used as fast default or resilience fallback."""

    def __init__(self, *, min_passages: int = 1) -> None:
        self._min_passages = max(1, min_passages)

    async def grade(
        self,
        *,
        query: str,
        passages: Sequence[RankedPassage],
        attempt: int,
        config: RunnableConfig,
    ) -> GradeResult:
        del query, attempt, config
        ok = len(passages) >= self._min_passages
        return GradeResult(
            sufficient=ok,
            missing="" if ok else "Insufficient retrieved passages.",
        )


def _format_grade_input(
    query: str,
    passages: Sequence[RankedPassage],
    *,
    max_passages: int,
) -> str:
    lines: list[str] = [
        f"Question: {query}",
        "",
        "Retrieved passages:",
        *format_passage_snippets(passages, max_passages=max_passages, include_title=True),
    ]
    return "\n".join(lines)


def _parse_grade(raw_text: str, *, max_queries: int) -> GradeResult | None:
    payload = parse_json_object(raw_text)
    if payload is None or "sufficient" not in payload:
        return None

    sufficient = bool(payload.get("sufficient"))
    missing = str(payload.get("missing") or "").strip()
    queries = dedupe_str_list(payload.get("follow_up_queries"), max_items=max_queries)

    return GradeResult(
        sufficient=sufficient,
        missing="" if sufficient else missing,
        follow_up_queries=() if sufficient else tuple(queries),
    )


class LlmEvidenceGrader:
    """Semantic sufficiency & multi-hop gap grader with fallback to HeuristicGrader."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        max_passages: int = 5,
        max_queries: int = 3,
        fallback: EvidenceGrader | None = None,
    ) -> None:
        self._llm = llm
        self._max_passages = max(1, max_passages)
        self._max_queries = max(1, max_queries)
        self._fallback: EvidenceGrader = fallback or HeuristicGrader()

    async def grade(
        self,
        *,
        query: str,
        passages: Sequence[RankedPassage],
        attempt: int,
        config: RunnableConfig,
    ) -> GradeResult:
        if not passages:
            return GradeResult(sufficient=False, missing="No passages retrieved.")

        sys_prompt = build_grade_prompt(max_queries=self._max_queries)
        user_prompt = _format_grade_input(query, passages, max_passages=self._max_passages)
        try:
            response = await self._llm.ainvoke(
                [
                    SystemMessage(content=sys_prompt),
                    HumanMessage(content=user_prompt),
                ],
                config=with_nostream(config),
            )
        except (RuntimeError, ValueError, TypeError, TimeoutError, OSError) as exc:
            logger.warning("Semantic grader failed (%s); falling back", type(exc).__name__)
            return await self._fallback.grade(
                query=query, passages=passages, attempt=attempt, config=config
            )

        usage = RunUsage.from_message(response)
        parsed = _parse_grade(extract_text(response.content), max_queries=self._max_queries)
        if parsed is None:
            fb = await self._fallback.grade(
                query=query, passages=passages, attempt=attempt, config=config
            )
            return fb.model_copy(update={"usage": usage})
        return parsed.model_copy(update={"usage": usage})


class AdaptiveEvidenceGrader:
    """Routes grading to a fast simple grader or semantic complex grader by query complexity."""

    def __init__(
        self,
        *,
        simple_grader: EvidenceGrader,
        complex_grader: EvidenceGrader,
    ) -> None:
        self._simple_grader = simple_grader
        self._complex_grader = complex_grader

    async def grade_for_complexity(
        self,
        *,
        complexity: str,
        query: str,
        passages: Sequence[RankedPassage],
        attempt: int,
        config: RunnableConfig,
    ) -> GradeResult:
        delegate = self._complex_grader if complexity == "complex" else self._simple_grader
        return await delegate.grade(
            query=query, passages=passages, attempt=attempt, config=config
        )

    async def grade(
        self,
        *,
        query: str,
        passages: Sequence[RankedPassage],
        attempt: int,
        config: RunnableConfig,
    ) -> GradeResult:
        complexity = classify_complexity(query=query)
        return await self.grade_for_complexity(
            complexity=complexity,
            query=query,
            passages=passages,
            attempt=attempt,
            config=config,
        )


def build_grader(
    llm: ChatRunnable,
    cfg: RagAgentConfig,
    *,
    complex_grader: EvidenceGrader | None = None,
) -> EvidenceGrader:
    """Factory creating the configured EvidenceGrader strategy."""
    heuristic = HeuristicGrader(min_passages=cfg.min_passages)
    if cfg.enable_adaptive_routing:
        semantic: EvidenceGrader = complex_grader or LlmEvidenceGrader(
            llm=llm,
            max_passages=cfg.max_grade_passages,
            max_queries=cfg.max_queries,
            fallback=heuristic,
        )
        return AdaptiveEvidenceGrader(simple_grader=heuristic, complex_grader=semantic)
    if complex_grader is not None:
        return complex_grader
    if not cfg.enable_semantic_grading:
        return heuristic
    return LlmEvidenceGrader(
        llm=llm,
        max_passages=cfg.max_grade_passages,
        max_queries=cfg.max_queries,
        fallback=heuristic,
    )
