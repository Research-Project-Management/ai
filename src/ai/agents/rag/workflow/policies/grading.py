"""Evidence sufficiency graders (Strategy + Fallback) for Corrective & Multi-Hop RAG."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Protocol

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.agent_runtime.workflow.turn import dedupe_str_list
from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage
from ai.agents.rag.capabilities.retrieval.coverage_matrix import RetrievalCoverageMatrix
from ai.agents.rag.workflow.contracts import CragConfidence, GradeResult, RagAgentConfig
from ai.agents.rag.workflow.policies.complexity import classify_complexity
from ai.agents.rag.workflow.policies.confidence import assess_passage_confidence
from ai.agents.rag.workflow.policies.coverage import (
    build_missing_source_queries,
    format_missing_coverage_summary,
    format_source_label,
    resolve_source_title_map,
)
from ai.agents.rag.workflow.prompts import build_grade_prompt, format_passage_snippets
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.errors import classify_upstream_failure
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object, with_nostream
from ai.shared.prompting.composer import build_prompt_message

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
    """O(1) 3-band CRAG confidence (`correct`/`ambiguous`/`incorrect`) and multi-source coverage grader."""

    def __init__(
        self,
        *,
        min_passages: int = 1,
        max_queries: int = 3,
    ) -> None:
        self._min_passages = max(1, min_passages)
        self._max_queries = max(1, max_queries)

    async def grade(
        self,
        *,
        query: str,
        passages: Sequence[RankedPassage],
        attempt: int,
        config: RunnableConfig,
        coverage_matrix: RetrievalCoverageMatrix | None = None,
        scoped_source_ids: Sequence[str] = (),
        sub_queries: Sequence[str] = (),
        scoped_source_titles: Sequence[str] = (),
        source_title_map: Mapping[str, str] | None = None,
    ) -> GradeResult:
        del config
        if len(passages) < self._min_passages:
            empty_conf: CragConfidence = "incorrect" if not passages else "ambiguous"
            return GradeResult(
                sufficient=False,
                confidence=empty_conf,
                missing="Insufficient retrieved passages.",
            )

        matrix = coverage_matrix or (
            RetrievalCoverageMatrix.from_passages(
                passages, scoped_source_ids=scoped_source_ids, sub_queries=sub_queries
            )
            if len(scoped_source_ids) > 1
            else None
        )
        if (
            attempt <= 1
            and matrix is not None
            and len(matrix.scoped_source_ids) > 1
            and matrix.missing_sources
        ):
            titles = resolve_source_title_map(
                matrix.scoped_source_ids, scoped_source_titles, source_title_map
            )
            missing_msg = format_missing_coverage_summary(matrix, title_map=titles)
            follow_ups = build_missing_source_queries(
                query,
                matrix,
                passages=passages,
                scoped_source_titles=scoped_source_titles,
                title_map=titles,
                max_queries=self._max_queries,
            )
            return GradeResult(
                sufficient=False,
                confidence="ambiguous",
                missing=missing_msg,
                follow_up_queries=follow_ups,
            )

        confidence = assess_passage_confidence(query, passages)
        if confidence == "correct":
            return GradeResult(sufficient=True, confidence="correct", missing="")

        top_score = max(p.rerank_score for p in passages)
        if confidence == "incorrect":
            return GradeResult(
                sufficient=False,
                confidence="incorrect",
                missing=f"Retrieved passages are off-topic or below relevance floor (top_score={top_score:.2f}).",
            )
        return GradeResult(
            sufficient=False,
            confidence="ambiguous",
            missing=f"Retrieved evidence confidence is ambiguous (top_score={top_score:.2f}); refinement needed.",
        )


def _select_grade_indices(passages: Sequence[RankedPassage], *, max_passages: int) -> list[int]:
    """Guarantee at least one passage per retrieved source within `max_passages` when grading."""
    total = len(passages)
    budget = max(1, max_passages)
    if total <= budget:
        return list(range(1, total + 1))

    selected: list[int] = []
    seen_sources: set[str] = set()
    for idx, p in enumerate(passages, start=1):
        if p.source_id not in seen_sources:
            seen_sources.add(p.source_id)
            selected.append(idx)
            if len(selected) >= budget:
                break

    selected_set = set(selected)
    for idx in range(1, total + 1):
        if len(selected_set) >= budget:
            break
        selected_set.add(idx)
    return sorted(selected_set)


def _format_grade_input(
    query: str,
    passages: Sequence[RankedPassage],
    *,
    max_passages: int,
    coverage_matrix: RetrievalCoverageMatrix | None = None,
    scoped_source_titles: Sequence[str] = (),
    source_title_map: Mapping[str, str] | None = None,
) -> str:
    selected_indices = _select_grade_indices(passages, max_passages=max_passages)
    lines: list[str] = [f"Question: {query}"]

    clean_titles = tuple(t.strip() for t in scoped_source_titles if t.strip())
    if clean_titles:
        lines.append(f"Scoped attached document(s): {', '.join(clean_titles)}")

    if coverage_matrix is not None and len(coverage_matrix.scoped_source_ids) > 1:
        titles = resolve_source_title_map(
            coverage_matrix.scoped_source_ids, clean_titles, source_title_map
        )
        lines.append("Scoped source coverage:")
        if coverage_matrix.covered_sources:
            cov = ", ".join(format_source_label(s, titles) for s in coverage_matrix.covered_sources)
            lines.append(f"- Covered sources: {cov}")
        if coverage_matrix.thin_sources:
            thin = ", ".join(format_source_label(s, titles) for s in coverage_matrix.thin_sources)
            lines.append(f"- Thin attached sources (below quota): {thin}")
        if coverage_matrix.missing_sources:
            miss = ", ".join(
                format_source_label(s, titles) for s in coverage_matrix.missing_sources
            )
            lines.append(f"- Missing attached sources (0 passages): {miss}")

    lines.extend(
        [
            "",
            "Retrieved passages:",
            *format_passage_snippets(
                passages,
                max_passages=max_passages,
                include_title=True,
                selected_indices=selected_indices,
            ),
        ]
    )
    return "\n".join(lines)


def _parse_grade(
    raw_text: str,
    *,
    max_queries: int,
    default_insufficient_confidence: CragConfidence = "ambiguous",
) -> GradeResult | None:
    payload = parse_json_object(raw_text)
    if payload is None or "sufficient" not in payload:
        return None
    sufficient = bool(payload.get("sufficient"))
    raw_conf = str(payload.get("confidence") or "").strip().lower()
    if sufficient:
        confidence: CragConfidence = "correct"
    elif raw_conf == "incorrect":
        confidence = "incorrect"
    elif raw_conf == "ambiguous":
        confidence = "ambiguous"
    else:
        confidence = default_insufficient_confidence
    missing = str(payload.get("missing") or "").strip()
    queries = dedupe_str_list(payload.get("follow_up_queries"), max_items=max_queries)
    return GradeResult(
        sufficient=sufficient,
        confidence=confidence,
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
        self._fallback: EvidenceGrader = fallback or HeuristicGrader(
            max_queries=self._max_queries,
        )

    async def _call_fallback(
        self,
        *,
        query: str,
        passages: Sequence[RankedPassage],
        attempt: int,
        config: RunnableConfig,
        coverage_matrix: RetrievalCoverageMatrix | None,
        scoped_source_titles: Sequence[str],
        source_title_map: Mapping[str, str] | None,
    ) -> GradeResult:
        if isinstance(self._fallback, HeuristicGrader):
            return await self._fallback.grade(
                query=query,
                passages=passages,
                attempt=attempt,
                config=config,
                coverage_matrix=coverage_matrix,
                scoped_source_titles=scoped_source_titles,
                source_title_map=source_title_map,
            )
        return await self._fallback.grade(
            query=query, passages=passages, attempt=attempt, config=config
        )

    async def grade(
        self,
        *,
        query: str,
        passages: Sequence[RankedPassage],
        attempt: int,
        config: RunnableConfig,
        coverage_matrix: RetrievalCoverageMatrix | None = None,
        scoped_source_ids: Sequence[str] = (),
        sub_queries: Sequence[str] = (),
        scoped_source_titles: Sequence[str] = (),
        source_title_map: Mapping[str, str] | None = None,
    ) -> GradeResult:
        if not passages:
            return GradeResult(
                sufficient=False,
                confidence="incorrect",
                missing="No passages retrieved.",
            )

        matrix = coverage_matrix or (
            RetrievalCoverageMatrix.from_passages(
                passages, scoped_source_ids=scoped_source_ids, sub_queries=sub_queries
            )
            if len(scoped_source_ids) > 1
            else None
        )
        sys_prompt = build_grade_prompt(max_queries=self._max_queries)
        user_prompt = _format_grade_input(
            query,
            passages,
            max_passages=self._max_passages,
            coverage_matrix=matrix,
            scoped_source_titles=scoped_source_titles,
            source_title_map=source_title_map,
        )
        try:
            response = await self._llm.ainvoke(
                [build_prompt_message(sys_prompt), HumanMessage(content=user_prompt)],
                config=with_nostream(config),
            )
        except Exception as exc:
            # Provider 429/5xx/timeout failures are expected transient failures
            # for an optional semantic grader. Fall back to the deterministic
            # grader instead of aborting the whole RAG specialist and causing
            # the orchestrator to retry the complete workflow.
            failure = classify_upstream_failure(exc)
            if not (
                failure.retryable
                or isinstance(exc, (RuntimeError, ValueError, TypeError, TimeoutError, OSError))
            ):
                raise
            logger.warning(
                "Semantic grader failed (%s/%s); falling back",
                type(exc).__name__,
                failure.kind,
            )
            return await self._call_fallback(
                query=query,
                passages=passages,
                attempt=attempt,
                config=config,
                coverage_matrix=matrix,
                scoped_source_titles=scoped_source_titles,
                source_title_map=source_title_map,
            )

        usage = RunUsage.from_message(response)
        heuristic_conf = assess_passage_confidence(query, passages)
        default_insuff: CragConfidence = (
            "incorrect" if heuristic_conf == "incorrect" else "ambiguous"
        )
        parsed = _parse_grade(
            extract_text(response.content),
            max_queries=self._max_queries,
            default_insufficient_confidence=default_insuff,
        )
        if parsed is None:
            fb = await self._call_fallback(
                query=query,
                passages=passages,
                attempt=attempt,
                config=config,
                coverage_matrix=matrix,
                scoped_source_titles=scoped_source_titles,
                source_title_map=source_title_map,
            )
            return fb.model_copy(update={"usage": usage})
        # Do not let a semantic grader turn a retrieved, lexically relevant
        # passage into a hard abstention on its own.  Providers occasionally
        # over-call `incorrect` for cross-lingual or paraphrased questions.
        # Keep the answer on the bounded retry path as `ambiguous`; the
        # deterministic verifier still decides whether the generated answer
        # can be released.  Truly unrelated evidence remains `incorrect` via
        # the heuristic signal.
        if (
            not parsed.sufficient
            and parsed.effective_confidence == "incorrect"
            and heuristic_conf != "incorrect"
            and max((passage.rerank_score for passage in passages), default=0.0) >= 0.20
        ):
            parsed = parsed.model_copy(update={"confidence": "ambiguous"})
        return parsed.model_copy(update={"usage": usage})


class AdaptiveEvidenceGrader:
    """Routes grading to a fast 3-band simple grader, escalating ambiguous/complex turns to LLM."""

    def __init__(
        self,
        *,
        simple_grader: EvidenceGrader,
        complex_grader: EvidenceGrader,
    ) -> None:
        self._simple_grader = simple_grader
        self._complex_grader = complex_grader

    @staticmethod
    async def _invoke_delegate(
        delegate: EvidenceGrader,
        *,
        query: str,
        passages: Sequence[RankedPassage],
        attempt: int,
        config: RunnableConfig,
        coverage_matrix: RetrievalCoverageMatrix | None,
        scoped_source_ids: Sequence[str],
        sub_queries: Sequence[str],
        scoped_source_titles: Sequence[str],
        source_title_map: Mapping[str, str] | None,
    ) -> GradeResult:
        if isinstance(delegate, (HeuristicGrader, LlmEvidenceGrader)):
            return await delegate.grade(
                query=query,
                passages=passages,
                attempt=attempt,
                config=config,
                coverage_matrix=coverage_matrix,
                scoped_source_ids=scoped_source_ids,
                sub_queries=sub_queries,
                scoped_source_titles=scoped_source_titles,
                source_title_map=source_title_map,
            )
        return await delegate.grade(query=query, passages=passages, attempt=attempt, config=config)

    async def grade_for_complexity(
        self,
        *,
        complexity: str,
        query: str,
        passages: Sequence[RankedPassage],
        attempt: int,
        config: RunnableConfig,
        coverage_matrix: RetrievalCoverageMatrix | None = None,
        scoped_source_ids: Sequence[str] = (),
        sub_queries: Sequence[str] = (),
        scoped_source_titles: Sequence[str] = (),
        source_title_map: Mapping[str, str] | None = None,
    ) -> GradeResult:
        if complexity == "complex":
            return await self._invoke_delegate(
                self._complex_grader,
                query=query,
                passages=passages,
                attempt=attempt,
                config=config,
                coverage_matrix=coverage_matrix,
                scoped_source_ids=scoped_source_ids,
                sub_queries=sub_queries,
                scoped_source_titles=scoped_source_titles,
                source_title_map=source_title_map,
            )

        fast_verdict = await self._invoke_delegate(
            self._simple_grader,
            query=query,
            passages=passages,
            attempt=attempt,
            config=config,
            coverage_matrix=coverage_matrix,
            scoped_source_ids=scoped_source_ids,
            sub_queries=sub_queries,
            scoped_source_titles=scoped_source_titles,
            source_title_map=source_title_map,
        )
        # Escalate single-hop `ambiguous` band to semantic LLM grader to verify relevance or generate follow-ups
        if fast_verdict.effective_confidence == "ambiguous" and passages:
            return await self._invoke_delegate(
                self._complex_grader,
                query=query,
                passages=passages,
                attempt=attempt,
                config=config,
                coverage_matrix=coverage_matrix,
                scoped_source_ids=scoped_source_ids,
                sub_queries=sub_queries,
                scoped_source_titles=scoped_source_titles,
                source_title_map=source_title_map,
            )
        return fast_verdict

    async def grade(
        self,
        *,
        query: str,
        passages: Sequence[RankedPassage],
        attempt: int,
        config: RunnableConfig,
        coverage_matrix: RetrievalCoverageMatrix | None = None,
        scoped_source_ids: Sequence[str] = (),
        sub_queries: Sequence[str] = (),
        scoped_source_titles: Sequence[str] = (),
        source_title_map: Mapping[str, str] | None = None,
    ) -> GradeResult:
        effective_ids = (
            coverage_matrix.scoped_source_ids if coverage_matrix is not None else scoped_source_ids
        )
        complexity = classify_complexity(query=query, source_ids=effective_ids)
        return await self.grade_for_complexity(
            complexity=complexity,
            query=query,
            passages=passages,
            attempt=attempt,
            config=config,
            coverage_matrix=coverage_matrix,
            scoped_source_ids=scoped_source_ids,
            sub_queries=sub_queries,
            scoped_source_titles=scoped_source_titles,
            source_title_map=source_title_map,
        )


def build_grader(
    llm: ChatRunnable,
    cfg: RagAgentConfig,
    *,
    complex_grader: EvidenceGrader | None = None,
) -> EvidenceGrader:
    """Factory creating the configured EvidenceGrader strategy."""
    heuristic = HeuristicGrader(
        min_passages=cfg.min_passages,
        max_queries=cfg.max_queries,
    )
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
