"""Post-generation faithfulness and inline citation verifiers."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage
from ai.agents.rag.workflow.contracts import (
    CragConfidence,
    RagAgentConfig,
    VerifyResult,
)
from ai.agents.rag.workflow.policies.confidence import detect_faithfulness_risks
from ai.agents.rag.workflow.prompts import build_verify_prompt, format_passage_snippets
from ai.shared.citations.markers import extract_cited_indices, sanitize_citation_markers
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.errors import classify_upstream_failure
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object, with_nostream
from ai.shared.prompting.composer import build_prompt_message

logger = logging.getLogger(__name__)


class AnswerVerifier(Protocol):
    """Strategy interface verifying faithfulness and citation validity of a generated answer."""

    async def verify(
        self,
        *,
        query: str,
        answer: str,
        passages: Sequence[RankedPassage],
        config: RunnableConfig,
    ) -> VerifyResult:
        """Return faithfulness verdict and sanitized/revised answer."""
        ...


class CitationVerifier:
    """O(|answer|) deterministic verifier stripping out-of-range hallucinated citation indices."""

    async def verify(
        self,
        *,
        query: str,
        answer: str,
        passages: Sequence[RankedPassage],
        config: RunnableConfig,
    ) -> VerifyResult:
        del query, config
        valid_indices = frozenset(range(1, len(passages) + 1))
        cleaned, _, phantom_count = sanitize_citation_markers(answer, valid_indices=valid_indices)
        if phantom_count == 0:
            return VerifyResult(faithful=True, answer=cleaned)
        return VerifyResult(
            faithful=False,
            answer=cleaned,
            issues=(f"Removed {phantom_count} out-of-range or malformed citation marker(s).",),
        )


def _select_verify_indices(
    answer: str,
    *,
    total_passages: int,
    max_passages: int,
) -> list[int]:
    """Include every `[cite:K]`/`[[cite:K]]` index cited in `answer`, then fill up to `max_passages`."""
    if total_passages <= 0:
        return []
    cited = extract_cited_indices(
        answer,
        max_index=total_passages,
    )
    selected = set(cited)
    target = max(1, max_passages)
    for idx in range(1, total_passages + 1):
        if len(selected) >= target:
            break
        selected.add(idx)
    return sorted(selected)


def _format_verify_input(
    query: str,
    answer: str,
    passages: Sequence[RankedPassage],
    *,
    max_passages: int,
) -> str:
    selected_indices = _select_verify_indices(
        answer,
        total_passages=len(passages),
        max_passages=max_passages,
    )
    lines: list[str] = [
        f"Question: {query}",
        "",
        "Evidence:",
        *format_passage_snippets(
            passages,
            max_passages=max_passages,
            selected_indices=selected_indices,
        ),
        "",
        f"Draft Answer:\n{answer}",
    ]
    return "\n".join(lines)


class LlmFaithfulnessVerifier:
    """LLM faithfulness critic with deterministic CitationVerifier fallback."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        max_passages: int = 6,
        fallback: AnswerVerifier | None = None,
    ) -> None:
        self._llm = llm
        self._max_passages = max(1, max_passages)
        self._fallback: AnswerVerifier = fallback or CitationVerifier()

    async def verify(
        self,
        *,
        query: str,
        answer: str,
        passages: Sequence[RankedPassage],
        config: RunnableConfig,
    ) -> VerifyResult:
        base = await self._fallback.verify(
            query=query, answer=answer, passages=passages, config=config
        )
        if not passages or not base.answer.strip():
            return base

        user_prompt = _format_verify_input(
            query, base.answer, passages, max_passages=self._max_passages
        )
        try:
            response = await self._llm.ainvoke(
                [
                    build_prompt_message(build_verify_prompt()),
                    HumanMessage(content=user_prompt),
                ],
                config=with_nostream(config),
            )
        except Exception as exc:
            failure = classify_upstream_failure(exc)
            if not (
                failure.retryable
                or isinstance(exc, (RuntimeError, ValueError, TypeError, TimeoutError, OSError))
            ):
                raise
            logger.warning(
                "Faithfulness verifier failed (%s/%s); marking answer unverified",
                type(exc).__name__,
                failure.kind,
            )
            return base.model_copy(
                update={
                    "faithful": False,
                    "issues": (*base.issues, "faithfulness_verifier_unavailable"),
                }
            )

        usage = RunUsage.from_message(response)
        payload = parse_json_object(extract_text(response.content))
        if payload is None or "faithful" not in payload:
            return base.model_copy(
                update={
                    "faithful": False,
                    "issues": (*base.issues, "faithfulness_verifier_invalid_output"),
                    "usage": usage,
                }
            )

        faithful = bool(payload.get("faithful"))
        revised = str(payload.get("revised_answer") or "").strip()
        if not faithful and revised:
            valid_indices = frozenset(range(1, len(passages) + 1))
            cleaned_revised, _, _ = sanitize_citation_markers(revised, valid_indices=valid_indices)
            final_text = cleaned_revised
        else:
            final_text = base.answer
        raw_issues = payload.get("issues")
        issues = (
            tuple(str(item).strip() for item in raw_issues if str(item).strip())
            if isinstance(raw_issues, list)
            else base.issues
        )
        return VerifyResult(
            faithful=faithful and base.faithful,
            answer=final_text,
            issues=issues,
            usage=usage,
        )


class AdaptiveFaithfulnessVerifier:
    """Selective Self-RAG `ISSUP` verifier escalating to LLM critique only on hallucination risks."""

    def __init__(
        self,
        *,
        fast_verifier: CitationVerifier,
        llm_verifier: LlmFaithfulnessVerifier,
    ) -> None:
        self._fast = fast_verifier
        self._llm_verifier = llm_verifier

    async def verify_for_context(
        self,
        *,
        query: str,
        answer: str,
        passages: Sequence[RankedPassage],
        config: RunnableConfig,
        crag_verdict: CragConfidence = "correct",
    ) -> VerifyResult:
        base = await self._fast.verify(query=query, answer=answer, passages=passages, config=config)
        if not passages or not base.answer.strip():
            return base
        risks = detect_faithfulness_risks(
            answer,
            passages,
            phantom_citations_removed=not base.faithful,
            crag_verdict=crag_verdict,
        )
        if not risks:
            return base
        critique = await self._llm_verifier.verify(
            query=query,
            answer=base.answer,
            passages=passages,
            config=config,
        )
        # Preserve phantom-citation issue telemetry if `base` already stripped invalid markers
        if not base.faithful and critique.faithful and not critique.issues:
            return critique.model_copy(update={"issues": base.issues})
        return critique

    async def verify(
        self,
        *,
        query: str,
        answer: str,
        passages: Sequence[RankedPassage],
        config: RunnableConfig,
    ) -> VerifyResult:
        return await self.verify_for_context(
            query=query,
            answer=answer,
            passages=passages,
            config=config,
            crag_verdict="correct",
        )


def build_verifier(llm: ChatRunnable, cfg: RagAgentConfig) -> AnswerVerifier:
    """Factory creating the configured AnswerVerifier strategy."""
    citation = CitationVerifier()
    # Preserve the explicit full-check mode for callers that only set
    # `enable_faithfulness_check`; production settings populate both flags and
    # therefore select the cheaper adaptive fast path.
    explicit_full_check = (
        cfg.enable_faithfulness_check and "enable_adaptive_faithfulness" not in cfg.model_fields_set
    )
    if cfg.enable_adaptive_faithfulness and not explicit_full_check:
        return AdaptiveFaithfulnessVerifier(
            fast_verifier=citation,
            llm_verifier=LlmFaithfulnessVerifier(
                llm=llm,
                max_passages=cfg.max_grade_passages,
                fallback=citation,
            ),
        )
    if cfg.enable_faithfulness_check:
        return LlmFaithfulnessVerifier(
                llm=llm,
            max_passages=cfg.max_grade_passages,
            fallback=citation,
        )
    return citation
