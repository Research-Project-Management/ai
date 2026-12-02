"""Post-generation faithfulness & citation verifiers (Self-RAG ICLR 2024, ALCE EMNLP 2023)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.rag.retrieval.contracts import RankedPassage
from ai.agents.rag.workflow.contracts import RagAgentConfig, VerifyResult
from ai.agents.rag.workflow.prompts import build_verify_prompt, format_passage_snippets
from ai.shared.citations import strip_out_of_range_citations
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object, with_nostream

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
        cleaned, invalid = strip_out_of_range_citations(answer, len(passages))
        if not invalid:
            return VerifyResult(faithful=True, answer=answer)
        return VerifyResult(
            faithful=False,
            answer=cleaned,
            issues=(f"Removed out-of-range citation indices: {list(invalid)}",),
        )


def _format_verify_input(
    query: str,
    answer: str,
    passages: Sequence[RankedPassage],
    *,
    max_passages: int,
) -> str:
    lines: list[str] = [
        f"Question: {query}",
        "",
        "Evidence:",
        *format_passage_snippets(passages, max_passages=max_passages),
        "",
        f"Draft Answer:\n{answer}",
    ]
    return "\n".join(lines)


class LlmFaithfulnessVerifier:
    """Self-RAG style faithfulness critic with deterministic CitationVerifier fallback."""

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
                    SystemMessage(content=build_verify_prompt()),
                    HumanMessage(content=user_prompt),
                ],
                config=with_nostream(config),
            )
        except (RuntimeError, ValueError, TypeError, TimeoutError, OSError) as exc:
            logger.warning("Faithfulness verifier failed (%s); using citation check", type(exc).__name__)
            return base

        usage = RunUsage.from_message(response)
        payload = parse_json_object(extract_text(response.content))
        if payload is None or "faithful" not in payload:
            return base.model_copy(update={"usage": usage})

        faithful = bool(payload.get("faithful"))
        revised = str(payload.get("revised_answer") or "").strip()
        if not faithful and revised:
            cleaned_revised, _ = strip_out_of_range_citations(revised, len(passages))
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


def build_verifier(llm: ChatRunnable, cfg: RagAgentConfig) -> AnswerVerifier:
    """Factory creating the configured AnswerVerifier strategy."""
    citation = CitationVerifier()
    if not cfg.enable_faithfulness_check:
        return citation
    return LlmFaithfulnessVerifier(
        llm=llm,
        max_passages=cfg.max_grade_passages,
        fallback=citation,
    )
