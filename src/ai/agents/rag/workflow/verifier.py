"""Post-generation faithfulness & citation verifiers (Self-RAG ICLR 2024, ALCE EMNLP 2023)."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Final, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ai.agents.rag.retrieval.contracts import RankedPassage
from ai.agents.rag.workflow.contracts import RagAgentConfig, VerifyResult
from ai.agents.rag.workflow.prompts import build_verify_prompt
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, parse_json_object, with_nostream

logger = logging.getLogger(__name__)

_CITE_TAG_RE: Final[re.Pattern[str]] = re.compile(r"\[\[cite:(\d+)\]\]|\[(\d+)\]")
_MAX_SNIPPET_CHARS = 360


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
        max_idx = len(passages)
        invalid: list[int] = []

        def _check(match: re.Match[str]) -> str:
            raw = match.group(1) or match.group(2)
            idx = int(raw)
            if 1 <= idx <= max_idx:
                return match.group(0)
            invalid.append(idx)
            return ""

        cleaned = _CITE_TAG_RE.sub(_check, answer)
        if not invalid:
            return VerifyResult(faithful=True, answer=answer)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        return VerifyResult(
            faithful=False,
            answer=cleaned,
            issues=(f"Removed out-of-range citation indices: {sorted(set(invalid))}",),
        )


def _format_verify_input(
    query: str,
    answer: str,
    passages: Sequence[RankedPassage],
    *,
    max_passages: int,
) -> str:
    lines: list[str] = [f"Question: {query}", "", "Evidence:"]
    for idx, p in enumerate(passages[:max_passages], start=1):
        snippet = p.content.strip().replace("\n", " ")[:_MAX_SNIPPET_CHARS]
        lines.append(f"[{idx}] {snippet}")
    lines.extend(["", f"Draft Answer:\n{answer}"])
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
        final_text = revised if (not faithful and revised) else base.answer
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
