"""Rolling-summary session compaction with tool-pair safety and overflow detection."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import httpx
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig

from ai.orchestrator.context.history.policy import choose_cut_index, safe_cut_index
from ai.orchestrator.context.history.prompt import build_compaction_messages
from ai.orchestrator.context.history.summarize import (
    parse_summary,
    render_summary,
    render_transcript,
)
from ai.orchestrator.context.history.validate import validate_summary
from ai.shared.contracts.errors import CONTEXT_OVERFLOW_MARKERS
from ai.shared.contracts.history.session import (
    CompactionConfig,
    CompactionReason,
    CompactionResult,
    ContextBudget,
    SessionSummary,
)
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, with_nostream

logger = logging.getLogger(__name__)


def is_context_overflow_error(exc: Exception) -> bool:
    """Return True when an LLM provider exception indicates a prompt context-window overflow."""
    parts = [str(exc)]
    for attr in ("code", "body", "message"):
        val = getattr(exc, attr, None)
        if val:
            parts.append(str(val))
    haystack = " ".join(parts).lower()
    return any(marker in haystack for marker in CONTEXT_OVERFLOW_MARKERS)


find_safe_cut_index = safe_cut_index


class NullCompactor:
    """No-op compactor used for stateless runs and unit tests."""

    async def compact(
        self,
        messages: Sequence[BaseMessage],
        *,
        existing: SessionSummary | None,
        config: RunnableConfig,
        budget: ContextBudget | None = None,
        force: bool = False,
        reason: CompactionReason = "threshold",
    ) -> CompactionResult:
        del messages, existing, config, budget, force
        return CompactionResult(reason=reason)


class RollingSummaryCompactor:
    """Compacts older turns into an immutable SessionSummary without deleting checkpoint history."""

    def __init__(
        self,
        llm: ChatRunnable,
        *,
        config: CompactionConfig | None = None,
    ) -> None:
        self._llm = llm
        self._config = config or CompactionConfig()

    @classmethod
    def from_budget(cls, llm: ChatRunnable, budget: ContextBudget) -> RollingSummaryCompactor:
        """Build a rolling compactor configured from a unified `ContextBudget`."""
        return cls(llm, config=budget.compaction)

    async def compact(
        self,
        messages: Sequence[BaseMessage],
        *,
        existing: SessionSummary | None,
        config: RunnableConfig,
        budget: ContextBudget | None = None,
        force: bool = False,
        reason: CompactionReason = "threshold",
    ) -> CompactionResult:
        cfg = budget.compaction if budget is not None else self._config
        cut_index = choose_cut_index(messages, existing, config=cfg, force=force)
        if cut_index is None:
            return CompactionResult(reason=reason)

        start = existing.compacted_count if existing is not None else 0
        newly_shadowed = render_transcript(messages[start:cut_index])
        if not newly_shadowed:
            return CompactionResult(reason=reason)

        prompt_messages: list[BaseMessage] = build_compaction_messages(
            existing_summary=render_summary(existing) if existing is not None else None,
            newly_shadowed=newly_shadowed,
            max_summary_chars=cfg.max_summary_chars,
        )

        try:
            response = await self._llm.ainvoke(prompt_messages, config=with_nostream(config))
        except (OSError, RuntimeError, TimeoutError, ValueError, httpx.HTTPError) as exc:
            logger.warning("Session compaction skipped due to summarizer error: %s", exc)
            return CompactionResult(reason=reason)

        try:
            summary = parse_summary(
                extract_text(response.content),
                compacted_count=cut_index,
                max_chars=cfg.max_summary_chars,
            )
            summary = validate_summary(summary, max_chars=cfg.max_summary_chars)
        except ValueError as exc:
            logger.warning("Session compaction rejected invalid summary: %s", exc)
            return CompactionResult(reason=reason)

        return CompactionResult(
            summary=summary,
            usage=RunUsage.from_message(response),
            reason=reason,
            compacted=True,
        )


__all__ = [
    "NullCompactor",
    "RollingSummaryCompactor",
    "find_safe_cut_index",
    "is_context_overflow_error",
]
