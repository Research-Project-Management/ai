"""Rolling-summary session compaction with tool-pair safety and overflow detection."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from ai.shared.contracts.errors import CONTEXT_OVERFLOW_MARKERS
from ai.shared.contracts.prompts import CLEAN_TYPOGRAPHY_RULE
from ai.shared.contracts.session import (
    CompactionConfig,
    ContextBudget,
    SessionSummary,
    estimate_tokens,
)
from ai.shared.contracts.text import prune_head_tail
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, with_nostream

logger = logging.getLogger(__name__)

_COMPACTION_SYSTEM_PROMPT = (
    "Condense earlier conversation into a concise, factual working summary for future turns.\n"
    "Rules:\n"
    "1. Preserve user goals, constraints, decisions, file/document/citation/entity IDs, and open questions.\n"
    f"2. Rely strictly on the transcript and prior summary; never invent details. {CLEAN_TYPOGRAPHY_RULE}"
)


def is_context_overflow_error(exc: Exception) -> bool:
    """Return True when an LLM provider exception indicates a prompt context-window overflow."""
    parts = [str(exc)]
    for attr in ("code", "body", "message"):
        val = getattr(exc, attr, None)
        if val:
            parts.append(str(val))
    haystack = " ".join(parts).lower()
    return any(marker in haystack for marker in CONTEXT_OVERFLOW_MARKERS)


def _msg_role(msg: BaseMessage) -> str:
    if isinstance(msg, HumanMessage):
        return "user"
    if isinstance(msg, AIMessage):
        return "assistant"
    if isinstance(msg, ToolMessage):
        return "tool"
    return "system"


def find_safe_cut_index(messages: Sequence[BaseMessage], target: int) -> int:
    """Adjust `target` so the cut never splits an AIMessage(tool_calls) from its ToolMessages."""
    n = len(messages)
    idx = max(0, min(target, n))
    # Never cut right before a ToolMessage; step back before the owning assistant tool_calls turn.
    while idx > 0 and idx < n and isinstance(messages[idx], ToolMessage):
        idx -= 1
    while (
        idx > 0
        and isinstance(messages[idx - 1], AIMessage)
        and getattr(messages[idx - 1], "tool_calls", None)
    ):
        idx -= 1
    return idx


def _render_slice_for_summary(messages: Sequence[BaseMessage]) -> str:
    lines: list[str] = []
    for msg in messages:
        text = extract_text(msg.content).strip()
        if not text:
            continue
        pruned, _ = prune_head_tail(text, threshold_chars=2_400, head_chars=1_200, tail_chars=400)
        lines.append(f"{_msg_role(msg)}: {pruned}")
    return "\n".join(lines)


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
    ) -> SessionSummary | None:
        del messages, existing, config, budget, force
        return None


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

    def _should_compact(
        self,
        messages: Sequence[BaseMessage],
        existing: SessionSummary | None,
        *,
        cfg: CompactionConfig,
        force: bool = False,
    ) -> int | None:
        start = existing.compacted_count if existing is not None else 0
        if start >= len(messages):
            return None
        active_slice = messages[start:]

        if force:
            keep_recent = min(cfg.keep_recent_messages, 2)
            raw_cut = len(messages) - keep_recent
            safe_cut = find_safe_cut_index(messages, raw_cut)
            return safe_cut if safe_cut > start else None

        should_compact = len(active_slice) >= cfg.trigger_messages
        if not should_compact and len(active_slice) > cfg.keep_recent_messages:
            active_chars = 0
            active_tokens = 0
            for m in active_slice:
                text = extract_text(m.content)
                active_chars += len(text)
                active_tokens += estimate_tokens(text)
                if active_chars >= cfg.trigger_chars or active_tokens >= cfg.trigger_tokens:
                    should_compact = True
                    break
        if not should_compact:
            return None

        raw_cut = len(messages) - cfg.keep_recent_messages
        safe_cut = find_safe_cut_index(messages, raw_cut)
        if safe_cut <= start:
            return None
        return safe_cut

    async def compact(
        self,
        messages: Sequence[BaseMessage],
        *,
        existing: SessionSummary | None,
        config: RunnableConfig,
        budget: ContextBudget | None = None,
        force: bool = False,
    ) -> SessionSummary | None:
        cfg = budget.compaction if budget is not None else self._config
        cut_index = self._should_compact(messages, existing, cfg=cfg, force=force)
        if cut_index is None:
            return None

        start = existing.compacted_count if existing is not None else 0
        newly_shadowed = _render_slice_for_summary(messages[start:cut_index])
        if not newly_shadowed:
            return None

        parts: list[str] = []
        if existing is not None:
            parts.append(f"Existing summary:\n{existing.text}")
        parts.append(f"New earlier turns to fold in:\n{newly_shadowed}")
        parts.append(f"Write an updated summary under {cfg.max_summary_chars} characters.")
        prompt_messages: list[BaseMessage] = [
            SystemMessage(content=_COMPACTION_SYSTEM_PROMPT),
            HumanMessage(content="\n\n".join(parts)),
        ]

        try:
            response = await self._llm.ainvoke(prompt_messages, config=with_nostream(config))
        except (OSError, RuntimeError, TimeoutError, ValueError, httpx.HTTPError) as exc:
            logger.warning("Session compaction skipped due to summarizer error: %s", exc)
            return None

        summary_text = extract_text(response.content).strip()
        if not summary_text:
            return None
        if len(summary_text) > cfg.max_summary_chars:
            summary_text = summary_text[: cfg.max_summary_chars - 1].rstrip() + "…"

        return SessionSummary(text=summary_text, compacted_count=cut_index)


__all__ = [
    "NullCompactor",
    "RollingSummaryCompactor",
    "find_safe_cut_index",
    "is_context_overflow_error",
]
