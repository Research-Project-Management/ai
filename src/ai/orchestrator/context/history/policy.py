"""Deterministic policies for deciding safe conversation-history cuts."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from ai.shared.contracts.history.session import CompactionConfig, SessionSummary, estimate_tokens
from ai.shared.llm.output import extract_text


def safe_cut_index(messages: Sequence[BaseMessage], target: int) -> int:
    """Return a cut that never separates an assistant tool call from its results."""
    index = max(0, min(target, len(messages)))
    while index > 0 and index < len(messages) and isinstance(messages[index], ToolMessage):
        index -= 1
    while (
        index > 0
        and isinstance(messages[index - 1], AIMessage)
        and getattr(messages[index - 1], "tool_calls", None)
    ):
        index -= 1
    return index


def choose_cut_index(
    messages: Sequence[BaseMessage],
    existing: SessionSummary | None,
    *,
    config: CompactionConfig,
    force: bool = False,
) -> int | None:
    """Choose the oldest safe cut in O(n) time and O(1) extra space."""
    start = existing.compacted_count if existing is not None else 0
    if start >= len(messages):
        return None
    active = messages[start:]
    if force:
        cut = safe_cut_index(messages, len(messages) - min(config.keep_recent_messages, 2))
        return cut if cut > start else None

    triggered = len(active) >= config.trigger_messages
    if not triggered and len(active) > config.keep_recent_messages:
        chars = 0
        tokens = 0
        for message in active:
            text = extract_text(message.content)
            chars += len(text)
            tokens += estimate_tokens(text)
            if chars >= config.trigger_chars or tokens >= config.trigger_tokens:
                triggered = True
                break
    if not triggered:
        return None

    cut = safe_cut_index(messages, len(messages) - config.keep_recent_messages)
    return cut if cut > start else None


__all__ = ["choose_cut_index", "safe_cut_index"]
