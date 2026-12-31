"""Bounded context projection policy with head/tail pruning and dynamic per-request budget."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage

from ai.shared.contracts.history.session import ContextBudget, SessionSummary, estimate_tokens
from ai.shared.contracts.text import prune_head_tail
from ai.shared.llm.catalog import resolve_context_window
from ai.shared.llm.output import extract_text
from ai.shared.llm.override import get_llm_override


def resolve_turn_budget(
    state: Mapping[str, Any],
    *,
    override_model_id: str | None = None,
) -> ContextBudget | None:
    """Resolve a per-request `ContextBudget` from active BYOK/model override or explicit `model_id`."""
    if override_model_id is not None:
        model_id = override_model_id.strip()
    else:
        override = get_llm_override()
        model_id = (override.model or "").strip() if override is not None else ""
    if not model_id:
        model_id = str(state.get("model_id") or "").strip()
    if not model_id:
        return None
    return ContextBudget.for_context_window(resolve_context_window(model_id))


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return extract_text(content) or str(content)


def _prune_message(
    message: BaseMessage,
    *,
    threshold_chars: int,
    head_chars: int,
    tail_chars: int,
) -> BaseMessage:
    content = message.content
    if isinstance(content, list):
        changed = False
        new_blocks: list[object] = []
        for block in content:
            if isinstance(block, str) and len(block) > threshold_chars:
                pruned, omitted = prune_head_tail(
                    block,
                    threshold_chars=threshold_chars,
                    head_chars=head_chars,
                    tail_chars=tail_chars,
                )
                if omitted > 0:
                    new_blocks.append(pruned)
                    changed = True
                    continue
            elif (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
                and len(block["text"]) > threshold_chars
            ):
                pruned, omitted = prune_head_tail(
                    block["text"],
                    threshold_chars=threshold_chars,
                    head_chars=head_chars,
                    tail_chars=tail_chars,
                )
                if omitted > 0:
                    new_blocks.append({**block, "text": pruned})
                    changed = True
                    continue
            new_blocks.append(block)
        return message.model_copy(update={"content": new_blocks}) if changed else message
    if not isinstance(content, str):
        return message
    if len(content) <= threshold_chars:
        return message
    pruned, omitted = prune_head_tail(
        content,
        threshold_chars=threshold_chars,
        head_chars=head_chars,
        tail_chars=tail_chars,
    )
    if omitted <= 0:
        return message
    return message.model_copy(update={"content": pruned})


class SlidingWindowContextPolicy:
    """Project newest messages within message, char, and token budgets."""

    def __init__(
        self,
        *,
        max_messages: int = 12,
        max_chars: int = 24_000,
        max_tokens: int | None = None,
        prune_threshold_chars: int = 8_192,
        prune_head_chars: int = 4_096,
        prune_tail_chars: int = 1_024,
    ) -> None:
        if max_messages < 1:
            raise ValueError("max_messages must be >= 1")
        if max_chars < 200:
            raise ValueError("max_chars must be >= 200")
        self._max_messages = max_messages
        self._max_chars = max_chars
        self._max_tokens = max_tokens
        self._prune_threshold = prune_threshold_chars
        self._prune_head = prune_head_chars
        self._prune_tail = prune_tail_chars

    @classmethod
    def from_budget(cls, budget: ContextBudget) -> SlidingWindowContextPolicy:
        """Build a context policy derived from a unified `ContextBudget`."""
        return cls(
            max_messages=budget.max_history_messages,
            max_chars=budget.max_history_chars,
            max_tokens=budget.max_history_tokens,
            prune_threshold_chars=budget.spill_threshold_chars,
            prune_head_chars=budget.spill_head_chars,
            prune_tail_chars=budget.spill_tail_chars,
        )

    def select_messages(
        self,
        messages: Sequence[BaseMessage],
        *,
        summary: SessionSummary | None = None,
        budget: ContextBudget | None = None,
    ) -> list[BaseMessage]:
        if not messages:
            return []

        max_messages = budget.max_history_messages if budget is not None else self._max_messages
        max_chars = budget.max_history_chars if budget is not None else self._max_chars
        max_tokens = budget.max_history_tokens if budget is not None else self._max_tokens
        prune_threshold = (
            budget.spill_threshold_chars if budget is not None else self._prune_threshold
        )
        prune_head = budget.spill_head_chars if budget is not None else self._prune_head
        prune_tail = budget.spill_tail_chars if budget is not None else self._prune_tail

        has_valid_summary = (
            summary is not None
            and 0 < summary.compacted_count < len(messages)
            and bool(summary.text.strip())
        )
        active_messages = (
            messages[summary.compacted_count :]
            if has_valid_summary and summary is not None
            else messages
        )

        selected: list[BaseMessage] = []
        total_chars = 0
        total_tokens = 0

        for idx, raw_msg in enumerate(reversed(active_messages)):
            if len(selected) >= max_messages:
                break
            msg = _prune_message(
                raw_msg,
                threshold_chars=prune_threshold,
                head_chars=prune_head,
                tail_chars=prune_tail,
            )
            text = _message_text(msg)
            msg_len = len(text)
            msg_tokens = estimate_tokens(text)
            if idx == 0:
                if msg_len > max_chars:
                    head = max(64, int(max_chars * 0.7))
                    tail = max(32, max_chars - head - 80)
                    msg = _prune_message(
                        msg,
                        threshold_chars=max_chars,
                        head_chars=head,
                        tail_chars=tail,
                    )
                    text = _message_text(msg)
                    msg_len = len(text)
                    msg_tokens = estimate_tokens(text)
                selected.append(msg)
                total_chars += msg_len
                total_tokens += msg_tokens
                continue
            if total_chars + msg_len > max_chars:
                break
            if max_tokens is not None and total_tokens + msg_tokens > max_tokens:
                break
            selected.append(msg)
            total_chars += msg_len
            total_tokens += msg_tokens

        selected.reverse()
        # Drop any leading orphaned ToolMessages whose parent AIMessage(tool_calls) was cut off.
        while len(selected) > 1 and isinstance(selected[0], ToolMessage):
            selected.pop(0)
        if has_valid_summary and summary is not None:
            summary_msg = SystemMessage(
                content=f"[Summary of earlier conversation turns]\n{summary.text}"
            )
            return [summary_msg, *selected]
        return selected


__all__ = ["SlidingWindowContextPolicy", "resolve_turn_budget"]
