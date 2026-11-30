"""Bounded context projection policy with model-free head/tail pruning for multi-turn scalability.

Preserves original persisted checkpoint messages untouched; only the projected view passed
to the LLM is pruned and bounded.
"""

from collections.abc import Sequence

from langchain_core.messages import BaseMessage

from ai.shared.workflow.spill import prune_head_tail


def _message_text_len(message: BaseMessage) -> int:
    content = message.content
    if isinstance(content, str):
        return len(content)
    return len(str(content))


def _prune_message(
    message: BaseMessage,
    *,
    threshold_chars: int,
    head_chars: int,
    tail_chars: int,
) -> BaseMessage:
    content = message.content
    text = content if isinstance(content, str) else str(content)
    if len(text) <= threshold_chars:
        return message
    pruned, omitted = prune_head_tail(
        text,
        threshold_chars=threshold_chars,
        head_chars=head_chars,
        tail_chars=tail_chars,
    )
    if omitted <= 0:
        return message
    return message.model_copy(update={"content": pruned})


class SlidingWindowContextPolicy:
    """Project newest messages within budgets, applying model-free head/tail pruning first."""

    def __init__(
        self,
        *,
        max_messages: int = 12,
        max_chars: int = 24_000,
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
        self._prune_threshold = prune_threshold_chars
        self._prune_head = prune_head_chars
        self._prune_tail = prune_tail_chars

    def select_messages(self, messages: Sequence[BaseMessage]) -> list[BaseMessage]:
        if not messages:
            return []

        selected: list[BaseMessage] = []
        total_chars = 0

        for idx, raw_msg in enumerate(reversed(messages)):
            if len(selected) >= self._max_messages:
                break
            msg = _prune_message(
                raw_msg,
                threshold_chars=self._prune_threshold,
                head_chars=self._prune_head,
                tail_chars=self._prune_tail,
            )
            msg_len = _message_text_len(msg)
            if idx == 0:
                if msg_len > self._max_chars:
                    head = max(64, int(self._max_chars * 0.7))
                    tail = max(32, self._max_chars - head - 80)
                    msg = _prune_message(
                        msg,
                        threshold_chars=self._max_chars,
                        head_chars=head,
                        tail_chars=tail,
                    )
                selected.append(msg)
                total_chars += _message_text_len(msg)
                continue
            if total_chars + msg_len > self._max_chars:
                break
            selected.append(msg)
            total_chars += msg_len

        selected.reverse()
        return selected
