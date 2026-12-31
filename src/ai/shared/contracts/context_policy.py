"""Conversation-context selection port for LLM-facing workflows."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from langchain_core.messages import BaseMessage

from ai.shared.contracts.history.session import ContextBudget, SessionSummary


class ContextWindowPolicy(Protocol):
    """Bound conversation history before it is sent to an LLM."""

    def select_messages(
        self,
        messages: Sequence[BaseMessage],
        *,
        summary: SessionSummary | None = None,
        budget: ContextBudget | None = None,
    ) -> list[BaseMessage]: ...


__all__ = ["ContextWindowPolicy"]
