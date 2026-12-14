"""Inbound message validation port."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig


class InputGuardViolation(ValueError):
    """Raised when inbound messages violate an input policy."""


class InputGuard(Protocol):
    """Validate or sanitize inbound messages before orchestration starts."""

    async def validate_messages(
        self,
        messages: Sequence[BaseMessage],
        config: RunnableConfig,
    ) -> list[BaseMessage]: ...


__all__ = ["InputGuard", "InputGuardViolation"]
