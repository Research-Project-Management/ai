"""Extraction of the current user request for deterministic routing."""

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import HumanMessage

from ai.shared.llm.output import extract_text


def latest_user_query(messages: Sequence[Any]) -> str:
    """Return the most recent non-empty user message as plain text."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            text = extract_text(message.content).strip()
        elif isinstance(message, Mapping) and message.get("role") == "user":
            text = extract_text(message.get("content", "")).strip()
        else:
            continue
        if text:
            return text
    return ""


__all__ = ["latest_user_query"]
