"""Deterministic transcript rendering before the summary model is invoked."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from ai.shared.contracts.history.session import SessionSummary
from ai.shared.contracts.text import prune_head_tail
from ai.shared.llm.output import extract_text, parse_json_object


def _role(message: BaseMessage) -> str:
    if isinstance(message, HumanMessage):
        return "user"
    if isinstance(message, AIMessage):
        return "assistant"
    if isinstance(message, ToolMessage):
        return "tool"
    return "system"


def render_transcript(messages: Sequence[BaseMessage]) -> str:
    """Render messages into a bounded transcript for one summary request."""
    lines: list[str] = []
    for message in messages:
        text = extract_text(message.content).strip()
        if not text:
            continue
        pruned, _ = prune_head_tail(text, threshold_chars=2_400, head_chars=1_200, tail_chars=400)
        lines.append(f"{_role(message)}: {pruned}")
    return "\n".join(lines)


def parse_summary(
    response_text: str,
    *,
    compacted_count: int,
    max_chars: int,
) -> SessionSummary:
    """Parse the summarizer's JSON contract and bind the authoritative cut index."""
    payload = parse_json_object(response_text)
    if payload is None:
        raise ValueError("summary model returned no JSON object")
    summary = SessionSummary.model_validate({**payload, "compacted_count": compacted_count})
    if len(summary.text) > max_chars:
        raise ValueError("summary model exceeded the character budget")
    return summary


def render_summary(summary: SessionSummary) -> str:
    """Render all structured memory fields when rolling a summary forward."""
    return summary.model_dump_json(
        exclude={"compacted_count", "version"},
        exclude_none=True,
    )


__all__ = ["parse_summary", "render_summary", "render_transcript"]
