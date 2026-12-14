"""Message construction for context compaction and summarization."""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from ai.shared.prompting.composer import PromptComposer
from ai.shared.prompting.primitives import CLEAN_TYPOGRAPHY_RULE
from ai.shared.prompting.registry import DEFAULT_PROMPT_REGISTRY

COMPACTION_SYSTEM_PROMPT = (
    "Condense earlier conversation into a concise, factual working summary for future turns.\n"
    "Rules:\n"
    "1. Preserve user goals, constraints, decisions, file/document/citation/entity IDs, and open questions.\n"
    f"2. Rely strictly on the transcript and prior summary; never invent details. {CLEAN_TYPOGRAPHY_RULE}"
)


def build_compaction_messages(
    *,
    existing_summary: str | None,
    newly_shadowed: str,
    max_summary_chars: int,
) -> list[BaseMessage]:
    """Build the bounded context-summary messages."""
    parts: list[str] = []
    if existing_summary:
        parts.append(f"Existing summary:\n{existing_summary}")
    parts.append(f"New earlier turns to fold in:\n{newly_shadowed}")
    parts.append(f"Write an updated summary under {max_summary_chars} characters.")
    rendered = PromptComposer().compose(
        DEFAULT_PROMPT_REGISTRY.get("orchestrator.context_compaction"),
        sections=(("system", COMPACTION_SYSTEM_PROMPT),),
    )
    return [
        SystemMessage(content=rendered.text, additional_kwargs=rendered.metadata.model_dump()),
        HumanMessage(content="\n\n".join(parts)),
    ]


__all__ = ["COMPACTION_SYSTEM_PROMPT", "build_compaction_messages"]
