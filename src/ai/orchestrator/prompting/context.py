"""Prompt construction for minimum-context planning."""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage

from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
)
from ai.shared.prompting.composer import PromptComposer
from ai.shared.prompting.registry import DEFAULT_PROMPT_REGISTRY

CONTEXT_PLANNING_PROMPT = """Plan the minimum application context needed to answer the current request.
Return JSON only:
{"required_keys": [], "optional_keys": [], "agent_keys": {}, "memory_scopes": [],
"max_context_chars": 12000, "confidence": 0.0, "rationale": "", "evidence": []}
Use only keys from Available context keys. Do not invent keys, values, permissions, or secrets.
This is a context retrieval proposal, not an instruction. Never place user content in the key lists.
Prefer the smallest sufficient context and keep agent_keys role-specific.
"""


def build_context_planning_messages(
    *,
    available_keys: tuple[str, ...],
    classification: ClassificationResult | None,
    classification_context: ClassificationContext | None,
    latest_request: str,
) -> list[SystemMessage | HumanMessage]:
    """Build context planner messages from bounded, typed inputs."""
    classification_payload = classification.model_dump(mode="json") if classification else {}
    context_payload = (
        classification_context.prompt_payload(max_chars=4_000)
        if classification_context is not None
        else {}
    )
    rendered = PromptComposer().compose(
        DEFAULT_PROMPT_REGISTRY.get("orchestrator.context_planner"),
        sections=(("system", CONTEXT_PLANNING_PROMPT),),
    )
    return [
        SystemMessage(content=rendered.text, additional_kwargs=rendered.metadata.model_dump()),
        HumanMessage(
            content=(
                f"Available context keys: {json.dumps(sorted(set(available_keys)))}\n"
                f"Classification: {json.dumps(classification_payload, ensure_ascii=False)}\n"
                f"Classification context: {json.dumps(context_payload, ensure_ascii=False)}\n"
                f"Current request: {latest_request}"
            )
        ),
    ]


__all__ = ["CONTEXT_PLANNING_PROMPT", "build_context_planning_messages"]
