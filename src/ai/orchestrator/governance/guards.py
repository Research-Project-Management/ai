"""Built-in input validation and output integrity guardrails."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.harness.security.guardrails import detect_prompt_injection
from ai.harness.verification.contract import evaluate_groundedness_signals
from ai.harness.verification.provenance import apply_citation_provenance_gate
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.input import InputGuardViolation
from ai.shared.contracts.output import DraftOutput


def _strip_null_bytes(content: Any) -> tuple[Any, int]:
    if isinstance(content, str):
        cleaned = content.replace("\x00", "")
        return cleaned, len(cleaned)
    if isinstance(content, list):
        total = 0
        cleaned_blocks: list[Any] = []
        for block in content:
            if isinstance(block, str):
                piece = block.replace("\x00", "")
                total += len(piece)
                cleaned_blocks.append(piece)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                piece = block["text"].replace("\x00", "")
                total += len(piece)
                cleaned_blocks.append({**block, "text": piece})
            else:
                cleaned_blocks.append(block)
        return cleaned_blocks, total
    text = str(content).replace("\x00", "")
    return text, len(text)


def _is_non_blank_content(cleaned_content: Any) -> bool:
    if isinstance(cleaned_content, str):
        return bool(cleaned_content.strip())
    if isinstance(cleaned_content, list):
        for block in cleaned_content:
            if isinstance(block, str) and block.strip():
                return True
            if isinstance(block, dict):
                if "text" in block:
                    if isinstance(block["text"], str) and block["text"].strip():
                        return True
                elif block:
                    return True
        return False
    return bool(str(cleaned_content).strip())


def _extract_text(cleaned_content: Any) -> str:
    if isinstance(cleaned_content, str):
        return cleaned_content
    if isinstance(cleaned_content, list):
        parts: list[str] = []
        for block in cleaned_content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return str(cleaned_content)


class DefaultInputGuard:
    """Reject oversized, empty, or over-length inbound message lists and strip null bytes."""

    def __init__(
        self,
        *,
        max_messages: int = 100,
        max_message_chars: int = 50_000,
        block_prompt_injection: bool = True,
    ) -> None:
        self._max_messages = max_messages
        self._max_message_chars = max_message_chars
        self._block_prompt_injection = block_prompt_injection

    async def validate_messages(
        self,
        messages: Sequence[BaseMessage],
        config: RunnableConfig,
    ) -> list[BaseMessage]:
        profile = HarnessProfile.from_config(config)
        if not messages:
            raise InputGuardViolation("At least one message is required")
        if len(messages) > self._max_messages:
            raise InputGuardViolation(
                f"Too many messages: {len(messages)} exceeds limit of {self._max_messages}"
            )

        sanitized: list[BaseMessage] = []
        has_non_blank = False
        latest_user_non_blank: bool | None = None
        for msg in messages:
            cleaned_content, char_len = _strip_null_bytes(msg.content)
            if char_len > self._max_message_chars:
                raise InputGuardViolation(
                    f"Message length {char_len} exceeds limit of {self._max_message_chars}"
                )
            msg_non_blank = _is_non_blank_content(cleaned_content)
            if msg_non_blank:
                has_non_blank = True
            if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
                latest_user_non_blank = msg_non_blank
                if self._block_prompt_injection and profile.scope_airgap:
                    rules = detect_prompt_injection(_extract_text(cleaned_content))
                    if rules:
                        raise InputGuardViolation(
                            f"Prompt injection detected: {', '.join(rules)}"
                        )
            sanitized.append(msg.model_copy(update={"content": cleaned_content}))

        if not has_non_blank:
            raise InputGuardViolation("Messages contain no non-whitespace content")
        if latest_user_non_blank is False:
            raise InputGuardViolation("Latest user message must contain non-whitespace content")
        return sanitized


class CitationIntegrityGuard:
    """Output guardrail deduplicating citations and stripping phantom/out-of-bounds [[cite:N]] markers."""

    supports_live_streaming: bool = True

    async def validate(
        self,
        draft: DraftOutput,
        state: Any,
        config: RunnableConfig,
    ) -> DraftOutput:
        del state
        profile = HarnessProfile.from_config(config)
        sanitized, _ = apply_citation_provenance_gate(draft, enabled=profile.provenance_gate)
        return sanitized


class GroundednessIntegrityGuard:
    """Zero-LLM verification guard recording groundedness and incomplete-todo signals."""

    supports_live_streaming: bool = True

    async def validate(
        self,
        draft: DraftOutput,
        state: Any,
        config: RunnableConfig,
    ) -> DraftOutput:
        profile = HarnessProfile.from_config(config)
        if not profile.completion_verifier:
            return draft
        grounded, low_evidence, incomplete_todos = evaluate_groundedness_signals(draft, state)
        verification = {
            "grounded": grounded,
            "low_evidence": low_evidence,
            "incomplete_todos": incomplete_todos,
        }
        return draft.model_copy(
            update={"artifacts": {**draft.artifacts, "verification": verification}}
        )


__all__ = [
    "CitationIntegrityGuard",
    "DefaultInputGuard",
    "GroundednessIntegrityGuard",
]
