"""Built-in input validation and output integrity guardrails."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.orchestrator.contracts import CitationItem, DraftOutput, InputGuardViolation
from ai.shared.citations import sanitize_citation_markers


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


class DefaultInputGuard:
    """Reject oversized, empty, or over-length inbound message lists and strip null bytes."""

    def __init__(
        self,
        *,
        max_messages: int = 100,
        max_message_chars: int = 50_000,
    ) -> None:
        self._max_messages = max_messages
        self._max_message_chars = max_message_chars

    async def validate_messages(
        self,
        messages: Sequence[BaseMessage],
        config: RunnableConfig,
    ) -> list[BaseMessage]:
        del config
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
        del state, config
        seen: set[tuple[int | None, str, int | None, str]] = set()
        unique: list[CitationItem] = []
        for cite in draft.citations:
            if not cite.source_id.strip():
                continue
            key = (cite.index, cite.source_id, cite.page, cite.snippet)
            if key not in seen:
                seen.add(key)
                unique.append(cite)

        valid_indices = frozenset(
            cite.index if cite.index is not None else idx
            for idx, cite in enumerate(unique, start=1)
        )
        cleaned_text, _, _ = sanitize_citation_markers(
            draft.content,
            valid_indices=valid_indices,
        )
        return draft.model_copy(
            update={
                "content": cleaned_text,
                "citations": tuple(unique),
            }
        )


class GroundednessIntegrityGuard:
    """Zero-LLM verification guard recording groundedness & premature-termination signals (MAST FM-3.1/3.2)."""

    supports_live_streaming: bool = True

    async def validate(
        self,
        draft: DraftOutput,
        state: Any,
        config: RunnableConfig,
    ) -> DraftOutput:
        del config
        low_evidence = bool(draft.artifacts.get("low_evidence")) or (
            bool(draft.agent_outputs)
            and all(bool(out.artifacts.get("low_evidence")) for out in draft.agent_outputs)
        )
        todos = state.get("todos") if isinstance(state, dict) else ()
        incomplete_todos = sum(
            1 for item in (todos or ()) if getattr(item, "status", "") != "completed"
        )
        verification = {
            "grounded": (not low_evidence) and (bool(draft.citations) or not draft.agent_outputs),
            "low_evidence": low_evidence,
            "incomplete_todos": incomplete_todos,
        }
        return draft.model_copy(
            update={"artifacts": {**draft.artifacts, "verification": verification}}
        )
