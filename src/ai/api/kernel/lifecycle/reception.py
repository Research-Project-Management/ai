"""Build the canonical input envelope at the API-to-AI seam."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, cast
from uuid import uuid4

from langchain_core.messages import BaseMessage

from ai.api.kernel.schemas import ChatRequest, ResumeRequest
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope
from ai.shared.contracts.space_identity import SpaceContext


def _message_content(message: BaseMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


def build_input_envelope(
    payload: ChatRequest | ResumeRequest,
    space: SpaceContext,
    messages: list[BaseMessage],
    *,
    channel: Literal["chat", "chat_sync", "resume"],
) -> InputEnvelope:
    """Preserve raw API messages while exposing normalized messages downstream."""
    if isinstance(payload, ChatRequest):
        raw_messages = tuple(
            EnvelopeMessage(
                role=cast(Literal["user", "assistant", "system"], message.role),
                content=message.content,
                sequence=index,
            )
            for index, message in enumerate(payload.messages)
        )
    else:
        raw_messages = tuple(
            EnvelopeMessage(
                role=cast(Literal["user", "assistant", "system"], message.type),
                content=_message_content(message),
                sequence=index,
            )
            for index, message in enumerate(messages)
        )
    normalized = tuple(
        EnvelopeMessage(
            role=cast(
                Literal["user", "assistant", "system"],
                message.type if message.type in {"user", "assistant", "system"} else "user",
            ),
            content=_message_content(message).strip(),
            sequence=index,
        )
        for index, message in enumerate(messages)
    )
    context = dict(payload.context)
    if isinstance(payload, ChatRequest):
        context.update(
            {
                "intent_hint": payload.intent_hint,
                "model_id": payload.model_id,
                "grounding_required": payload.grounding_required,
                "evidence_scope": payload.evidence_scope,
            }
        )
    else:
        context.update(
            {
                "grounding_required": payload.grounding_required,
                "evidence_scope": payload.evidence_scope,
            }
        )
    return InputEnvelope(
        request_id=uuid4().hex,
        trace_id=space.trace_id or uuid4().hex[:12],
        conversation_id=space.chat_id,
        received_at=datetime.now(UTC),
        channel=channel,
        stateless=isinstance(payload, ChatRequest) and payload.stateless,
        space=EnvelopeSpace(
            space_id=space.space_id,
            space_type=space.space_type,
            page_id=space.page_id,
            document_ids=space.document_ids or tuple(payload.document_ids),
        ),
        raw_messages=raw_messages,
        messages=normalized,
        request_context=context,
    )


__all__ = ["build_input_envelope"]
