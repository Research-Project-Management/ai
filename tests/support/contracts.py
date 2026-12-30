"""Builders for public HTTP payloads.

These builders keep required request fields such as ``space_type`` in one place.
Tests may override an explicit field, but should not hand-roll the base contract.
"""

from __future__ import annotations

from typing import Any, Literal

SpaceType = Literal["personal", "project"]


def chat_payload(
    content: str,
    *,
    space_id: str = "test-space",
    space_type: SpaceType = "personal",
    chat_id: str | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a valid ``ChatRequest`` payload with the required space contract."""
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": content}],
        "space_id": space_id,
        "space_type": space_type,
    }
    if chat_id is not None:
        payload["chat_id"] = chat_id
    payload.update(overrides)
    return payload


def resume_payload(
    decision: Any,
    *,
    space_id: str = "test-space",
    space_type: SpaceType = "personal",
    chat_id: str = "test-chat",
    **overrides: Any,
) -> dict[str, Any]:
    """Build a valid ``ResumeRequest`` payload with the required space contract."""
    payload: dict[str, Any] = {
        "decision": decision,
        "space_id": space_id,
        "space_type": space_type,
        "chat_id": chat_id,
    }
    payload.update(overrides)
    return payload
