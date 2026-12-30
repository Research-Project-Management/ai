"""Resumable per-thread event stream hub contracts (`StreamEnvelope`, `RunStreamHub`)."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

RunLifecycleStatus = Literal["running", "completed", "cancelled", "interrupted", "error"]


class StreamUnavailableError(RuntimeError):
    """Raised when the backing event stream store cannot initialize a run stream."""


class StreamCursorExpiredError(RuntimeError):
    """Raised when a reconnect cursor is older than the retained event log."""

    def __init__(self, *, requested_seq: int, oldest_seq: int) -> None:
        super().__init__(
            f"Stream cursor {requested_seq} expired; oldest retained sequence is {oldest_seq}."
        )
        self.requested_seq = requested_seq
        self.oldest_seq = oldest_seq


class StreamEnvelope(BaseModel):
    """Unified sequenced event envelope flowing from `ai/` through `backend/` to `frontend/`."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal["chat.stream.v1"] = "chat.stream.v1"
    seq: int = Field(..., ge=1)
    run_id: str = Field(..., min_length=1)
    type: str = Field(..., min_length=1)
    ts: int = Field(default_factory=lambda: int(time.time() * 1000))
    data: dict[str, Any] = Field(default_factory=dict)

    def to_sse(self) -> str:
        """Render as a W3C SSE frame carrying `id: <seq>` for `Last-Event-ID` resumption."""
        payload = {
            "schema_version": self.schema_version,
            **self.data,
            "seq": self.seq,
            "run_id": self.run_id,
            "ts": self.ts,
        }
        return (
            f"id: {self.seq}\n"
            f"event: {self.type}\n"
            f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        )


class RunStreamState(BaseModel):
    """Current lifecycle status and latest sequence cursor of a thread's active/recent run."""

    model_config = ConfigDict(frozen=True)

    run_id: str = Field(..., min_length=1)
    status: RunLifecycleStatus = "running"
    last_seq: int = Field(default=0, ge=0)
    oldest_seq: int = Field(default=0, ge=0)


@runtime_checkable
class RunStreamHub(Protocol):
    """Per-thread pub/sub + short-term replay log decoupled from HTTP connections."""

    async def start_run(self, space_id: str, chat_id: str, run_id: str) -> None:
        """Initialize a fresh sequenced stream for `(space_id, chat_id, run_id)`."""
        ...

    async def publish(
        self,
        space_id: str,
        chat_id: str,
        run_id: str,
        event_type: str,
        data: dict[str, Any],
    ) -> StreamEnvelope:
        """Append one event with a monotonic `seq` and wake waiting subscribers."""
        ...

    async def close(
        self,
        space_id: str,
        chat_id: str,
        run_id: str,
        *,
        status: RunLifecycleStatus = "completed",
    ) -> None:
        """Mark the run settled so all subscribers drain remaining events and exit cleanly."""
        ...

    async def status(self, space_id: str, chat_id: str) -> RunStreamState | None:
        """Return active or recently settled run status for `(space_id, chat_id)`, or None."""
        ...

    def subscribe(
        self,
        space_id: str,
        chat_id: str,
        *,
        after_seq: int = 0,
    ) -> AsyncIterator[StreamEnvelope]:
        """Yield buffered events with `seq > after_seq`, then live events until run closes."""
        ...

    async def get_request_run(
        self,
        space_id: str,
        chat_id: str,
        request_id: str,
    ) -> str | None:
        """Return the existing `run_id` bound to `request_id`, or None if unseen."""
        ...

    async def claim_request_run(
        self,
        space_id: str,
        chat_id: str,
        request_id: str,
        run_id: str,
    ) -> bool:
        """Atomically claim an unseen idempotency key for one run."""
        ...

    async def bind_request_run(
        self,
        space_id: str,
        chat_id: str,
        request_id: str,
        run_id: str,
    ) -> None:
        """Bind `request_id` to `run_id` for idempotent retry deduplication."""
        ...


__all__ = [
    "RunLifecycleStatus",
    "RunStreamHub",
    "RunStreamState",
    "StreamCursorExpiredError",
    "StreamEnvelope",
    "StreamUnavailableError",
]
