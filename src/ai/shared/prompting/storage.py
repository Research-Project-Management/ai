"""Durable prompt release state ports and Redis implementation."""

from __future__ import annotations

import json
from typing import Any, Protocol

from ai.shared.prompting.lifecycle import PromptFeedback, PromptReleaseManager


class PromptReleaseStore(Protocol):
    async def save(self, prompt_id: str, manager: PromptReleaseManager) -> None: ...

    async def load_feedback(self, prompt_id: str) -> tuple[PromptFeedback, ...]: ...


class RedisPromptReleaseStore:
    """Persist reviewed prompt feedback and release snapshots without auto-promoting versions."""

    def __init__(self, redis_client: Any, *, prefix: str = "ai:prompt") -> None:
        self._redis = redis_client
        self._prefix = prefix.rstrip(":")

    async def save(self, prompt_id: str, manager: PromptReleaseManager) -> None:
        payload = [item.__dict__ for item in manager.feedback() if item.prompt_id == prompt_id]
        await self._redis.set(
            f"{self._prefix}:feedback:{prompt_id}",
            json.dumps(payload, ensure_ascii=False),
        )

    async def load_feedback(self, prompt_id: str) -> tuple[PromptFeedback, ...]:
        raw = await self._redis.get(f"{self._prefix}:feedback:{prompt_id}")
        if raw is None:
            return ()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        rows = json.loads(str(raw))
        if not isinstance(rows, list):
            return ()
        return tuple(PromptFeedback(**row) for row in rows if isinstance(row, dict))


__all__ = ["PromptReleaseStore", "RedisPromptReleaseStore"]
