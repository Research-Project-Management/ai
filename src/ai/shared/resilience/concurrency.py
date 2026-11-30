"""Bulkhead concurrency gate enforcing global and per-space active run limits."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Literal


class ConcurrencyLimitError(RuntimeError):
    """Raised when global or per-space active run capacity is saturated."""

    def __init__(
        self,
        *,
        scope: Literal["global", "space"],
        limit: int,
        active: int,
        retry_after_seconds: int = 2,
    ) -> None:
        self.scope = scope
        self.limit = limit
        self.active = active
        self.retry_after_seconds = max(1, retry_after_seconds)
        super().__init__(f"Concurrency limit reached for {scope} ({active}/{limit}).")


class ConcurrencyPermit:
    """Idempotent async handle releasing an acquired concurrency slot exactly once."""

    def __init__(self, release_fn: Callable[[], Awaitable[None]]) -> None:
        self._release_fn = release_fn
        self._released = False

    async def release(self) -> None:
        if self._released:
            return
        self._released = True
        await self._release_fn()

    async def __aenter__(self) -> ConcurrencyPermit:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        del exc_info
        await self.release()


class RunConcurrencyGate:
    """Atomic two-level bulkhead bounding simultaneous runs globally and per Flux space."""

    def __init__(
        self,
        *,
        max_global: int = 64,
        max_per_space: int = 16,
        retry_after_seconds: int = 2,
    ) -> None:
        if max_global < 1 or max_per_space < 1:
            raise ValueError("max_global and max_per_space must be >= 1")
        self._max_global = max_global
        self._max_per_space = min(max_per_space, max_global)
        self._retry_after_seconds = max(1, retry_after_seconds)
        self._lock = asyncio.Lock()
        self._active_global = 0
        self._active_by_space: dict[str, int] = {}

    @property
    def active_global(self) -> int:
        return self._active_global

    def active_for_space(self, space_id: str) -> int:
        return self._active_by_space.get(space_id, 0)

    async def acquire(self, space_id: str) -> ConcurrencyPermit:
        """Atomically reserve 1 global + 1 per-space slot, or raise `ConcurrencyLimitError`."""
        clean_space = space_id.strip() or "_default"
        async with self._lock:
            if self._active_global >= self._max_global:
                raise ConcurrencyLimitError(
                    scope="global",
                    limit=self._max_global,
                    active=self._active_global,
                    retry_after_seconds=self._retry_after_seconds,
                )
            space_active = self._active_by_space.get(clean_space, 0)
            if space_active >= self._max_per_space:
                raise ConcurrencyLimitError(
                    scope="space",
                    limit=self._max_per_space,
                    active=space_active,
                    retry_after_seconds=self._retry_after_seconds,
                )
            self._active_global += 1
            self._active_by_space[clean_space] = space_active + 1

        async def _release() -> None:
            async with self._lock:
                self._active_global = max(0, self._active_global - 1)
                remaining = self._active_by_space.get(clean_space, 0) - 1
                if remaining <= 0:
                    self._active_by_space.pop(clean_space, None)
                else:
                    self._active_by_space[clean_space] = remaining

        return ConcurrencyPermit(_release)
