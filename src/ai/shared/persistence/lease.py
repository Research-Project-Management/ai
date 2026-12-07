"""Per-thread mutual-exclusion leases with automatic TTL heartbeat (in-memory and Redis)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

from ai.shared.contracts.run_control import (
    LeaseUnavailableError,
    ThreadBusyError,
    ThreadLease,
    ThreadLeaseStore,
)
from ai.shared.persistence.redis import await_redis

logger = logging.getLogger(__name__)

_RELEASE_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('del', KEYS[1]) "
    "else return 0 end"
)
_RENEW_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('expire', KEYS[1], ARGV[2]) "
    "else return 0 end"
)


class _LeaseHandle:
    """Idempotent async handle managing a lease and its optional renewal heartbeat task."""

    def __init__(
        self,
        release_fn: Callable[[], Awaitable[None]],
        *,
        renew_fn: Callable[[], Awaitable[bool]] | None = None,
        renew_interval_seconds: float | None = None,
    ) -> None:
        self._release_fn = release_fn
        self._released = False
        self._heartbeat: asyncio.Task[None] | None = None
        if (
            renew_fn is not None
            and renew_interval_seconds is not None
            and renew_interval_seconds > 0
        ):
            self._heartbeat = asyncio.create_task(
                self._run_heartbeat(renew_fn, renew_interval_seconds)
            )

    async def _run_heartbeat(
        self,
        renew_fn: Callable[[], Awaitable[bool]],
        interval_seconds: float,
    ) -> None:
        while not self._released:
            await asyncio.sleep(interval_seconds)
            if self._released:
                return
            try:
                still_owned = await renew_fn()
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning("Lease heartbeat renewal failed: %s", type(exc).__name__)
                continue
            if not still_owned:
                return

    async def release(self) -> None:
        if self._released:
            return
        self._released = True
        if self._heartbeat is not None:
            self._heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._heartbeat
            self._heartbeat = None
        await self._release_fn()

    async def __aenter__(self) -> ThreadLease:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        del exc_info
        await self.release()


class MemoryLeaseStore:
    """In-process per-thread lease store with token ownership, TTL expiry, and auto-renewal."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 120.0,
        renew_interval_seconds: float | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self._ttl_seconds = float(ttl_seconds)
        self._renew_interval = (
            float(renew_interval_seconds)
            if renew_interval_seconds is not None and renew_interval_seconds > 0
            else None
        )
        self._entries: dict[tuple[str, str], tuple[str, float]] = {}
        self._lock = asyncio.Lock()

    async def acquire(self, space_id: str, thread_id: str) -> ThreadLease:
        key = (space_id, thread_id)
        token = secrets.token_hex(12)
        now = time.monotonic()

        async with self._lock:
            existing = self._entries.get(key)
            if existing is not None and existing[1] > now:
                raise ThreadBusyError(f"Thread '{thread_id}' already has an active run")
            self._entries[key] = (token, now + self._ttl_seconds)

        async def _renew() -> bool:
            async with self._lock:
                current = self._entries.get(key)
                if current is not None and current[0] == token:
                    self._entries[key] = (token, time.monotonic() + self._ttl_seconds)
                    return True
                return False

        async def _release() -> None:
            async with self._lock:
                current = self._entries.get(key)
                if current is not None and current[0] == token:
                    self._entries.pop(key, None)

        return _LeaseHandle(
            _release,
            renew_fn=_renew,
            renew_interval_seconds=self._renew_interval,
        )


class RedisLeaseStore:
    """Distributed per-thread lease store using SET NX EX, Lua renewal, and compare-and-delete."""

    def __init__(
        self,
        redis_client: Redis,
        *,
        ttl_seconds: int = 120,
        key_prefix: str = "ai:lease",
        renew_interval_seconds: float | None = None,
        fail_open: bool = False,
    ) -> None:
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be >= 1")
        self._redis = redis_client
        self._ttl_seconds = ttl_seconds
        self._key_prefix = key_prefix
        self._fail_open = fail_open
        self._renew_interval = (
            float(renew_interval_seconds)
            if renew_interval_seconds is not None
            else max(1.0, self._ttl_seconds / 3.0)
        )

    def _key(self, space_id: str, thread_id: str) -> str:
        return f"{self._key_prefix}:{space_id}:{thread_id}"

    async def acquire(self, space_id: str, thread_id: str) -> ThreadLease:
        key = self._key(space_id, thread_id)
        token = secrets.token_hex(12)

        try:
            acquired = await await_redis(self._redis.set(key, token, nx=True, ex=self._ttl_seconds))
        except (RedisError, OSError, TimeoutError) as exc:
            if not self._fail_open:
                logger.error("Redis lease acquire failed (fail-closed): %s", type(exc).__name__)
                raise LeaseUnavailableError(
                    f"Thread lease store unavailable for '{thread_id}'"
                ) from exc
            logger.warning("Redis lease acquire failed (fail-open): %s", type(exc).__name__)

            async def _noop() -> None:
                return None

            return _LeaseHandle(_noop)

        if not acquired:
            raise ThreadBusyError(f"Thread '{thread_id}' already has an active run")

        async def _renew() -> bool:
            res = await await_redis(
                self._redis.eval(_RENEW_LUA, 1, key, token, str(self._ttl_seconds))
            )
            return bool(res)

        async def _release() -> None:
            try:
                await await_redis(self._redis.eval(_RELEASE_LUA, 1, key, token))
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning("Redis lease release failed: %s", type(exc).__name__)

        return _LeaseHandle(
            _release,
            renew_fn=_renew,
            renew_interval_seconds=self._renew_interval,
        )


def create_lease_store(
    redis_client: Redis | None,
    *,
    ttl_seconds: int = 120,
) -> ThreadLeaseStore:
    """Return a distributed Redis lease store when configured, else in-memory fallback."""
    renew_interval = max(1.0, ttl_seconds / 3.0)
    if redis_client is not None:
        return RedisLeaseStore(
            redis_client,
            ttl_seconds=ttl_seconds,
            renew_interval_seconds=renew_interval,
        )
    return MemoryLeaseStore(
        ttl_seconds=ttl_seconds,
        renew_interval_seconds=renew_interval,
    )
