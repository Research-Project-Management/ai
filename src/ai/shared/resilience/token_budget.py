"""Per-space token budgets and cost accounting (in-memory and distributed Redis)."""

from __future__ import annotations

import logging
import math
import time
import uuid
from asyncio import Lock
from collections import OrderedDict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

from redis.asyncio import Redis
from redis.exceptions import RedisError

from ai.shared.contracts.run_control import RunUsage
from ai.shared.resilience.contracts import await_redis
from ai.shared.resilience.token_budget_contracts import (
    _RESERVE_LUA,
    _SETTLE_LUA,
    TokenBudget,
    TokenQuotaStatus,
    TokenReservation,
    compute_usage_cost,
)

logger = logging.getLogger(__name__)

_DEFAULT_MAX_IN_MEMORY_SCOPES = 1024
_MAX_REDIS_SNAPSHOT_SCOPES = 500
_DEFAULT_MAX_TOKENS_PER_WINDOW = 500_000
_DEFAULT_WINDOW_SECONDS = 86_400
_DEFAULT_COST_PER_1K_INPUT_USD = 0.0005
_DEFAULT_COST_PER_1K_OUTPUT_USD = 0.0015

@dataclass(frozen=True)
class _UsageEvent:
    timestamp: float
    total_tokens: int
    cost_usd: float


class InMemoryTokenBudget:
    """Sliding-window token quota and estimated cost per scope (single-process adapter)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_tokens_per_window: int = _DEFAULT_MAX_TOKENS_PER_WINDOW,
        window_seconds: int = _DEFAULT_WINDOW_SECONDS,
        cost_per_1k_input_usd: float = _DEFAULT_COST_PER_1K_INPUT_USD,
        cost_per_1k_output_usd: float = _DEFAULT_COST_PER_1K_OUTPUT_USD,
        max_cost_usd: float | None = None,
        max_scopes: int = _DEFAULT_MAX_IN_MEMORY_SCOPES,
    ) -> None:
        self._enabled = enabled
        self._max_tokens = max(0, max_tokens_per_window)
        self._window_seconds = max(1, window_seconds)
        self._cost_in_per_1k = max(0.0, cost_per_1k_input_usd)
        self._cost_out_per_1k = max(0.0, cost_per_1k_output_usd)
        self._max_cost_usd = max(0.0, max_cost_usd) if max_cost_usd is not None else None
        self._max_scopes = max(1, max_scopes)
        self._events: OrderedDict[str, deque[_UsageEvent]] = OrderedDict()
        self._reservations: OrderedDict[str, dict[str, TokenReservation]] = OrderedDict()
        self._lock = Lock()

    def _prune_bucket(self, bucket: deque[_UsageEvent], now: float) -> None:
        cutoff = now - self._window_seconds
        while bucket and bucket[0].timestamp <= cutoff:
            bucket.popleft()

    def _status(
        self,
        bucket: Iterable[_UsageEvent],
        reservations: Iterable[TokenReservation] = (),
        *,
        now: float | None = None,
    ) -> TokenQuotaStatus:
        events = list(bucket)
        used = sum(ev.total_tokens for ev in events)
        active_reservations = list(reservations)
        reserved_tokens = sum(item.reserved_tokens for item in active_reservations)
        reserved_cost = sum(item.reserved_cost_usd for item in active_reservations)
        total_tokens = used + reserved_tokens
        total_cost = sum(ev.cost_usd for ev in events) + reserved_cost
        if events and now is not None:
            reset_after = max(1, math.ceil(self._window_seconds - (now - events[0].timestamp)))
        else:
            reset_after = self._window_seconds
        return TokenQuotaStatus(
            allowed=(not self._enabled)
            or (
                total_tokens < self._max_tokens
                and (
                    self._max_cost_usd is None
                    or total_cost < self._max_cost_usd
                )
            ),
            used_tokens=total_tokens,
            limit_tokens=self._max_tokens,
            remaining_tokens=max(0, self._max_tokens - total_tokens),
            estimated_cost_usd=round(total_cost, 6),
            max_cost_usd=self._max_cost_usd,
            remaining_cost_usd=(
                round(max(0.0, self._max_cost_usd - total_cost), 6)
                if self._max_cost_usd is not None
                else None
            ),
            reserved_tokens=reserved_tokens,
            reserved_cost_usd=round(reserved_cost, 6),
            reset_after_seconds=reset_after,
        )

    def _prune_scope(self, clean_scope: str, now: float) -> tuple[deque[_UsageEvent], dict[str, TokenReservation]]:
        bucket = self._events.get(clean_scope)
        if bucket is None:
            bucket = deque()
        self._prune_bucket(bucket, now)
        reservations = self._reservations.get(clean_scope, {})
        if not bucket and not reservations:
            self._events.pop(clean_scope, None)
            self._reservations.pop(clean_scope, None)
        return bucket, reservations

    async def check(self, scope: str) -> TokenQuotaStatus:
        clean_scope = scope.strip() or "default"
        now = time.monotonic()
        async with self._lock:
            bucket, reservations = self._prune_scope(clean_scope, now)
            if bucket or reservations:
                self._events.move_to_end(clean_scope, last=True)
            return self._status(bucket, reservations.values(), now=now)

    async def reserve(
        self, scope: str, estimated_usage: RunUsage
    ) -> tuple[TokenReservation | None, TokenQuotaStatus]:
        clean_scope = scope.strip() or "default"
        now = time.monotonic()
        tokens, cost_usd = compute_usage_cost(
            estimated_usage, self._cost_in_per_1k, self._cost_out_per_1k
        )
        async with self._lock:
            bucket, reservations = self._prune_scope(clean_scope, now)
            current = self._status(bucket, reservations.values(), now=now)
            can_reserve = (
                not self._enabled
                or (
                    current.used_tokens + tokens <= self._max_tokens
                    and (
                        self._max_cost_usd is None
                        or current.estimated_cost_usd + cost_usd <= self._max_cost_usd
                    )
                )
            )
            if not can_reserve:
                return None, current.model_copy(update={"allowed": False})
            reservation = TokenReservation(
                reservation_id=uuid.uuid4().hex,
                reserved_tokens=tokens,
                reserved_cost_usd=cost_usd,
            )
            if clean_scope not in self._events and len(self._events) >= self._max_scopes:
                self._events.popitem(last=False)
            self._events[clean_scope] = bucket
            self._reservations[clean_scope] = {**reservations, reservation.reservation_id: reservation}
            self._events.move_to_end(clean_scope)
            return reservation, self._status(
                bucket,
                self._reservations[clean_scope].values(),
                now=now,
            )

    async def settle(
        self, scope: str, reservation: TokenReservation, usage: RunUsage
    ) -> TokenQuotaStatus:
        clean_scope = scope.strip() or "default"
        now = time.monotonic()
        tokens, cost_usd = compute_usage_cost(usage, self._cost_in_per_1k, self._cost_out_per_1k)
        async with self._lock:
            bucket, reservations = self._prune_scope(clean_scope, now)
            active = reservations.pop(reservation.reservation_id, None)
            if active is not None and (tokens > 0 or cost_usd > 0.0):
                bucket.append(_UsageEvent(timestamp=now, total_tokens=tokens, cost_usd=cost_usd))
            if reservations:
                self._reservations[clean_scope] = reservations
            else:
                self._reservations.pop(clean_scope, None)
            return self._status(bucket, reservations.values(), now=now)

    async def record(self, scope: str, usage: RunUsage) -> TokenQuotaStatus:
        clean_scope = scope.strip() or "default"
        now = time.monotonic()
        tokens, cost_usd = compute_usage_cost(usage, self._cost_in_per_1k, self._cost_out_per_1k)
        if tokens <= 0 and cost_usd <= 0.0:
            return await self.check(clean_scope)
        async with self._lock:
            bucket, reservations = self._prune_scope(clean_scope, now)
            if clean_scope not in self._events and len(self._events) >= self._max_scopes:
                self._events.popitem(last=False)
            self._events[clean_scope] = bucket
            self._events.move_to_end(clean_scope)
            bucket.append(_UsageEvent(timestamp=now, total_tokens=tokens, cost_usd=cost_usd))
            return self._status(bucket, reservations.values(), now=now)

    async def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        active_scopes = 0
        total_tokens = 0
        total_cost = 0.0
        async with self._lock:
            for scope in list(self._events):
                bucket, reservations = self._prune_scope(scope, now)
                if not bucket and not reservations:
                    continue
                active_scopes += 1
                total_tokens += sum(ev.total_tokens for ev in bucket) + sum(
                    item.reserved_tokens for item in reservations.values()
                )
                total_cost += sum(ev.cost_usd for ev in bucket) + sum(
                    item.reserved_cost_usd for item in reservations.values()
                )
        return {
            "active_scopes": active_scopes,
            "total_tokens": total_tokens,
            "total_estimated_cost_usd": round(total_cost, 6),
            "limit_tokens_per_window": self._max_tokens,
            "max_cost_usd_per_window": self._max_cost_usd,
        }


class RedisTokenBudget:
    """Fail-open distributed Redis adapter implementing `TokenBudget` across workers."""

    def __init__(
        self,
        redis: Redis,
        *,
        enabled: bool = True,
        max_tokens_per_window: int = _DEFAULT_MAX_TOKENS_PER_WINDOW,
        window_seconds: int = _DEFAULT_WINDOW_SECONDS,
        cost_per_1k_input_usd: float = _DEFAULT_COST_PER_1K_INPUT_USD,
        cost_per_1k_output_usd: float = _DEFAULT_COST_PER_1K_OUTPUT_USD,
        max_cost_usd: float | None = None,
        key_prefix: str = "flux:budget:",
    ) -> None:
        self._redis = redis
        self._enabled = enabled
        self._max_tokens = max(0, max_tokens_per_window)
        self._window_seconds = max(1, window_seconds)
        self._cost_in_per_1k = max(0.0, cost_per_1k_input_usd)
        self._cost_out_per_1k = max(0.0, cost_per_1k_output_usd)
        self._max_cost_usd = max(0.0, max_cost_usd) if max_cost_usd is not None else None
        self._prefix = key_prefix
        self._scopes_z_key = f"{self._prefix}scopes_z"

    def _tokens_key(self, scope: str) -> str:
        return f"{self._prefix}tokens:{scope}"

    def _cost_key(self, scope: str) -> str:
        return f"{self._prefix}cost:{scope}"

    def _reserved_tokens_key(self, scope: str) -> str:
        return f"{self._prefix}reserved_tokens:{scope}"

    def _reserved_cost_key(self, scope: str) -> str:
        return f"{self._prefix}reserved_cost:{scope}"

    def _reservations_key(self, scope: str) -> str:
        return f"{self._prefix}reservations:{scope}"

    def _status(
        self,
        used_tokens: int,
        cost_micros: int,
        reserved_tokens: int = 0,
        reserved_cost_micros: int = 0,
    ) -> TokenQuotaStatus:
        remaining = max(0, self._max_tokens - used_tokens)
        estimated_cost = cost_micros / 1_000_000.0
        reserved_cost = reserved_cost_micros / 1_000_000.0
        return TokenQuotaStatus(
            allowed=(not self._enabled)
            or (
                used_tokens < self._max_tokens
                and (self._max_cost_usd is None or estimated_cost < self._max_cost_usd)
            ),
            used_tokens=used_tokens,
            limit_tokens=self._max_tokens,
            remaining_tokens=remaining,
            estimated_cost_usd=round(estimated_cost, 6),
            max_cost_usd=self._max_cost_usd,
            remaining_cost_usd=(
                round(max(0.0, self._max_cost_usd - estimated_cost), 6)
                if self._max_cost_usd is not None
                else None
            ),
            reserved_tokens=reserved_tokens,
            reserved_cost_usd=round(reserved_cost, 6),
            reset_after_seconds=self._window_seconds,
        )

    def _fail_open_status(self) -> TokenQuotaStatus:
        return TokenQuotaStatus(
            allowed=True,
            used_tokens=0,
            limit_tokens=self._max_tokens,
            remaining_tokens=self._max_tokens,
            estimated_cost_usd=0.0,
            max_cost_usd=self._max_cost_usd,
            remaining_cost_usd=self._max_cost_usd,
            reset_after_seconds=self._window_seconds,
        )

    async def check(self, scope: str) -> TokenQuotaStatus:
        clean_scope = scope.strip() or "default"
        try:
            tok_key = self._tokens_key(clean_scope)
            cost_key = self._cost_key(clean_scope)
            reserved_tok_key = self._reserved_tokens_key(clean_scope)
            reserved_cost_key = self._reserved_cost_key(clean_scope)
            async with self._redis.pipeline(transaction=False) as pipe:
                pipe.get(tok_key)
                pipe.get(cost_key)
                pipe.get(reserved_tok_key)
                pipe.get(reserved_cost_key)
                raw_tok, raw_cost, raw_reserved_tok, raw_reserved_cost = await await_redis(
                    pipe.execute()
                )
            used = int(raw_tok) if raw_tok is not None else 0
            cost_micros = int(raw_cost) if raw_cost is not None else 0
            reserved_tokens = int(raw_reserved_tok) if raw_reserved_tok is not None else 0
            reserved_cost = int(raw_reserved_cost) if raw_reserved_cost is not None else 0
            return self._status(
                used + reserved_tokens,
                cost_micros + reserved_cost,
                reserved_tokens,
                reserved_cost,
            )
        except (RedisError, OSError, TimeoutError, ValueError) as exc:
            logger.warning("RedisTokenBudget.check failed (fail-open) for %s: %s", clean_scope, exc)
            return self._fail_open_status()

    async def reserve(
        self, scope: str, estimated_usage: RunUsage
    ) -> tuple[TokenReservation | None, TokenQuotaStatus]:
        clean_scope = scope.strip() or "default"
        tokens, cost_usd = compute_usage_cost(
            estimated_usage, self._cost_in_per_1k, self._cost_out_per_1k
        )
        cost_micros = max(0, round(cost_usd * 1_000_000))
        eval_fn = getattr(self._redis, "eval", None)
        if not callable(eval_fn):
            # Minimal adapters used in tests may not expose EVAL. Production Redis
            # always uses the atomic Lua path; this fallback keeps the port usable.
            status = await self.check(clean_scope)
            if not status.allowed:
                return None, status
            reservation = TokenReservation(
                reservation_id=uuid.uuid4().hex,
                reserved_tokens=tokens,
                reserved_cost_usd=cost_usd,
            )
            return reservation, status.model_copy(
                update={
                    "used_tokens": status.used_tokens + tokens,
                    "remaining_tokens": max(0, status.remaining_tokens - tokens),
                    "reserved_tokens": tokens,
                    "reserved_cost_usd": round(cost_usd, 6),
                }
            )
        try:
            reservation = TokenReservation(
                reservation_id=uuid.uuid4().hex,
                reserved_tokens=tokens,
                reserved_cost_usd=cost_usd,
            )
            max_cost_micros = (
                -1 if self._max_cost_usd is None else round(self._max_cost_usd * 1_000_000)
            )
            raw = await await_redis(
                eval_fn(
                    _RESERVE_LUA,
                    5,
                    self._tokens_key(clean_scope),
                    self._cost_key(clean_scope),
                    self._reserved_tokens_key(clean_scope),
                    self._reserved_cost_key(clean_scope),
                    self._reservations_key(clean_scope),
                    tokens,
                    cost_micros,
                    self._max_tokens,
                    max_cost_micros,
                    int(self._enabled),
                    reservation.reservation_id,
                    self._window_seconds,
                )
            )
            if not isinstance(raw, (list, tuple)) or len(raw) < 5:
                raise ValueError(f"Unexpected Redis reserve Lua response: {raw!r}")
            allowed = int(raw[0]) == 1
            status = self._status(int(raw[1]), int(raw[2]), int(raw[3]), int(raw[4]))
            return (reservation if allowed else None), status.model_copy(update={"allowed": allowed})
        except (RedisError, OSError, TimeoutError, ValueError) as exc:
            logger.warning("RedisTokenBudget.reserve failed (fail-open) for %s: %s", clean_scope, exc)
            return None, self._fail_open_status()

    async def settle(
        self, scope: str, reservation: TokenReservation, usage: RunUsage
    ) -> TokenQuotaStatus:
        clean_scope = scope.strip() or "default"
        tokens, cost_usd = compute_usage_cost(usage, self._cost_in_per_1k, self._cost_out_per_1k)
        cost_micros = max(0, round(cost_usd * 1_000_000))
        eval_fn = getattr(self._redis, "eval", None)
        if not callable(eval_fn):
            return await self.record(clean_scope, usage)
        try:
            raw = await await_redis(
                eval_fn(
                    _SETTLE_LUA,
                    5,
                    self._tokens_key(clean_scope),
                    self._cost_key(clean_scope),
                    self._reserved_tokens_key(clean_scope),
                    self._reserved_cost_key(clean_scope),
                    self._reservations_key(clean_scope),
                    tokens,
                    cost_micros,
                    reservation.reservation_id,
                    self._window_seconds,
                )
            )
            if not isinstance(raw, (list, tuple)) or len(raw) < 4:
                raise ValueError(f"Unexpected Redis settle Lua response: {raw!r}")
            return self._status(int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
        except (RedisError, OSError, TimeoutError, ValueError) as exc:
            logger.warning("RedisTokenBudget.settle failed (fail-open) for %s: %s", clean_scope, exc)
            return self._fail_open_status()

    async def record(self, scope: str, usage: RunUsage) -> TokenQuotaStatus:
        clean_scope = scope.strip() or "default"
        tokens, cost_usd = compute_usage_cost(usage, self._cost_in_per_1k, self._cost_out_per_1k)
        cost_micros = max(0, round(cost_usd * 1_000_000))
        if tokens <= 0 and cost_micros <= 0:
            return await self.check(clean_scope)

        try:
            tok_key = self._tokens_key(clean_scope)
            cost_key = self._cost_key(clean_scope)
            expires_at = time.time() + self._window_seconds
            async with self._redis.pipeline(transaction=False) as pipe:
                pipe.incrby(tok_key, tokens)
                pipe.expire(tok_key, self._window_seconds, nx=True)
                pipe.incrby(cost_key, cost_micros)
                pipe.expire(cost_key, self._window_seconds, nx=True)
                pipe.zadd(self._scopes_z_key, {clean_scope: expires_at})
                pipe.expire(self._scopes_z_key, self._window_seconds)
                results = await await_redis(pipe.execute())
            used = int(results[0])
            total_micros = int(results[2])
            return self._status(used, total_micros)
        except (RedisError, OSError, TimeoutError, ValueError) as exc:
            logger.warning(
                "RedisTokenBudget.record failed (fail-open) for %s: %s",
                clean_scope,
                exc,
            )
            return self._fail_open_status()

    async def snapshot(self) -> dict[str, Any]:
        try:
            now = time.time()
            async with self._redis.pipeline(transaction=False) as pipe:
                pipe.zremrangebyscore(self._scopes_z_key, "-inf", now)
                pipe.zrange(self._scopes_z_key, 0, _MAX_REDIS_SNAPSHOT_SCOPES - 1)
                batch_meta = await await_redis(pipe.execute())
            members = batch_meta[1] or []
            sorted_scopes = sorted(
                m.decode("utf-8", errors="replace") if isinstance(m, bytes) else str(m)
                for m in members
            )
            expired: list[str] = []
            active_scopes = 0
            total_tokens = 0
            total_micros = 0
            if sorted_scopes:
                async with self._redis.pipeline(transaction=False) as pipe:
                    for raw_scope in sorted_scopes:
                        pipe.get(self._tokens_key(raw_scope))
                        pipe.get(self._cost_key(raw_scope))
                    raw_values = await await_redis(pipe.execute())
                for idx, raw_scope in enumerate(sorted_scopes):
                    raw_tok = raw_values[idx * 2]
                    raw_cost = raw_values[idx * 2 + 1]
                    if raw_tok is None:
                        expired.append(raw_scope)
                        continue
                    active_scopes += 1
                    total_tokens += int(raw_tok)
                    total_micros += int(raw_cost) if raw_cost is not None else 0
            if expired:
                await await_redis(self._redis.zrem(self._scopes_z_key, *expired))
            return {
                "active_scopes": active_scopes,
                "total_tokens": total_tokens,
                "total_estimated_cost_usd": round(total_micros / 1_000_000.0, 6),
                "limit_tokens_per_window": self._max_tokens,
                "max_cost_usd_per_window": self._max_cost_usd,
            }
        except (RedisError, OSError, TimeoutError, ValueError) as exc:
            logger.warning("RedisTokenBudget.snapshot failed (fail-open): %s", exc)
            return {
                "active_scopes": 0,
                "total_tokens": 0,
                "total_estimated_cost_usd": 0.0,
                "limit_tokens_per_window": self._max_tokens,
                "max_cost_usd_per_window": self._max_cost_usd,
            }


class TokenBudgetConfigLike(Protocol):
    """Structural configuration contract shared by regular and BYOK budgets."""

    enabled: bool
    max_tokens_per_window: int
    window_seconds: int
    max_cost_usd: float | None


def create_token_budget(
    redis: Redis | None,
    *,
    config: TokenBudgetConfigLike | None = None,
    max_tokens: int | None = None,
    window_seconds: int | None = None,
) -> TokenBudget:
    """Factory creating `RedisTokenBudget` when Redis is configured, else `InMemoryTokenBudget`."""
    effective_max = (
        max_tokens
        if max_tokens is not None
        else (
            config.max_tokens_per_window if config is not None else _DEFAULT_MAX_TOKENS_PER_WINDOW
        )
    )
    effective_window = (
        window_seconds
        if window_seconds is not None
        else (config.window_seconds if config is not None else _DEFAULT_WINDOW_SECONDS)
    )
    effective_cost = config.max_cost_usd if config is not None else None
    enabled = config.enabled if config is not None else True
    if redis is not None:
        return RedisTokenBudget(
            redis,
            enabled=enabled,
            max_tokens_per_window=effective_max,
            window_seconds=effective_window,
            max_cost_usd=effective_cost,
        )
    return InMemoryTokenBudget(
        enabled=enabled,
        max_tokens_per_window=effective_max,
        window_seconds=effective_window,
        max_cost_usd=effective_cost,
    )


__all__ = [
    "InMemoryTokenBudget",
    "RedisTokenBudget",
    "TokenBudget",
    "TokenBudgetConfigLike",
    "TokenQuotaStatus",
    "create_token_budget",
]
