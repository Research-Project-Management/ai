"""Shared contracts and atomic scripts for token-budget adapters."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.run_control import RunUsage

_RESERVE_LUA = """
local token_key = KEYS[1]
local cost_key = KEYS[2]
local reserved_token_key = KEYS[3]
local reserved_cost_key = KEYS[4]
local reservations_key = KEYS[5]
local tokens = tonumber(ARGV[1])
local cost_micros = tonumber(ARGV[2])
local max_tokens = tonumber(ARGV[3])
local max_cost_micros = tonumber(ARGV[4])
local enabled = tonumber(ARGV[5])
local reservation_id = ARGV[6]
local ttl = tonumber(ARGV[7])
local used_tokens = tonumber(redis.call('GET', token_key) or '0')
local used_cost = tonumber(redis.call('GET', cost_key) or '0')
local reserved_tokens = tonumber(redis.call('GET', reserved_token_key) or '0')
local reserved_cost = tonumber(redis.call('GET', reserved_cost_key) or '0')
if enabled == 1 and (used_tokens + reserved_tokens + tokens > max_tokens or
    (max_cost_micros >= 0 and used_cost + reserved_cost + cost_micros > max_cost_micros)) then
  return {0, used_tokens + reserved_tokens, used_cost + reserved_cost, reserved_tokens, reserved_cost}
end
redis.call('INCRBY', reserved_token_key, tokens)
redis.call('INCRBY', reserved_cost_key, cost_micros)
redis.call('HSET', reservations_key, reservation_id, tostring(tokens) .. ':' .. tostring(cost_micros))
redis.call('EXPIRE', reserved_token_key, ttl)
redis.call('EXPIRE', reserved_cost_key, ttl)
redis.call('EXPIRE', reservations_key, ttl)
return {1, used_tokens + reserved_tokens + tokens, used_cost + reserved_cost + cost_micros,
    reserved_tokens + tokens, reserved_cost + cost_micros}
"""

_SETTLE_LUA = """
local token_key = KEYS[1]
local cost_key = KEYS[2]
local reserved_token_key = KEYS[3]
local reserved_cost_key = KEYS[4]
local reservations_key = KEYS[5]
local actual_tokens = tonumber(ARGV[1])
local actual_cost = tonumber(ARGV[2])
local reservation_id = ARGV[3]
local ttl = tonumber(ARGV[4])
local raw = redis.call('HGET', reservations_key, reservation_id)
local settled = 0
if raw then
  settled = 1
  local sep = string.find(raw, ':')
  local reserved_tokens = tonumber(string.sub(raw, 1, sep - 1)) or 0
  local reserved_cost = tonumber(string.sub(raw, sep + 1)) or 0
  redis.call('HDEL', reservations_key, reservation_id)
  redis.call('DECRBY', reserved_token_key, reserved_tokens)
  redis.call('DECRBY', reserved_cost_key, reserved_cost)
end
if settled == 1 and actual_tokens > 0 then redis.call('INCRBY', token_key, actual_tokens) end
if settled == 1 and actual_cost > 0 then redis.call('INCRBY', cost_key, actual_cost) end
redis.call('EXPIRE', token_key, ttl)
redis.call('EXPIRE', cost_key, ttl)
redis.call('EXPIRE', reserved_token_key, ttl)
redis.call('EXPIRE', reserved_cost_key, ttl)
redis.call('EXPIRE', reservations_key, ttl)
local used_tokens = tonumber(redis.call('GET', token_key) or '0')
local used_cost = tonumber(redis.call('GET', cost_key) or '0')
local reserved_tokens = tonumber(redis.call('GET', reserved_token_key) or '0')
local reserved_cost = tonumber(redis.call('GET', reserved_cost_key) or '0')
return {used_tokens + reserved_tokens, used_cost + reserved_cost, reserved_tokens, reserved_cost}
"""


class TokenQuotaStatus(BaseModel):
    """Immutable token budget and estimated USD spend snapshot for one scope."""

    model_config = ConfigDict(frozen=True)

    allowed: bool
    used_tokens: int = Field(ge=0)
    limit_tokens: int = Field(ge=0)
    remaining_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0.0)
    max_cost_usd: float | None = Field(default=None, ge=0.0)
    remaining_cost_usd: float | None = Field(default=None, ge=0.0)
    reserved_tokens: int = Field(default=0, ge=0)
    reserved_cost_usd: float = Field(default=0.0, ge=0.0)
    reset_after_seconds: int = Field(default=60, ge=0)


class TokenReservation(BaseModel):
    """Atomic admission reservation settled with actual usage after a run."""

    model_config = ConfigDict(frozen=True)

    reservation_id: str = Field(..., min_length=1)
    reserved_tokens: int = Field(..., ge=0)
    reserved_cost_usd: float = Field(default=0.0, ge=0.0)


@runtime_checkable
class TokenBudget(Protocol):
    """Port defining async token quota checks and consumption accounting."""

    async def check(self, scope: str) -> TokenQuotaStatus: ...

    async def reserve(
        self, scope: str, estimated_usage: RunUsage
    ) -> tuple[TokenReservation | None, TokenQuotaStatus]: ...

    async def settle(
        self, scope: str, reservation: TokenReservation, usage: RunUsage
    ) -> TokenQuotaStatus: ...

    async def record(self, scope: str, usage: RunUsage) -> TokenQuotaStatus: ...

    async def snapshot(self) -> dict[str, object]: ...


def compute_usage_cost(
    usage: RunUsage,
    cost_in_per_1k: float,
    cost_out_per_1k: float,
) -> tuple[int, float]:
    """Compute effective total tokens and estimated USD cost for one usage sample."""
    tokens = max(usage.total_tokens, usage.input_tokens + usage.output_tokens)
    cost_usd = (usage.input_tokens / 1000.0) * cost_in_per_1k + (
        usage.output_tokens / 1000.0
    ) * cost_out_per_1k
    return tokens, cost_usd


__all__ = [
    "TokenBudget",
    "TokenQuotaStatus",
    "TokenReservation",
    "_RESERVE_LUA",
    "_SETTLE_LUA",
    "compute_usage_cost",
]
