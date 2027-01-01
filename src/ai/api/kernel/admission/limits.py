"""Request quota and token-budget enforcement."""

from fastapi import HTTPException, status

from ai.shared.contracts.rate_limit import RateLimiter, RateLimitResult
from ai.shared.contracts.run_control import RunUsage
from ai.shared.resilience.token_budget import TokenBudget, TokenQuotaStatus, TokenReservation


def rate_limit_headers(result: RateLimitResult) -> dict[str, str]:
    return {
        "X-RateLimit-Limit": str(result.limit),
        "X-RateLimit-Remaining": str(result.remaining),
        "X-RateLimit-Reset": str(result.reset_after_seconds),
    }


def _raise_rate_limit_exceeded(
    space_id: str,
    result: RateLimitResult,
    *,
    scope: str,
    reason: str,
    user_id: str | None = None,
) -> None:
    retry_after = max(1, result.reset_after_seconds)
    message = (
        "Too many AI requests from your account. Please retry in a moment."
        if scope == "user"
        else "Space AI request rate limit reached. Please retry in a moment."
    )
    detail: dict[str, object] = {
        "error": "rate_limit_exceeded",
        "message": message,
        "scope": scope,
        "space_id": space_id,
        "limit": result.limit,
        "remaining": result.remaining,
        "reset_after_seconds": result.reset_after_seconds,
        "reason": reason,
    }
    if user_id is not None:
        detail["user_id"] = user_id
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=detail,
        headers={"Retry-After": str(retry_after), **rate_limit_headers(result)},
    )


async def admit_rate_limit(
    space_id: str,
    limiter: RateLimiter,
    *,
    user_id: str | None = None,
    user_limiter: RateLimiter | None = None,
) -> RateLimitResult:
    """Admit one request against user and space sliding-window quotas."""
    clean_user = (user_id or "").strip()
    if clean_user and user_limiter is not None:
        user_result = await user_limiter.check(f"{space_id}:{clean_user}")
        if not user_result.allowed:
            _raise_rate_limit_exceeded(
                space_id,
                user_result,
                scope="user",
                user_id=clean_user,
                reason="user_rate_limit_exceeded",
            )
    result = await limiter.check(space_id)
    if not result.allowed:
        _raise_rate_limit_exceeded(space_id, result, scope="space", reason=result.reason)
    return result


async def enforce_space_token_budget(
    space_id: str,
    budget: TokenBudget,
    *,
    scope_label: str = "Space",
) -> TokenQuotaStatus:
    """Enforce the token budget for a space."""
    quota = await budget.check(space_id)
    if not quota.allowed:
        retry_after = max(1, quota.reset_after_seconds)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": "token_budget_exceeded",
                "message": f"{scope_label} AI token quota exhausted for this window. Please try again later.",
                "space_id": space_id,
                "used_tokens": quota.used_tokens,
                "limit_tokens": quota.limit_tokens,
                "remaining_tokens": quota.remaining_tokens,
                "reset_after_seconds": retry_after,
                "estimated_cost_usd": quota.estimated_cost_usd,
                "max_cost_usd": quota.max_cost_usd,
                "remaining_cost_usd": quota.remaining_cost_usd,
            },
            headers={"Retry-After": str(retry_after)},
        )
    return quota


async def reserve_space_token_budget(
    scope: str,
    budget: TokenBudget,
    estimated_usage: RunUsage,
    *,
    scope_label: str = "Space",
) -> tuple[TokenReservation | None, TokenQuotaStatus]:
    """Atomically reserve estimated run usage before admitting an LLM execution."""
    reservation, quota = await budget.reserve(scope, estimated_usage)
    # A distributed budget may fail open when Redis is unavailable. In that
    # mode no durable reservation exists, but the request is still admitted;
    # finalization records usage when the backend becomes available again.
    if not quota.allowed:
        retry_after = max(1, quota.reset_after_seconds)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": "token_budget_exceeded",
                "message": f"{scope_label} AI token quota exhausted for this window. Please try again later.",
                "space_id": scope,
                "used_tokens": quota.used_tokens,
                "limit_tokens": quota.limit_tokens,
                "remaining_tokens": quota.remaining_tokens,
                "reset_after_seconds": retry_after,
                "estimated_cost_usd": quota.estimated_cost_usd,
                "max_cost_usd": quota.max_cost_usd,
                "remaining_cost_usd": quota.remaining_cost_usd,
            },
            headers={"Retry-After": str(retry_after)},
        )
    return reservation, quota
