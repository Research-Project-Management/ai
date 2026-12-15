"""FastAPI dependencies for scoped config injection, auth, rate limit, and SpaceContext."""

import hmac
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import SecretStr

from ai.api.container import RuntimeContainerPort
from ai.api.schemas import ChatRequest, ResumeRequest
from ai.shared.config.server import ServerConfig
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.audit import RunAuditStore
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.context import SpaceContext
from ai.shared.contracts.health import HealthProbe
from ai.shared.contracts.input import InputGuard
from ai.shared.contracts.knowledge import KnowledgeStore
from ai.shared.contracts.knowledge_ports import (
    IngestionJobPort,
    KnowledgeIngestionPort,
    KnowledgeRetrievalPort,
)
from ai.shared.contracts.rate_limit import RateLimiter, RateLimitResult
from ai.shared.contracts.run_control import RunCancellationRegistry
from ai.shared.llm.override import LLMOverride, bind_llm_override
from ai.shared.resilience.audit_context import bind_run_audit
from ai.shared.resilience.logging import bind_log_context
from ai.shared.resilience.metrics import ToolExecutionMetrics
from ai.shared.resilience.mutations import JournalStore, bind_turn_journal
from ai.shared.resilience.token_budget import TokenBudget, TokenQuotaStatus
from ai.shared.resilience.tool_runner import bind_tool_metrics


def get_container(request: Request) -> RuntimeContainerPort:
    """Return the typed RuntimeContainerPort attached during FastAPI lifespan startup."""
    container: RuntimeContainerPort = request.app.state.container
    return container


def get_server_config(request: Request) -> ServerConfig:
    """Return ServerConfig from application container."""
    return get_container(request).settings.server


def get_rate_limiter(request: Request) -> RateLimiter:
    """Inject the configured Space-scoped RateLimiter from application container."""
    return get_container(request).rate_limiter


def get_token_budget(request: Request) -> TokenBudget:
    """Inject the configured Space-scoped TokenBudget from application container."""
    return get_container(request).token_budget


def get_health_probes(request: Request) -> tuple[HealthProbe, ...]:
    """Inject registered infrastructure HealthProbes from application container."""
    return get_container(request).health_probes


def get_cancel_registry(request: Request) -> RunCancellationRegistry:
    """Inject active run cancellation registry from application container."""
    return get_container(request).cancel_registry


def get_knowledge_store(request: Request) -> KnowledgeStore:
    """Inject space-isolated KnowledgeStore from application container."""
    return get_container(request).knowledge_store


def get_mutation_journal(request: Request) -> JournalStore:
    """Inject per-turn mutation journal from application container."""
    return get_container(request).mutation_journal


def get_input_guards(request: Request) -> tuple[InputGuard, ...]:
    """Inject inbound message validation guards from application container."""
    return get_container(request).input_guards


def get_agent_registry(request: Request) -> AgentRegistry:
    """Inject specialist AgentRegistry from application container."""
    return get_container(request).agent_registry


def get_checkpointer(request: Request) -> BaseCheckpointSaver:
    """Inject thread checkpointer from application container."""
    return get_container(request).checkpointer


def get_ingestion_pipeline(request: Request) -> KnowledgeIngestionPort:
    """Inject write-side KnowledgeIngestionPort from application container."""
    return get_container(request).ingestion_pipeline


def get_ingestion_job_runner(request: Request) -> IngestionJobPort:
    """Inject bounded async IngestionJobPort from application container."""
    return get_container(request).ingestion_job_runner


def get_retrieval_engine(request: Request) -> KnowledgeRetrievalPort:
    """Inject read-side KnowledgeRetrievalPort from application container."""
    return get_container(request).retrieval_engine


def verify_internal_key(
    server_cfg: Annotated[ServerConfig, Depends(get_server_config)],
    x_internal_key: Annotated[str | None, Header(alias="X-Internal-Key")] = None,
) -> None:
    """Validate the shared internal API key when configured."""
    expected = server_cfg.internal_api_key.get_secret_value().strip()
    if not expected:
        return
    provided = (x_internal_key or "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid internal API key",
        )


def verify_metrics_key(
    request: Request,
    server_cfg: Annotated[ServerConfig, Depends(get_server_config)],
    x_internal_key: Annotated[str | None, Header(alias="X-Internal-Key")] = None,
) -> None:
    """Validate internal API key via `X-Internal-Key` or Prometheus `Authorization: Bearer`."""
    expected = server_cfg.internal_api_key.get_secret_value().strip()
    if not expected:
        return
    provided = (x_internal_key or "").strip() or extract_bearer_token(request)
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid internal API key",
        )


def extract_bearer_token(request: Request) -> str:
    """Extract the bearer token from the request's `Authorization` header."""
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header[:7].lower() == "bearer ":
        return auth_header[7:].strip()
    return ""


@contextmanager
def bind_run_context(
    *,
    delegation_token: str = "",
    llm_override: LLMOverride | None = None,
    tool_metrics: ToolExecutionMetrics | None = None,
    mutation_journal: JournalStore | None = None,
    audit_store: RunAuditStore | None = None,
    space_id: str = "",
    trace_id: str = "",
) -> Iterator[None]:
    """Bind per-run ContextVars (auth, BYOK override, tool metrics, journal, audit)."""
    with (
        bind_delegation_token(delegation_token),
        bind_llm_override(llm_override),
        bind_tool_metrics(tool_metrics),
        bind_turn_journal(mutation_journal, space_id=space_id, trace_id=trace_id),
        bind_run_audit(audit_store, space_id=space_id, trace_id=trace_id),
        bind_log_context(trace_id=trace_id, space_id=space_id),
    ):
        yield


def build_space_context(
    payload: ChatRequest | ResumeRequest,
    raw_request: Request,
    x_trace_id: str | None = None,
) -> SpaceContext:
    """Extract verified Flux space scope and masked delegation token."""
    token = extract_bearer_token(raw_request)
    trace_id = (x_trace_id or "").strip() or uuid.uuid4().hex[:12]
    raw_chat_id = (
        (payload.chat_id or "").strip()
        if isinstance(payload, ChatRequest)
        else payload.chat_id.strip()
    )
    resolved_chat_id = raw_chat_id or f"stateless-{uuid.uuid4().hex[:12]}"
    return SpaceContext(
        space_id=payload.space_id,
        chat_id=resolved_chat_id,
        page_id=payload.page_id,
        document_ids=tuple(payload.document_ids),
        delegation_token=SecretStr(token),
        trace_id=trace_id,
    )


def rate_limit_headers(result: RateLimitResult) -> dict[str, str]:
    """Format standard rate-limit response headers."""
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
    headers = {
        "Retry-After": str(retry_after),
        **rate_limit_headers(result),
    }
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
        headers=headers,
    )


async def enforce_space_rate_limit(
    space_id: str,
    limiter: RateLimiter,
    *,
    user_id: str | None = None,
    user_limiter: RateLimiter | None = None,
) -> RateLimitResult:
    """Enforce per-user fair-share (when `user_id` is present) and per-`space_id` sliding-window quota."""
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
        _raise_rate_limit_exceeded(
            space_id,
            result,
            scope="space",
            reason=result.reason,
        )
    return result


async def enforce_space_token_budget(
    space_id: str,
    budget: TokenBudget,
    *,
    scope_label: str = "Space",
) -> TokenQuotaStatus:
    """Enforce per-`space_id` token budget and return 429 when quota is exhausted."""
    quota = await budget.check(space_id)
    if not quota.allowed:
        retry_after = max(1, quota.reset_after_seconds)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": "token_budget_exceeded",
                "message": (
                    f"{scope_label} AI token quota exhausted for this window. Please try again later."
                ),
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
