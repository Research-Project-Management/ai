"""Resource slot acquisition, PreparedRun contract, and background run launch for API routers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, status
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from ai.api.kernel.container import RuntimeContainerPort
from ai.api.kernel.lifecycle.runner import BackgroundRunRunner
from ai.api.kernel.streaming.sse import RunSpec
from ai.shared.contracts.model_binding import ResolvedModelBinding
from ai.shared.contracts.rate_limit import RateLimitResult
from ai.shared.contracts.reception import InputEnvelope
from ai.shared.contracts.run_control import (
    LeaseUnavailableError,
    RunCancellationRegistry,
    RunUsage,
    ThreadBusyError,
    ThreadLease,
)
from ai.shared.contracts.space_identity import SpaceContext
from ai.shared.llm.override import LLMOverride
from ai.shared.resilience.concurrency import ConcurrencyLimitError, ConcurrencyPermit
from ai.shared.resilience.mutations import JournalStore
from ai.shared.resilience.token_budget import TokenBudget, TokenReservation


@dataclass(frozen=True, slots=True)
class PreparedRun:
    """Validated, rate-limited, and graph-ready execution context for a chat or resume request."""

    space: SpaceContext
    limit_result: RateLimitResult
    run_config: RunnableConfig
    llm_override: LLMOverride | None
    model_binding: ResolvedModelBinding
    budget_scope: str
    graph: CompiledStateGraph
    graph_input: Any
    stateless: bool
    input_envelope: InputEnvelope | None = None
    command_reply: str | None = None
    budget_reservation: TokenReservation | None = None


def effective_token_budget(
    budget: TokenBudget,
    override: LLMOverride | None,
    byok_budget: TokenBudget | None = None,
) -> TokenBudget | None:
    if override is not None and override.is_byok:
        return byok_budget
    return budget


def budget_scope(space_id: str, override: LLMOverride | None) -> str:
    if override is not None and override.is_byok:
        return f"byok:{override.key_fingerprint()}"
    return space_id


async def release_budget_reservation(
    prepared: PreparedRun,
    token_budget: TokenBudget,
    byok_budget: TokenBudget | None,
) -> None:
    """Release an admission reservation when a run never reaches graph execution."""
    if prepared.budget_reservation is None:
        return
    budget = effective_token_budget(token_budget, prepared.llm_override, byok_budget)
    if budget is not None:
        await budget.settle(
            prepared.budget_scope,
            prepared.budget_reservation,
            RunUsage(),
        )


async def acquire_thread_lease(
    container: RuntimeContainerPort,
    space_or_id: SpaceContext | str,
    chat_id: str = "",
    *,
    stateless: bool = False,
) -> ThreadLease | None:
    """Acquire an exclusive thread lease, translating contention to 409 and outages to 503."""
    if isinstance(space_or_id, SpaceContext):
        resolved_space = space_or_id.space_id
        resolved_chat = space_or_id.chat_id
    else:
        resolved_space = space_or_id
        resolved_chat = chat_id

    if stateless or not resolved_chat.strip():
        return None
    try:
        lease: ThreadLease | None = await container.thread_leases.acquire(
            resolved_space, resolved_chat
        )
    except ThreadBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "thread_busy",
                "message": "Another run is already in progress for this chat.",
            },
        ) from exc
    except LeaseUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "lease_unavailable",
                "message": "Thread coordination store is temporarily unavailable. Please retry.",
            },
        ) from exc
    if lease is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "thread_busy",
                "message": "Another run is already in progress for this chat.",
            },
        )
    return lease


async def acquire_concurrency_permit(
    container: RuntimeContainerPort,
    space: SpaceContext,
) -> ConcurrencyPermit:
    """Reserve global and per-space bulkhead capacity or fail fast with HTTP 503."""
    try:
        return await container.concurrency_gate.acquire(space.space_id)
    except ConcurrencyLimitError as exc:
        code = "server_overloaded" if exc.scope == "global" else "space_concurrency_limit"
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": code,
                "scope": exc.scope,
                "limit": exc.limit,
                "active": exc.active,
                "trace_id": space.trace_id,
                "message": "Too many concurrent AI runs in progress. Please retry shortly.",
            },
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc


async def acquire_run_slots(
    container: RuntimeContainerPort,
    space: SpaceContext,
    *,
    stateless: bool,
) -> tuple[ThreadLease | None, ConcurrencyPermit]:
    """Atomically acquire concurrency bulkhead permit and per-thread lease with rollback."""
    permit = await acquire_concurrency_permit(container, space)
    try:
        lease = await acquire_thread_lease(container, space, stateless=stateless)
    except BaseException:
        await permit.release()
        raise
    return lease, permit


def build_run_spec(
    container: RuntimeContainerPort,
    prepared: PreparedRun,
    *,
    lease: ThreadLease | None,
    permit: ConcurrencyPermit,
    cancel_registry: RunCancellationRegistry,
    token_budget: TokenBudget,
    mutation_journal: JournalStore,
) -> RunSpec:
    """Assemble a complete `RunSpec` from container services and a `PreparedRun`."""
    return RunSpec(
        graph=prepared.graph,
        graph_input=prepared.graph_input,
        run_config=prepared.run_config,
        specialist_names=container.agent_registry.names,
        trace_id=prepared.space.trace_id,
        space_id=prepared.space.space_id,
        chat_id=prepared.space.chat_id,
        lease=lease,
        concurrency_permit=permit,
        cancel_registry=cancel_registry,
        token_budget=effective_token_budget(
            token_budget, prepared.llm_override, container.byok_budget
        ),
        budget_reservation=prepared.budget_reservation,
        llm_override=prepared.llm_override,
        model_binding=prepared.model_binding,
        budget_scope=prepared.budget_scope,
        delegation_token=prepared.space.delegation_token.get_secret_value(),
        tool_metrics=container.tool_metrics,
        mutation_journal=mutation_journal,
        audit_store=container.audit_store,
        redis_client=container.redis_client,
        cache_redis_client=container.cache_redis_client,
        compactor=container.compactor,
        background_tasks=container.background_tasks,
        thread_leases=container.thread_leases,
        model_name=container.settings.llm.model,
        stateless=prepared.stateless,
        grounding_required=bool(
            prepared.input_envelope
            and prepared.input_envelope.request_context.get("grounding_required") is True
        ),
        evidence_scope=(
            str(prepared.input_envelope.request_context.get("evidence_scope") or "space")
            if prepared.input_envelope
            else None
        ),
    )


async def start_background_run(
    *,
    container: RuntimeContainerPort,
    prepared: PreparedRun,
    cancel_registry: RunCancellationRegistry,
    token_budget: TokenBudget,
    mutation_journal: JournalStore,
) -> tuple[str, RunSpec]:
    """Acquire bulkhead permit + lease, build `RunSpec`, and launch a detached background run."""
    lease, permit = await acquire_run_slots(container, prepared.space, stateless=prepared.stateless)
    try:
        await cancel_registry.clear(prepared.space.space_id, prepared.space.chat_id)
        spec = build_run_spec(
            container,
            prepared,
            lease=lease,
            permit=permit,
            cancel_registry=cancel_registry,
            token_budget=token_budget,
            mutation_journal=mutation_journal,
        )
        runner = BackgroundRunRunner(container.background_tasks)
    except BaseException:
        try:
            await permit.release()
        finally:
            if lease is not None:
                await lease.release()
        await release_budget_reservation(
            prepared, token_budget, getattr(container, "byok_budget", None)
        )
        raise
    # Ownership of (permit, lease) transfers atomically to BackgroundRunRunner.start().
    run_id = await runner.start(hub=container.stream_hub, spec=spec)
    return run_id, spec


__all__ = [
    "PreparedRun",
    "acquire_concurrency_permit",
    "acquire_run_slots",
    "acquire_thread_lease",
    "budget_scope",
    "build_run_spec",
    "effective_token_budget",
    "release_budget_reservation",
    "start_background_run",
]
