"""Resource slot acquisition, PreparedRun contract, and background run launch for API routers."""

from __future__ import annotations

from fastapi import HTTPException, status

from ai.api.kernel.container import RuntimeContainerPort
from ai.api.kernel.streaming.sse import iter_graph_events
from ai.orchestrator.runtime import (
    PreparedRun,
    RunSpec,
    RuntimeLauncher,
    RuntimeStreamUnavailableError,
    effective_token_budget,
    release_budget_reservation,
)
from ai.orchestrator.runtime import acquire_concurrency_permit as runtime_acquire_concurrency_permit
from ai.orchestrator.runtime import acquire_run_slots as runtime_acquire_run_slots
from ai.orchestrator.runtime import acquire_thread_lease as runtime_acquire_thread_lease
from ai.shared.contracts.identity.space import SpaceContext
from ai.shared.contracts.run_control import (
    LeaseUnavailableError,
    RunCancellationRegistry,
    ThreadBusyError,
    ThreadLease,
)
from ai.shared.resilience.concurrency import ConcurrencyLimitError, ConcurrencyPermit
from ai.shared.resilience.mutations import JournalStore
from ai.shared.resilience.token_budget import TokenBudget

runtime_launcher = RuntimeLauncher()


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
        lease = await runtime_acquire_thread_lease(
            container.thread_leases,
            resolved_space,
            resolved_chat,
            stateless=stateless,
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
    return lease


async def acquire_concurrency_permit(
    container: RuntimeContainerPort,
    space: SpaceContext,
) -> ConcurrencyPermit:
    """Reserve global and per-space bulkhead capacity or fail fast with HTTP 503."""
    try:
        return await runtime_acquire_concurrency_permit(container.concurrency_gate, space)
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
    try:
        return await runtime_acquire_run_slots(
            container.concurrency_gate,
            container.thread_leases,
            space,
            stateless=stateless,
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
    return runtime_launcher.build_spec(
        container,
        prepared,
        lease=lease,
        permit=permit,
        cancel_registry=cancel_registry,
        token_budget=token_budget,
        mutation_journal=mutation_journal,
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
    try:
        run_id, spec = await runtime_launcher.start_background(
            container,
            prepared,
            cancel_registry=cancel_registry,
            token_budget=token_budget,
            mutation_journal=mutation_journal,
            event_stream=iter_graph_events,
        )
    except RuntimeStreamUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "stream_unavailable",
                "message": "Event stream store is temporarily unavailable. Please retry.",
            },
        ) from exc
    return run_id, spec


__all__ = [
    "PreparedRun",
    "acquire_concurrency_permit",
    "acquire_run_slots",
    "acquire_thread_lease",
    "build_run_spec",
    "effective_token_budget",
    "release_budget_reservation",
    "start_background_run",
]
