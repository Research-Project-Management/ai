"""Runtime resource admission without transport-specific error handling."""

from __future__ import annotations

from ai.shared.contracts.identity.space import SpaceContext
from ai.shared.contracts.run_control import ThreadBusyError, ThreadLease, ThreadLeaseStore
from ai.shared.resilience.concurrency import ConcurrencyGate, ConcurrencyPermit


async def acquire_thread_lease(
    leases: ThreadLeaseStore,
    space_or_id: SpaceContext | str,
    chat_id: str = "",
    *,
    stateless: bool = False,
) -> ThreadLease | None:
    """Acquire the exclusive lease required by a stateful runtime run."""
    if isinstance(space_or_id, SpaceContext):
        space_id = space_or_id.space_id
        resolved_chat_id = space_or_id.chat_id
    else:
        space_id = space_or_id
        resolved_chat_id = chat_id
    if stateless or not resolved_chat_id.strip():
        return None
    lease = await leases.acquire(space_id, resolved_chat_id)
    if lease is None:
        raise ThreadBusyError("thread lease was not acquired")
    return lease


async def acquire_concurrency_permit(
    gate: ConcurrencyGate,
    space: SpaceContext,
) -> ConcurrencyPermit:
    """Acquire the global and per-space runtime bulkhead permit."""
    return await gate.acquire(space.space_id)


async def acquire_run_slots(
    gate: ConcurrencyGate,
    leases: ThreadLeaseStore,
    space: SpaceContext,
    *,
    stateless: bool,
) -> tuple[ThreadLease | None, ConcurrencyPermit]:
    """Acquire permit and lease atomically, releasing the permit on lease failure."""
    permit = await acquire_concurrency_permit(gate, space)
    try:
        lease = await acquire_thread_lease(leases, space, stateless=stateless)
    except BaseException:
        await permit.release()
        raise
    return lease, permit


__all__ = ["acquire_concurrency_permit", "acquire_run_slots", "acquire_thread_lease"]
