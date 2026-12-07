"""Per-turn Saga Mutation Journal and LIFO compensation runner for safe AI undo/revert."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict

from ai.shared.contracts.context import safe_reset_contextvar
from ai.shared.resilience.contracts import CompensatingTransport
from ai.shared.resilience.journal_store import (
    JournalStore,
    MemoryJournal,
    MutationRecord,
    RedisJournal,
    build_journal,
)


class MutationRevertError(Exception):
    """HTTP error raised while executing a compensating mutation revert request."""

    def __init__(self, status_code: int | None, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class RevertStepResult(BaseModel):
    """Outcome of executing a single compensating HTTP action during turn revert."""

    model_config = ConfigDict(frozen=True)

    mutation_id: str = ""
    tool: str
    entity_id: str
    label: str = ""
    status: Literal["reverted", "already_gone", "failed"]
    error: str = ""


_TURN_JOURNAL_CTX: ContextVar[tuple[JournalStore, str, str] | None] = ContextVar(
    "flux_turn_mutation_journal", default=None
)


@contextmanager
def bind_turn_journal(
    journal: JournalStore | None,
    *,
    space_id: str,
    trace_id: str,
) -> Iterator[None]:
    """Bind the active `(journal, space_id, trace_id)` tuple to the current async execution."""
    if journal is None or not space_id.strip() or not trace_id.strip():
        yield
        return
    token = _TURN_JOURNAL_CTX.set((journal, space_id, trace_id))
    try:
        yield
    finally:
        safe_reset_contextvar(_TURN_JOURNAL_CTX, token)


def is_turn_journal_bound() -> bool:
    """Return True when an active turn mutation journal is bound in the current context."""
    return _TURN_JOURNAL_CTX.get() is not None


def record_turn_mutation(mutation: MutationRecord) -> None:
    """Append a mutation record to the active turn journal when bound (safe no-op otherwise)."""
    bound = _TURN_JOURNAL_CTX.get()
    if bound is None:
        return
    journal, space_id, trace_id = bound
    journal.record(space_id, trace_id, mutation)


def record_patch_undo(
    *,
    tool: str,
    entity_type: str,
    entity_id: str,
    label: str,
    path: str,
    before_state: dict[str, Any],
    method: Literal["PATCH", "PUT"] = "PATCH",
) -> None:
    """Record a snapshot-based `PATCH`/`PUT` rollback action into the active turn journal."""
    if not entity_id.strip() or not before_state:
        return
    record_turn_mutation(
        MutationRecord(
            tool=tool,
            entity_type=entity_type,
            entity_id=entity_id.strip(),
            label=label,
            undo_method=method,
            undo_path=path,
            undo_body=dict(before_state),
        )
    )


def build_revert_artifact(
    journal: JournalStore | None,
    *,
    space_id: str,
    trace_id: str,
) -> dict[str, Any] | None:
    """Serialize any mutations recorded for `(space_id, trace_id)` as a `revertible_turn` artifact."""
    if journal is None or not space_id.strip() or not trace_id.strip():
        return None
    mutations = journal.list_mutations(space_id, trace_id)
    if not mutations:
        return None
    return {
        "space_id": space_id,
        "trace_id": trace_id,
        "count": len(mutations),
        "items": [
            {
                "mutation_id": m.mutation_id,
                "tool": m.tool,
                "entity_type": m.entity_type,
                "entity_id": m.entity_id,
                "label": m.label or m.summary,
                "summary": m.summary or m.label,
                "agent": m.agent,
            }
            for m in mutations
        ],
    }


async def revert_turn_mutations(
    journal: JournalStore,
    *,
    space_id: str,
    trace_id: str,
    transport: CompensatingTransport | None = None,
    transport_resolver: Callable[[MutationRecord], CompensatingTransport] | None = None,
    gateway_error: type[Exception] = MutationRevertError,
    entity_ids: Sequence[str] | None = None,
) -> list[RevertStepResult]:
    """Undo a turn's recorded (or selected) mutations in LIFO order with idempotent 404 handling."""
    if transport is None and transport_resolver is None:
        raise ValueError("Either `transport` or `transport_resolver` must be provided")

    mutations = await journal.alist(space_id, trace_id)
    if not mutations:
        return []

    selected = {eid.strip() for eid in entity_ids if eid and eid.strip()} if entity_ids else None
    targets = [
        m
        for m in mutations
        if selected is None or m.mutation_id in selected or m.entity_id in selected
    ]
    if not targets:
        return []

    results: list[RevertStepResult] = []
    done_mutation_ids: list[str] = []
    reverted_mutation_ids: list[str] = []
    for mut in reversed(targets):
        active_transport = (
            transport_resolver(mut) if transport_resolver is not None else transport
        )
        if active_transport is None:
            raise ValueError("Either `transport` or `transport_resolver` must be provided")
        try:
            await active_transport.request(mut.undo_method, mut.undo_path, json_body=mut.undo_body)
            done_mutation_ids.append(mut.mutation_id)
            reverted_mutation_ids.append(mut.mutation_id)
            results.append(
                RevertStepResult(
                    mutation_id=mut.mutation_id,
                    tool=mut.tool,
                    entity_id=mut.entity_id,
                    label=mut.label,
                    status="reverted",
                )
            )
        except (gateway_error, httpx.HTTPError, TimeoutError, OSError) as exc:
            if getattr(exc, "status_code", None) == 404:
                done_mutation_ids.append(mut.mutation_id)
                results.append(
                    RevertStepResult(
                        mutation_id=mut.mutation_id,
                        tool=mut.tool,
                        entity_id=mut.entity_id,
                        label=mut.label,
                        status="already_gone",
                    )
                )
            else:
                results.append(
                    RevertStepResult(
                        mutation_id=mut.mutation_id,
                        tool=mut.tool,
                        entity_id=mut.entity_id,
                        label=mut.label,
                        status="failed",
                        error=str(exc)[:200],
                    )
                )

    if selected is None:
        if not any(item.status == "failed" for item in results):
            await journal.aclear(space_id, trace_id)
        elif reverted_mutation_ids:
            await journal.aremove(space_id, trace_id, reverted_mutation_ids)
    else:
        if done_mutation_ids:
            await journal.aremove(space_id, trace_id, done_mutation_ids)
    return results


__all__ = [
    "JournalStore",
    "MemoryJournal",
    "MutationRecord",
    "MutationRevertError",
    "RedisJournal",
    "RevertStepResult",
    "bind_turn_journal",
    "build_journal",
    "build_revert_artifact",
    "is_turn_journal_bound",
    "record_patch_undo",
    "record_turn_mutation",
    "revert_turn_mutations",
]
