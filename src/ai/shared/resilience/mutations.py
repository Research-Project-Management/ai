"""Per-turn Saga Mutation Journal and LIFO compensation runner for safe AI undo/revert."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict

from ai.shared.contracts.identity.space import safe_reset_contextvar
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
    status: Literal["reverted", "already_gone", "irreversible", "failed"]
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
    """Append a context-complete mutation record to the active journal."""
    bound = _TURN_JOURNAL_CTX.get()
    if bound is None:
        return
    journal, space_id, trace_id = bound
    if mutation.space_id and mutation.space_id != space_id:
        raise ValueError("Mutation space_id conflicts with the bound canonical Space.id")
    enriched = mutation.model_copy(
        update={
            "space_id": space_id,
            "trace_id": mutation.trace_id or trace_id,
        }
    )
    journal.record(space_id, trace_id, enriched)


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
            operation="update",
            before_state=dict(before_state),
            undo_method=method,
            undo_path=path,
            undo_body=dict(before_state),
        )
    )


def record_irreversible_mutation(
    *,
    tool: str,
    entity_type: str,
    entity_id: str,
    label: str,
    agent: str = "",
) -> None:
    """Record a one-way HITL-confirmed mutation in the turn journal for audit & transparency."""
    if not entity_id.strip():
        return
    record_turn_mutation(
        MutationRecord(
            tool=tool,
            entity_type=entity_type,
            entity_id=entity_id.strip(),
            label=label,
            agent=agent,
            operation="execute",
            undo_method="NONE",
            undo_path="",
            reversible=False,
        )
    )


def ensure_turn_mutation_recorded(
    *,
    tool: str,
    agent: str,
    entity_id: str,
    label: str = "",
) -> None:
    """Record an explicit irreversible fallback when a successful write emitted no inverse."""
    bound = _TURN_JOURNAL_CTX.get()
    if bound is None:
        return
    journal, space_id, trace_id = bound
    if any(item.tool == tool for item in journal.list_mutations(space_id, trace_id)):
        return
    record_irreversible_mutation(
        tool=tool,
        entity_type="mutation",
        entity_id=entity_id,
        label=label or tool,
        agent=agent,
    )


def build_revert_artifact(
    journal: JournalStore | None,
    *,
    space_id: str,
    trace_id: str,
    turn_artifacts: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Serialize mutations recorded for `(space_id, trace_id)` with reversibility & partial-commit flags."""
    if journal is None or not space_id.strip() or not trace_id.strip():
        return None
    mutations = journal.list_mutations(space_id, trace_id)
    if not mutations:
        return None
    reversible_count = sum(1 for m in mutations if m.reversible)
    irreversible_count = len(mutations) - reversible_count
    tx = (turn_artifacts or {}).get("transaction_status")
    partial_commit = bool(isinstance(tx, Mapping) and tx.get("partial_failure"))
    failed_agents = (
        [str(a) for a in (tx.get("failed_agents") or ()) if str(a).strip()]
        if isinstance(tx, Mapping)
        else []
    )
    payload: dict[str, Any] = {
        "space_id": space_id,
        "trace_id": trace_id,
        "count": len(mutations),
        "reversible_count": reversible_count,
        "irreversible_count": irreversible_count,
        "fully_reversible": reversible_count > 0 and irreversible_count == 0,
        "partial_commit": partial_commit,
        "items": [
            {
                "mutation_id": m.mutation_id,
                "tool": m.tool,
                "entity_type": m.entity_type,
                "entity_id": m.entity_id,
                "label": m.label or m.summary,
                "summary": m.summary or m.label,
                "agent": m.agent,
                "reversible": m.reversible,
            }
            for m in mutations
        ],
    }
    if failed_agents:
        payload["failed_agents"] = failed_agents
    return payload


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
    has_irreversible = False
    for mut in reversed(targets):
        if not mut.reversible or mut.undo_method == "NONE":
            has_irreversible = True
            results.append(
                RevertStepResult(
                    mutation_id=mut.mutation_id,
                    tool=mut.tool,
                    entity_id=mut.entity_id,
                    label=mut.label,
                    status="irreversible",
                )
            )
            continue
        active_transport = transport_resolver(mut) if transport_resolver is not None else transport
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
        if not any(item.status == "failed" for item in results) and not has_irreversible:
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
    "ensure_turn_mutation_recorded",
    "is_turn_journal_bound",
    "record_irreversible_mutation",
    "record_patch_undo",
    "record_turn_mutation",
    "revert_turn_mutations",
]
