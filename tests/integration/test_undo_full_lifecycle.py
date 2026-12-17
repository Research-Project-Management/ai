"""Deterministic end-to-end simulation of the shared Undo lifecycle."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from ai.shared.resilience.journal_store import MemoryJournal
from ai.shared.resilience.mutations import (
    MutationRevertError,
    bind_turn_journal,
    build_revert_artifact,
    record_irreversible_mutation,
    record_patch_undo,
    revert_turn_mutations,
)


class _BackendSimulator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.fail_once = False

    async def request(
        self, method: str, path: str, *, json_body: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        self.calls.append((method, path, dict(json_body) if json_body else None))
        if self.fail_once:
            self.fail_once = False
            raise MutationRevertError(503, "simulated backend outage")
        return {"ok": True}


def _record_turn(journal: MemoryJournal) -> None:
    with bind_turn_journal(journal, space_id="space-1", trace_id="trace-1"):
        record_patch_undo(
            tool="update_work_item",
            entity_type="work_item",
            entity_id="item-1",
            label="Item 1",
            path="/api/v1/work-items/item-1",
            before_state={"title": "before"},
            method="PUT",
        )
        record_patch_undo(
            tool="update_project",
            entity_type="project",
            entity_id="space-1",
            label="Space 1",
            path="/api/v1/projects/space-1",
            before_state={"name": "before-space"},
            method="PUT",
        )


@pytest.mark.asyncio
async def test_full_turn_reverts_in_lifo_order_and_clears_journal() -> None:
    journal = MemoryJournal()
    _record_turn(journal)
    backend = _BackendSimulator()

    results = await revert_turn_mutations(
        journal,
        space_id="space-1",
        trace_id="trace-1",
        transport=backend,
    )

    assert [item.status for item in results] == ["reverted", "reverted"]
    assert [call[1] for call in backend.calls] == [
        "/api/v1/projects/space-1",
        "/api/v1/work-items/item-1",
    ]
    assert journal.list_mutations("space-1", "trace-1") == ()


@pytest.mark.asyncio
async def test_selective_undo_keeps_unselected_mutation() -> None:
    journal = MemoryJournal()
    _record_turn(journal)
    backend = _BackendSimulator()

    results = await revert_turn_mutations(
        journal,
        space_id="space-1",
        trace_id="trace-1",
        transport=backend,
        entity_ids=["item-1"],
    )

    assert [item.status for item in results] == ["reverted"]
    remaining = journal.list_mutations("space-1", "trace-1")
    assert [item.entity_id for item in remaining] == ["space-1"]


@pytest.mark.asyncio
async def test_failed_compensation_is_retryable_and_duplicate_undo_is_safe() -> None:
    journal = MemoryJournal()
    _record_turn(journal)
    backend = _BackendSimulator()
    backend.fail_once = True

    first = await revert_turn_mutations(
        journal,
        space_id="space-1",
        trace_id="trace-1",
        transport=backend,
    )
    assert [item.status for item in first] == ["failed", "reverted"]
    assert len(journal.list_mutations("space-1", "trace-1")) == 1

    second = await revert_turn_mutations(
        journal,
        space_id="space-1",
        trace_id="trace-1",
        transport=backend,
    )
    assert [item.status for item in second] == ["reverted"]
    assert journal.list_mutations("space-1", "trace-1") == ()

    duplicate = await revert_turn_mutations(
        journal,
        space_id="space-1",
        trace_id="trace-1",
        transport=backend,
    )
    assert duplicate == []


def test_artifact_exposes_irreversible_and_reversible_counts() -> None:
    journal = MemoryJournal()
    with bind_turn_journal(journal, space_id="space-1", trace_id="trace-1"):
        record_irreversible_mutation(
            tool="delete_label",
            entity_type="label",
            entity_id="label-1",
            label="Label 1",
            agent="project",
        )
        record_patch_undo(
            tool="update_work_item",
            entity_type="work_item",
            entity_id="item-1",
            label="Item 1",
            path="/api/v1/work-items/item-1",
            before_state={"priority": "low"},
        )

    artifact = build_revert_artifact(journal, space_id="space-1", trace_id="trace-1")
    assert artifact is not None
    assert artifact["count"] == 2
    assert artifact["reversible_count"] == 1
    assert artifact["irreversible_count"] == 1
    assert artifact["fully_reversible"] is False
