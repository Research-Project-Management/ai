"""Persist bounded handoff records and verified cross-turn entities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.shared.contracts.agents.handoff import BlackboardEntry
from ai.shared.contracts.agents.registry import AgentName


def update_ledger(
    existing: Sequence[Mapping[str, Any]],
    entries: Sequence[BlackboardEntry],
    artifacts: Mapping[str, Any] | None = None,
    *,
    max_items: int = 8,
) -> list[dict[str, Any]]:
    """Consolidate only verified IDs and bounded exported assets across turns."""
    ledger = [dict(item) for item in existing if isinstance(item, Mapping)]
    raw_assets = (artifacts or {}).get("exported_assets")
    assets = (
        [dict(item) for item in raw_assets[-2:] if isinstance(item, Mapping)]
        if isinstance(raw_assets, list | tuple)
        else []
    )
    for entry in entries:
        is_experiment = entry.producer.startswith(str(AgentName.EXPERIMENT))
        if not entry.verified_ids and not (assets and is_experiment):
            continue
        record: dict[str, Any] = {
            "producer": entry.producer,
            "visibility": entry.visibility,
            "verified_ids": {key: list(values[:6]) for key, values in entry.verified_ids.items() if values},
        }
        if assets and is_experiment:
            record["exported_assets"] = assets
        ledger = [
            previous
            for previous in ledger
            if not (
                previous.get("producer") == record["producer"]
                and previous.get("verified_ids") == record["verified_ids"]
            )
        ]
        ledger.append(record)
    return ledger[-max(1, max_items) :]


__all__ = ["update_ledger"]
