"""Visibility policy for handoff projections.

This module owns the boundary between a recorded handoff and a target agent.
Keeping the policy here prevents each renderer or dispatch caller from making
its own air-gap decision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.shared.contracts.agents.handoff import BlackboardEntry


def visible_entries(
    entries: Sequence[BlackboardEntry],
    *,
    target_is_air_gapped: bool,
    airgap_enabled: bool,
) -> tuple[BlackboardEntry, ...]:
    """Return entries visible to one target under the air-gap policy.

    The scan is linear in the number of entries and preserves their recorded
    order, which keeps the projection deterministic.
    """
    if not target_is_air_gapped or not airgap_enabled:
        return tuple(entries)
    return tuple(entry for entry in entries if entry.visibility == "public_safe")


def count_verified_ids(entries: Sequence[BlackboardEntry]) -> int:
    """Count verified identifiers in an already-scoped entry projection."""
    return sum(sum(len(values) for values in entry.verified_ids.values()) for entry in entries)


def visible_ledger(
    ledger: Sequence[Mapping[str, Any]],
    *,
    target_is_air_gapped: bool,
    airgap_enabled: bool,
) -> tuple[Mapping[str, Any], ...]:
    """Return cross-turn records visible to one target under the same policy."""
    if not target_is_air_gapped or not airgap_enabled:
        return tuple(ledger)
    return tuple(item for item in ledger if item.get("visibility") == "public_safe")


__all__ = ["count_verified_ids", "visible_entries", "visible_ledger"]
