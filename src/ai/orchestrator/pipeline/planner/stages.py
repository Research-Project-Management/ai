"""Pure planned-stage transition functions."""

from __future__ import annotations

from collections.abc import Sequence

from ai.shared.contracts.routing.decision import RouteDecision


def advance_planned_stages(
    *, decision: RouteDecision, prior_remaining: Sequence[Sequence[str]] = ()
) -> list[list[str]]:
    """Compute remaining stages after dispatching the current route targets."""
    if decision.mode != "delegate" or not decision.targets:
        return []
    dispatched = {target.agent for target in decision.targets}
    source = [list(stage) for stage in (decision.planned_stages or prior_remaining) if stage]
    remaining: list[list[str]] = []
    consuming_head = True
    for stage in source:
        if consuming_head:
            leftover = [agent for agent in stage if agent not in dispatched]
            if not leftover:
                continue
            consuming_head = False
            remaining.append(leftover)
            continue
        remaining.append(stage)
    return remaining


__all__ = ["advance_planned_stages"]
