"""Deterministic conflict detection before specialist output synthesis."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from ai.shared.contracts.agents.result import AgentResult


def find_output_conflicts(outputs: Sequence[AgentResult]) -> tuple[dict[str, object], ...]:
    """Return task-level disagreements without asking an LLM to judge them."""
    grouped: dict[str, list[AgentResult]] = defaultdict(list)
    for output in outputs:
        if output.task_id:
            grouped[output.task_id].append(output)

    conflicts: list[dict[str, object]] = []
    for task_id, task_outputs in grouped.items():
        signatures = {
            (output.status, " ".join(output.content.split()).lower())
            for output in task_outputs
        }
        if len(signatures) <= 1:
            continue
        conflicts.append(
            {
                "task_id": task_id,
                "agents": [output.agent for output in task_outputs],
                "statuses": [output.status for output in task_outputs],
            }
        )
    return tuple(conflicts)


__all__ = ["find_output_conflicts"]
