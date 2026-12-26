"""Canonical execution topology and admission vocabulary for classification and routing."""

from collections.abc import Sequence
from typing import Final, Literal

AdmissionDecision = Literal["allow", "clarify", "reject", "human_approval"]

ExecutionTopology = Literal[
    "direct",
    "single",
    "sequential",
    "parallel",
    "hybrid",
]

_ADMISSION_MAP: Final[dict[str, AdmissionDecision]] = {
    "clarify": "clarify",
    "reject": "reject",
    "human_approval": "human_approval",
}


def resolve_admission(disposition: str) -> AdmissionDecision:
    """Map a classification disposition onto the canonical admission axis in O(1)."""
    return _ADMISSION_MAP.get(disposition.strip().lower(), "allow")


def infer_topology(
    *,
    mode: str,
    targets: Sequence[object] = (),
    planned_stages: Sequence[Sequence[str]] = (),
) -> ExecutionTopology:
    """Derive the runtime execution topology from the concrete route plan in O(S)."""
    if mode == "direct" or not targets:
        return "direct"
    if len(planned_stages) > 1:
        return "hybrid" if any(len(stage) > 1 for stage in planned_stages) else "sequential"
    if len(targets) > 1:
        return "parallel"
    return "single"


__all__ = [
    "AdmissionDecision",
    "ExecutionTopology",
    "infer_topology",
    "resolve_admission",
]
