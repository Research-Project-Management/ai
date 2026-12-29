"""Canonical execution route consumed by the execution layer."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.topology import infer_topology

ExecutionMode = Literal["answer", "agent"]
ExecutionTopology = Literal["single", "parallel", "sequence"]
ExecutionStatus = Literal["ready", "blocked"]
ExecutionCardinality = Literal["single", "multi"]


class ExecutionStage(BaseModel):
    """One dependency stage; assignments inside a stage may fan out in parallel."""

    model_config = ConfigDict(frozen=True)
    tasks: tuple[AgentTaskAssignment, ...] = ()

    @property
    def is_parallel(self) -> bool:
        return len(self.tasks) > 1


class ExecutionRoute(BaseModel):
    """Provider-neutral route consumed by the execution layer."""

    model_config = ConfigDict(frozen=True)

    mode: ExecutionMode
    topology: ExecutionTopology
    status: ExecutionStatus = "ready"
    targets: tuple[AgentTaskAssignment, ...] = ()
    stages: tuple[ExecutionStage, ...] = ()

    @property
    def cardinality(self) -> ExecutionCardinality:
        """Return single/multi cardinality in O(1) after plan construction."""
        return "multi" if len(self.targets) > 1 else "single"

    @property
    def is_hybrid(self) -> bool:
        """Return whether sequential stages contain a parallel fan-out in O(S)."""
        return len(self.stages) > 1 and any(stage.is_parallel for stage in self.stages)

    @classmethod
    def from_decision(
        cls,
        decision: RouteDecision | None,
        *,
        blocked: bool = False,
        has_outputs: bool = False,
    ) -> ExecutionRoute:
        """Build an execution route from the canonical supervisor decision."""
        if blocked:
            mode: ExecutionMode = "agent" if has_outputs else "answer"
            return cls(mode=mode, topology="single", status="blocked")

        if decision is None or decision.mode == "answer":
            return cls(
                mode="answer",
                topology="single",
                status=decision.status if decision is not None else "ready",
                targets=(),
            )
        stages = _build_stages(decision)
        return cls(
            mode="agent",
            topology=infer_topology(
                mode=decision.mode,
                targets=decision.targets,
                planned_stages=decision.planned_stages,
            ),
            status=decision.status,
            targets=decision.targets,
            stages=stages,
        )


def _build_stages(decision: RouteDecision) -> tuple[ExecutionStage, ...]:
    """Materialize stage assignments without changing the supervisor contract."""
    if not decision.targets:
        return ()
    by_agent = {target.agent: target for target in decision.targets}
    if not decision.planned_stages:
        return (ExecutionStage(tasks=decision.targets),)
    stages = tuple(
        ExecutionStage(tasks=tuple(by_agent[name] for name in stage if name in by_agent))
        for stage in decision.planned_stages
    )
    return tuple(stage for stage in stages if stage.tasks)


__all__ = [
    "ExecutionMode",
    "ExecutionCardinality",
    "ExecutionRoute",
    "ExecutionStage",
    "ExecutionStatus",
    "ExecutionTopology",
]
