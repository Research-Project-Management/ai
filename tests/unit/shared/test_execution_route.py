"""Canonical execution route contract tests."""

from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.execution import ExecutionRoute


def test_answer_decision_maps_to_answer_route() -> None:
    route = ExecutionRoute.from_decision(RouteDecision(mode="answer"))

    assert route.mode == "answer"
    assert route.topology == "single"
    assert route.status == "ready"


def test_agent_sequence_maps_to_sequence() -> None:
    route = ExecutionRoute.from_decision(
        RouteDecision(
            mode="agent",
            targets=(_assignment("a"), _assignment("b")),
            planned_stages=(("a",), ("b",)),
        )
    )

    assert route.mode == "agent"
    assert route.topology == "sequence"
    assert route.cardinality == "multi"
    assert not route.is_hybrid


def test_hybrid_is_derived_from_sequential_parallel_stages() -> None:
    route = ExecutionRoute.from_decision(
        RouteDecision(
            mode="agent",
            targets=(_assignment("a"), _assignment("b"), _assignment("c")),
            planned_stages=(("a", "b"), ("c",)),
        )
    )

    assert route.topology == "sequence"
    assert route.is_hybrid


def _assignment(agent: str) -> AgentTaskAssignment:
    return AgentTaskAssignment(agent=agent, instruction="run")


def test_blocked_route_preserves_existing_output_semantics() -> None:
    route = ExecutionRoute.from_decision(
        RouteDecision(mode="agent", status="blocked"), blocked=True, has_outputs=True
    )

    assert route.mode == "agent"
    assert route.status == "blocked"
