from ai.orchestrator.pipeline.planner.validate_plan import coordinate
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.delegation import DelegationPlan, DelegationTask


def test_coordinator_bypasses_non_delegated_route() -> None:
    assert coordinate({"routing_decision": RouteDecision(mode="direct")}) == {
        "coordination_status": "bypass"
    }


def test_coordinator_blocks_delegated_route_without_plan() -> None:
    assert coordinate({"routing_decision": RouteDecision(mode="delegate")}) == {
        "coordination_status": "blocked"
    }


def test_coordinator_accepts_a_schema_validated_plan() -> None:
    plan = DelegationPlan(
        objective="research",
        tasks=(
            DelegationTask(
                task_id="task-1",
                department="library",
                instruction="find sources",
            ),
        ),
        completion_criteria=("sources found",),
    )
    assert coordinate(
        {"routing_decision": RouteDecision(mode="delegate"), "delegation_plan": plan.model_dump()}
    ) == {"coordination_status": "ready"}


def test_coordinator_pass_through_is_an_explicit_ablation_mode() -> None:
    assert coordinate(
        {"routing_decision": RouteDecision(mode="delegate"), "delegation_plan": {"invalid": True}},
        mode="pass_through",
    ) == {"coordination_status": "ready"}
