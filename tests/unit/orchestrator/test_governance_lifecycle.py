from ai.orchestrator.governance.lifecycle import (
    admission_event,
    execution_event,
    output_event,
    routing_event,
)
from ai.shared.contracts.classification import ClassificationResult
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.workflow.state import reduce_governance_events


def test_governance_lifecycle_records_admission_routing_and_output() -> None:
    state = {"runtime_snapshot": type("Snapshot", (), {"run_id": "run-1"})()}
    classification = ClassificationResult.model_validate(
        {
            "task": {"intent": "research", "confidence": 0.9, "ambiguity": "low"},
            "execution": {
                "disposition": "direct",
                "execution_mode": "direct",
                "risk_level": "read",
            },
        }
    )

    events = [
        admission_event(state, classification),
        routing_event(state, RouteDecision(mode="direct")),
        execution_event(
            {
                **state,
                "coordination_status": "bypass",
                "routing_decision": RouteDecision(mode="direct"),
            }
        ),
        output_event(state, status="allow", reason="validated"),
    ]

    assert [event.phase for event in events] == ["admission", "routing", "execution", "output"]
    assert all(event.run_id == "run-1" for event in events)
    assert reduce_governance_events([], events) == events


def test_routing_lifecycle_explicitly_records_planner_defer() -> None:
    event = routing_event({}, None, deferred=True)
    assert event.status == "defer"
    assert event.reason == "route deferred to the planner"
