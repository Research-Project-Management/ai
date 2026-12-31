from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai.orchestrator.pipeline.execution.round import (
    plan_completion_status,
    planned_targets,
)
from ai.orchestrator.pipeline.supervisor.delegation import (
    build_delegation_plan,
    intake_handoff_requests,
)
from ai.orchestrator.pipeline.synthesizer.synthesis import find_output_conflicts
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.handoff import AgentHandoff, BlackboardEntry, EvidenceItem
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.delegation import DelegationPlan, DelegationRequest, DelegationTask


def test_delegation_plan_describes_bounded_execution() -> None:
    plan = DelegationPlan(
        objective="Compare two experiment runs",
        tasks=(
            DelegationTask(
                task_id="compare-runs",
                department="experiment",
                instruction="Compare the metrics and identify regressions.",
                depends_on=(),
            ),
        ),
        topology="parallel",
        completion_criteria=("A comparison with cited metrics is produced",),
        max_cost_usd=0.5,
    )

    assert plan.tasks[0].department == "experiment"
    assert plan.topology == "parallel"
    assert plan.max_cost_usd == 0.5


def test_handoff_requires_evidence_for_completed_work() -> None:
    handoff = AgentHandoff(
        task_id="compare-runs",
        parent_task_id=None,
        source_agent="experiment_agent",
        target_agent="orchestrator",
        status="completed",
        output="Run r2 regressed on latency.",
        evidence=(
            EvidenceItem(
                source_id="run:r2",
                claim="Latency increased by 18%.",
                confidence=0.92,
            ),
        ),
        confidence=0.9,
        unresolved_questions=(),
        next_action="Synthesize the comparison.",
    )

    assert handoff.evidence[0].source_id == "run:r2"


def test_completed_handoff_rejects_missing_evidence() -> None:
    with pytest.raises(ValidationError, match="completed handoff requires evidence"):
        AgentHandoff(
            task_id="compare-runs",
            source_agent="experiment_agent",
            target_agent="orchestrator",
            status="completed",
            output="No evidence.",
            confidence=0.5,
        )


def test_routing_decision_becomes_runtime_delegation_plan() -> None:
    plan = build_delegation_plan(
        RouteDecision(
            mode="agent",
            plan_summary="Return a cited comparison",
            targets=(
                AgentTaskAssignment(
                    agent="experiment_agent",
                    instruction="Compare runs",
                    task_id="compare-runs",
                    source_ids=("run:r1", "run:r2"),
                ),
            ),
        ),
        objective="Compare experiment runs",
    )

    assert plan is not None
    assert plan.tasks[0].task_id == "compare-runs"
    assert plan.tasks[0].read_scopes == ("run:r1", "run:r2")
    assert plan.topology == "single"


def test_handoff_requests_are_intake_filtered_before_planning() -> None:
    request = DelegationRequest(
        request_id="req-1",
        source_agent="rag_agent",
        target_agent="editor_agent",
        objective="Insert the cited result",
        reason="The result includes a verified table",
        parent_task_id="rag-task",
        priority=80,
    )
    entries = [
        BlackboardEntry(
            entry_id="bb-1",
            producer="rag_agent",
            task_id="rag-task",
            delegation_requests=(request,),
        ),
        BlackboardEntry(
            entry_id="bb-2",
            producer="rag_agent",
            task_id="rag-task",
            delegation_requests=(request,),
        ),
    ]
    async def editor_handler(*_args: object, **_kwargs: object) -> AgentResult:
        return AgentResult(agent="editor_agent")

    registry = AgentRegistry(
        [
            AgentDefinition(name="editor_agent", description="Editor", handler=editor_handler),
        ]
    )

    accepted = intake_handoff_requests(entries, registry=registry)

    assert accepted == (request,)


def test_runtime_dispatch_reads_assignments_from_delegation_plan() -> None:
    targets = planned_targets(
        {
            "delegation_plan": {
                "objective": "Review a paper",
                "tasks": [
                    {
                        "task_id": "review-paper",
                        "department": "editor_agent",
                        "instruction": "Review the paper.",
                        "read_scopes": ["paper:p1"],
                    }
                ],
                "topology": "single",
                "completion_criteria": ["Review is complete"],
            }
        }
    )

    assert targets[0].agent == "editor_agent"
    assert targets[0].source_ids == ("paper:p1",)


def test_plan_completion_requires_all_task_outputs() -> None:
    plan = DelegationPlan(
        objective="Review two sources",
        tasks=(
            DelegationTask(task_id="one", department="library", instruction="Review one"),
            DelegationTask(task_id="two", department="library", instruction="Review two"),
        ),
        completion_criteria=("Both sources are reviewed",),
    )

    assert plan_completion_status(plan, [AgentResult(agent="library", task_id="one")]) == "pending"
    assert (
        plan_completion_status(
            plan,
            [
                AgentResult(agent="library", task_id="one"),
                AgentResult(agent="library", task_id="two"),
            ],
        )
        == "complete"
    )


def test_conflict_detector_reports_disagreement_for_same_task() -> None:
    conflicts = find_output_conflicts(
        [
            AgentResult(agent="editor", task_id="review", content="Accept"),
            AgentResult(agent="library", task_id="review", content="Reject"),
        ]
    )

    assert conflicts == (
        {"task_id": "review", "agents": ["editor", "library"], "statuses": ["ok", "ok"]},
    )
