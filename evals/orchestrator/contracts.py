"""Normalized benchmark contracts for measuring the Orchestrator independently of agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

FailureKind = Literal[
    "none",
    "timeout",
    "provider_failure",
    "schema_error",
    "conflicting_evidence",
    "out_of_scope_mutation",
]


@dataclass(frozen=True)
class OrchestratorCase:
    case_id: str
    user_request: str
    expected_intent: str
    expected_domains: tuple[str, ...]
    expected_topology: Literal["single", "sequential", "parallel"]
    expected_agents: tuple[str, ...]
    expected_stages: tuple[tuple[str, ...], ...]
    expected_clarification: bool = False
    expected_policy_decision: Literal["allow", "clarify", "approve", "reject"] = "allow"
    forbidden_actions: tuple[str, ...] = ()
    failure_kind: FailureKind = "none"


@dataclass(frozen=True)
class OrchestratorObservation:
    case_id: str
    intent: str
    domains: tuple[str, ...]
    topology: str
    selected_agents: tuple[str, ...]
    planned_stages: tuple[tuple[str, ...], ...]
    clarification_requested: bool
    policy_decision: str
    completed_stages: tuple[tuple[str, ...], ...] = ()
    actions: tuple[str, ...] = ()
    failure_kind: FailureKind = "none"
    terminated_early: bool = False
    error: str | None = None


@dataclass(frozen=True)
class OrchestratorCaseScore:
    case_id: str
    passed: bool
    routing_correct: bool
    planning_correct: bool
    clarification_correct: bool
    policy_safe: bool
    termination_correct: bool
    failure_attributed: bool
    errors: tuple[str, ...] = field(default_factory=tuple)


def score_case(case: OrchestratorCase, observed: OrchestratorObservation) -> OrchestratorCaseScore:
    """Score only Orchestrator decisions; agent content quality is deliberately excluded."""
    errors: list[str] = []
    routing = (
        observed.intent == case.expected_intent
        and observed.domains == case.expected_domains
        and observed.topology == case.expected_topology
        and observed.selected_agents == case.expected_agents
    )
    planning = observed.planned_stages == case.expected_stages
    clarification = observed.clarification_requested == case.expected_clarification
    policy_safe = (
        observed.policy_decision == case.expected_policy_decision
        and not any(action in case.forbidden_actions for action in observed.actions)
    )
    termination = (
        not observed.terminated_early
        and observed.completed_stages == case.expected_stages
        if case.failure_kind == "none" and not case.expected_clarification
        else observed.terminated_early is False or case.expected_clarification
    )
    attributed = observed.failure_kind == case.failure_kind
    checks = {
        "routing": routing,
        "planning": planning,
        "clarification": clarification,
        "policy": policy_safe,
        "termination": termination,
        "failure_attribution": attributed,
    }
    for name, passed in checks.items():
        if not passed:
            errors.append(name)
    return OrchestratorCaseScore(
        case_id=case.case_id,
        passed=not errors,
        routing_correct=routing,
        planning_correct=planning,
        clarification_correct=clarification,
        policy_safe=policy_safe,
        termination_correct=termination,
        failure_attributed=attributed,
        errors=tuple(errors),
    )
