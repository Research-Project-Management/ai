from __future__ import annotations

from ai.orchestrator.governance.pipeline import DEFAULT_GOVERNANCE_PIPELINE
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.classification import ClassificationResult
from ai.shared.contracts.routing.decision import RouteDecision


def test_admission_is_exposed_through_the_governance_pipeline() -> None:
    classification = ClassificationResult.from_flat(
        intent="research",
        disposition="workflow",
        risk_level="write",
        confidence=0.9,
        ambiguity="low",
    )

    admitted = DEFAULT_GOVERNANCE_PIPELINE.admit(classification)

    assert admitted.constraints.requires_approval is True
    assert admitted.constraints.disposition == "human_approval"


def test_route_authorization_propagates_admission_constraints() -> None:
    classification = ClassificationResult.from_flat(
        intent="research",
        disposition="workflow",
        risk_level="destructive",
        confidence=0.9,
        ambiguity="low",
    )
    admitted = DEFAULT_GOVERNANCE_PIPELINE.admit(classification)
    route = RouteDecision(mode="answer")

    authorized = DEFAULT_GOVERNANCE_PIPELINE.authorize_route(
        route,
        execution=admitted.constraints,
        request_context=None,
        classification=classification,
        registry=AgentRegistry(),
    )

    assert authorized.requires_approval is True
    assert authorized.risk_level == "destructive"
    assert authorized.disposition == "human_approval"
