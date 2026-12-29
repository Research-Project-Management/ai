"""Deterministic precondition checks for specialist route eligibility."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ai.shared.contracts.agents.registry import AgentName, AgentRegistry
from ai.shared.contracts.classification import ClassificationResult
from ai.shared.contracts.routing.decision import RouteDecision


def _has_agent(decision: RouteDecision, agent: AgentName) -> bool:
    return any(target.agent == agent for target in decision.targets)


def _replace_agent(
    decision: RouteDecision, *, source: AgentName, target: AgentName
) -> RouteDecision:
    assignments = tuple(
        assignment.model_copy(update={"agent": target})
        if assignment.agent == source
        else assignment
        for assignment in decision.targets
    )
    return decision.model_copy(
        update={
            "targets": assignments,
            "reasoning": f"{decision.reasoning}; {source.value} blocked: corpus unavailable; routed to {target.value}",
        }
    )


def enforce_route_eligibility(
    decision: RouteDecision,
    *,
    request_context: Mapping[str, Any] | None,
    classification: ClassificationResult | None,
    registry: AgentRegistry,
) -> RouteDecision:
    """Prevent RAG execution when the selected Space has no indexed corpus.

    The readiness fact is computed by the API seam and passed in request context;
    this module only applies the business invariant and never calls storage.
    """
    if not _has_agent(decision, AgentName.RAG):
        return decision
    # Older callers and isolated graph tests may not provide a readiness fact.
    # Absence is not the same as an authoritative negative result: preserve the
    # planner's route and let the RAG agent return a typed empty/unavailable
    # outcome.  An explicit `None` still means the readiness probe failed and
    # must remain fail-closed for grounded requests.
    if not isinstance(request_context, Mapping) or "corpus_ready" not in request_context:
        return decision
    if request_context.get("corpus_ready") is True:
        return decision

    scope = str(request_context.get("evidence_scope") or "").strip().lower()
    requires_evidence = bool(classification and classification.constraints.requires_evidence)
    if (
        scope != "space"
        and AgentName.WEB_SEARCH in registry.names
        and (requires_evidence or scope == "web")
    ):
        return _replace_agent(decision, source=AgentName.RAG, target=AgentName.WEB_SEARCH)

    return decision.model_copy(
        update={
            "mode": "answer",
            "disposition": "clarify" if scope == "space" or requires_evidence else "answer",
            "targets": (),
            "reasoning": (
                f"{decision.reasoning}; rag_agent blocked: corpus unavailable"
                + (
                    "; attach or index a Space document"
                    if scope == "space"
                    else "; use answer response"
                )
            ),
        }
    )


__all__ = ["enforce_route_eligibility"]
