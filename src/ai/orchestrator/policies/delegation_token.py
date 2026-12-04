"""Routing policy enforcing backend delegation tokens for auth-gated specialists."""

from __future__ import annotations

from typing import Final

from ai.orchestrator.contracts import AgentName, AgentTaskAssignment, RoutingDecision
from ai.orchestrator.policies.contracts import PolicyContext
from ai.shared.contracts.auth import get_delegation_token

_DELEGATION_REQUIRED_AGENTS: Final[frozenset[str]] = frozenset(
    {AgentName.PROJECT, AgentName.LIBRARY}
)


class DelegationTokenPolicy:
    """Drops backend-auth-gated specialists when no user delegation token is active."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        has_token = (
            ctx.has_delegation_token
            if ctx.has_delegation_token is not None
            else bool(get_delegation_token())
        )
        if decision.mode != "delegate" or not decision.targets or has_token:
            return decision
        if not any(target.agent in _DELEGATION_REQUIRED_AGENTS for target in decision.targets):
            return decision

        remaining = tuple(
            target for target in decision.targets if target.agent not in _DELEGATION_REQUIRED_AGENTS
        )
        if remaining:
            return decision.model_copy(update={"targets": remaining})
        if AgentName.RAG in ctx.registry.names:
            fallback_instruction = ctx.query or "Answer using space knowledge"
            return decision.model_copy(
                update={
                    "targets": (
                        AgentTaskAssignment(agent=AgentName.RAG, instruction=fallback_instruction),
                    ),
                    "needs_followup": False,
                }
            )
        return RoutingDecision(
            mode="direct",
            reasoning="delegation token missing for specialist targets",
        )
