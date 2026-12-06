"""Routing policy enforcing backend delegation tokens for auth-gated specialists."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from ai.orchestrator.contracts import AgentName, RoutingDecision
from ai.orchestrator.policies.contracts import PolicyContext
from ai.shared.contracts.auth import get_delegation_token

_ALWAYS_AUTH_REQUIRED_AGENTS: Final[frozenset[str]] = frozenset(
    {AgentName.PROJECT, AgentName.LIBRARY}
)


def _has_inlined_file_content(request_context: Mapping[str, Any] | None) -> bool:
    if not isinstance(request_context, Mapping):
        return False
    raw = request_context.get("file_content")
    return isinstance(raw, str) and bool(raw.strip())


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

        gated_agents = (
            _ALWAYS_AUTH_REQUIRED_AGENTS
            if _has_inlined_file_content(ctx.request_context)
            else (_ALWAYS_AUTH_REQUIRED_AGENTS | {AgentName.EDITOR})
        )
        if not any(target.agent in gated_agents for target in decision.targets):
            return decision

        remaining = tuple(
            target for target in decision.targets if target.agent not in gated_agents
        )
        if remaining:
            return decision.model_copy(update={"targets": remaining})
        return RoutingDecision(
            mode="direct",
            reasoning="delegation token missing for specialist targets",
        )
