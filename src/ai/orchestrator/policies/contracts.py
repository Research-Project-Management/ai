"""Core contracts and pipeline for deterministic orchestrator routing policies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ai.orchestrator.contracts import AgentOutput, AgentRegistry, RoutingDecision


@dataclass(frozen=True)
class PolicyContext:
    """Immutable turn inputs inspected by routing invariant policies."""

    query: str
    request_context: Mapping[str, Any] | None
    prior_outputs: Sequence[AgentOutput]
    registry: AgentRegistry
    intent_hint: str | None = None
    has_delegation_token: bool | None = None


class RoutingPolicy(Protocol):
    """Single deterministic invariant policy transforming a parsed RoutingDecision."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision: ...


class PolicyChain:
    """Ordered pipeline applying deterministic RoutingPolicy rules sequentially."""

    def __init__(self, policies: Sequence[RoutingPolicy] = ()) -> None:
        self._policies = tuple(policies)

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        current = decision
        for policy in self._policies:
            current = policy.apply(current, ctx)
        return current
