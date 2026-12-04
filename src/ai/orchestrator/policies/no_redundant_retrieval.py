"""Routing policy preventing redundant re-dispatch of abstained retrieval agents."""

from __future__ import annotations

from ai.orchestrator.contracts import AgentName, RoutingDecision
from ai.orchestrator.policies.contracts import PolicyContext

_SELF_RETRYING_AGENTS = frozenset({AgentName.RAG, AgentName.WEB_SEARCH})


class NoRedundantRetrievalPolicy:
    """Prevents re-dispatching self-retrying retrieval agents that already abstained in a prior round."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        if decision.mode != "delegate" or not decision.targets or not ctx.prior_outputs:
            return decision
        abstained_agents = {
            out.agent
            for out in ctx.prior_outputs
            if out.agent in _SELF_RETRYING_AGENTS and bool(out.artifacts.get("abstained"))
        }
        if not abstained_agents:
            return decision
        remaining = tuple(t for t in decision.targets if t.agent not in abstained_agents)
        if len(remaining) == len(decision.targets):
            return decision
        if remaining:
            return decision.model_copy(update={"targets": remaining})
        return RoutingDecision(
            mode="synthesize",
            reasoning="retrieval agent already abstained after internal retries",
        )
