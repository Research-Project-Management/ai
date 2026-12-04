"""Web/academic search scope enforcement and CRAG web fallback policies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.orchestrator.contracts import (
    AgentName,
    AgentOutput,
    AgentRegistry,
    AgentTaskAssignment,
    RoutingDecision,
)
from ai.orchestrator.policies.contracts import PolicyContext


def has_external_web_scope(request_context: Mapping[str, Any] | None) -> bool:
    """Return True when the user explicitly enabled web search or external fetch scope."""
    if not isinstance(request_context, Mapping):
        return False
    for key in (
        "allowed_domains",
        "include_domains",
        "target_urls",
        "urls",
        "external_sources",
        "client_sources",
    ):
        val = request_context.get(key)
        if isinstance(val, list | tuple | set) and len(val) > 0:
            return True
    return bool(str(request_context.get("search_mode") or "").strip())


def should_fallback_rag_to_web(
    prior_outputs: Sequence[AgentOutput],
    request_context: Mapping[str, Any] | None,
    registry: AgentRegistry,
) -> bool:
    """Deterministic CRAG predicate: RAG abstained, web search is enabled, and web has not run."""
    if not prior_outputs or AgentName.WEB_SEARCH not in registry.names:
        return False
    if not has_external_web_scope(request_context):
        return False
    rag_abstained = any(
        out.agent == AgentName.RAG and bool(out.artifacts.get("abstained"))
        for out in prior_outputs
    )
    if not rag_abstained:
        return False
    web_already_ran = any(out.agent == AgentName.WEB_SEARCH for out in prior_outputs)
    return not web_already_ran


class ExplicitWebScopePolicy:
    """Upgrades round-1 `direct` fallback to `web_search_agent` when web/scholar scope is enabled."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        if (
            ctx.prior_outputs
            or (ctx.intent_hint or "").strip() == "direct"
            or decision.mode != "direct"
            or AgentName.WEB_SEARCH not in ctx.registry.names
            or not has_external_web_scope(ctx.request_context)
        ):
            return decision
        query = (ctx.query or "").strip()
        if not query:
            return decision
        return RoutingDecision(
            mode="delegate",
            targets=(AgentTaskAssignment(agent=AgentName.WEB_SEARCH, instruction=query),),
            needs_followup=False,
            reasoning="enforced web_search_agent because external web/scholar scope is enabled",
        )


class RagAbstainWebFallbackPolicy:
    """CRAG fallback: when RAG abstains and web scope is enabled, route once to `web_search_agent`."""

    def apply(self, decision: RoutingDecision, ctx: PolicyContext) -> RoutingDecision:
        if not should_fallback_rag_to_web(ctx.prior_outputs, ctx.request_context, ctx.registry):
            return decision
        if decision.mode == "delegate" and any(
            t.agent == AgentName.WEB_SEARCH for t in decision.targets
        ):
            return decision
        fallback_instruction = ctx.query or "Search external scholarly and web sources"
        return RoutingDecision(
            mode="delegate",
            targets=(
                AgentTaskAssignment(
                    agent=AgentName.WEB_SEARCH,
                    instruction=fallback_instruction,
                ),
            ),
            needs_followup=False,
            reasoning="CRAG fallback: workspace RAG abstained with external web scope enabled",
        )
