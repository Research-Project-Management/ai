"""Unified Pluggable Multi-Agent Harness engine with one-way shared contract dependencies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig

from ai.harness.blackboard import (
    extract_blackboard_entries,
    render_blackboard_handoff,
    render_entity_ledger_handoff,
    update_entity_ledger,
)
from ai.harness.contract_verifier import verify_turn_completion
from ai.harness.execution_governor import should_reactively_replan
from ai.harness.provenance_gate import apply_citation_provenance_gate
from ai.harness.scope_airgap import (
    DEFAULT_POLICIES,
    PolicyChain,
    PolicyContext,
    filter_authorized_registry,
    pre_route_turn,
    scrub_airgap_context,
)
from ai.shared.contracts.agent_spec import AgentOutput, RoutingDecision
from ai.shared.contracts.harness import (
    BlackboardEntry,
    HarnessProfile,
    VerificationVerdict,
)
from ai.shared.contracts.orchestration import AgentRegistry, DraftOutput
from ai.shared.contracts.session import ContextBudget, ContextCompactor, SessionSummary


class MultiAgentHarness:
    """Orthogonal control & verification plane depending strictly on `ai.shared.contracts`."""

    def __init__(
        self,
        *,
        default_profile: HarnessProfile | None = None,
        policies: PolicyChain = DEFAULT_POLICIES,
    ) -> None:
        self._default_profile = default_profile or HarnessProfile.full()
        self._policies = policies

    @property
    def default_profile(self) -> HarnessProfile:
        return self._default_profile

    def resolve_profile(self, config: RunnableConfig | Mapping[str, Any] | None) -> HarnessProfile:
        """Resolve per-run `HarnessProfile` override or fall back to `default_profile`."""
        return HarnessProfile.from_config(config, default=self._default_profile)

    async def compact_turn_history(
        self,
        compactor: ContextCompactor,
        messages: Sequence[BaseMessage],
        *,
        existing: SessionSummary | None,
        config: RunnableConfig,
        budget: ContextBudget | None = None,
    ) -> SessionSummary | None:
        """Compact older messages when execution/context governance is active."""
        if not messages or not self.resolve_profile(config).execution_governor:
            return None
        return await compactor.compact(
            messages,
            existing=existing,
            config=config,
            budget=budget,
        )

    def prepare_planner_registry(
        self,
        registry: AgentRegistry,
        request_context: Mapping[str, Any] | None,
        *,
        has_delegation_token: bool,
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> AgentRegistry:
        """Pre-filter unauthorized specialists before LLM planning to prevent wasted planner calls."""
        profile = self.resolve_profile(config)
        return filter_authorized_registry(
            registry,
            request_context,
            has_delegation_token=has_delegation_token,
            enabled=profile.scope_airgap,
        )

    def pre_route(
        self,
        ctx: PolicyContext,
        *,
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> RoutingDecision | None:
        """Resolve deterministic turns in 0ms without invoking the Supervisor LLM."""
        profile = self.resolve_profile(config)
        return pre_route_turn(ctx, scope_enabled=profile.scope_airgap)

    def intercept_plan(
        self,
        decision: RoutingDecision,
        ctx: PolicyContext,
        *,
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> tuple[RoutingDecision, bool]:
        """Enforce scope policies over a planner decision; return `(adjusted_decision, changed)`."""
        if not self.resolve_profile(config).scope_airgap:
            return decision, False
        adjusted = self._policies.apply(decision, ctx)
        return adjusted, (adjusted != decision)

    def record_round_blackboard(
        self,
        outputs: Sequence[AgentOutput],
        *,
        existing_entries: Sequence[BlackboardEntry],
        round_index: int,
        registry: AgentRegistry,
        blackboard_enabled: bool,
    ) -> list[BlackboardEntry]:
        """Extract typed Blackboard entries for newly completed specialist outputs."""
        if not blackboard_enabled or len(outputs) <= len(existing_entries):
            return []
        air_gapped = frozenset(spec.name for spec in registry.specs if spec.air_gapped)
        return extract_blackboard_entries(
            outputs,
            round_index=round_index,
            air_gapped_agents=air_gapped,
            start_offset=len(existing_entries),
        )

    def build_worker_handoff(
        self,
        entries: Sequence[BlackboardEntry],
        *,
        target_is_air_gapped: bool,
        include_prose: bool,
        blackboard_enabled: bool,
        airgap_enabled: bool,
    ) -> tuple[str, int]:
        """Project structured Blackboard handoff; return `(handoff_text, projected_id_count)`."""
        if not blackboard_enabled or not entries:
            return "", 0
        restrict = target_is_air_gapped and airgap_enabled
        visible = [e for e in entries if (not restrict or e.visibility == "public_safe")]
        projected_ids = sum(sum(len(v) for v in e.verified_ids.values()) for e in visible)
        text = render_blackboard_handoff(
            entries,
            target_is_air_gapped=restrict,
            include_prose=include_prose,
        )
        return text, (projected_ids if text else 0)

    def consolidate_turn_ledger(
        self,
        existing_ledger: Sequence[Mapping[str, Any]],
        entries: Sequence[BlackboardEntry],
        artifacts: Mapping[str, Any] | None = None,
        *,
        blackboard_enabled: bool,
    ) -> list[dict[str, Any]]:
        """Persist verified turn entities into the bounded cross-turn ledger when enabled."""
        if not blackboard_enabled:
            return [dict(item) for item in existing_ledger if isinstance(item, Mapping)]
        return update_entity_ledger(existing_ledger, entries, artifacts)

    def build_cross_turn_handoff(
        self,
        ledger: Sequence[Mapping[str, Any]],
        *,
        target_is_air_gapped: bool,
        blackboard_enabled: bool,
        airgap_enabled: bool,
    ) -> str:
        """Project prior-turn verified entities for Turn T+1 follow-up instructions."""
        if not blackboard_enabled or not ledger:
            return ""
        return render_entity_ledger_handoff(
            ledger,
            target_is_air_gapped=(target_is_air_gapped and airgap_enabled),
        )

    def project_worker_context(
        self,
        raw_context: Mapping[str, Any] | None,
        *,
        target_is_air_gapped: bool,
        airgap_enabled: bool,
    ) -> tuple[dict[str, Any], int]:
        """Scrub private workspace context for air-gapped workers; return `(ctx, scrubbed_count)`."""
        return scrub_airgap_context(
            raw_context,
            target_is_air_gapped=target_is_air_gapped,
            enabled=airgap_enabled,
        )

    def should_replan_after_round(
        self,
        *,
        prior_outputs: Sequence[AgentOutput],
        executed_rounds: Sequence[str],
        request_context: Mapping[str, Any] | None,
        registry: AgentRegistry,
        airgap_enabled: bool,
        governor_enabled: bool,
    ) -> bool:
        """Check whether completed worker outputs require reactive replanning."""
        return should_reactively_replan(
            prior_outputs=prior_outputs,
            executed_rounds=executed_rounds,
            request_context=request_context,
            registry=registry,
            airgap_enabled=airgap_enabled,
            governor_enabled=governor_enabled,
        )

    def guard_and_verify_output(
        self,
        draft: DraftOutput,
        state: Mapping[str, Any],
        *,
        registry: AgentRegistry,
        max_rounds: int,
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> tuple[DraftOutput, VerificationVerdict, int]:
        """Sanitize citation provenance & verify plan completion; return `(draft, verdict, stripped_citations)`."""
        profile = self.resolve_profile(config)
        sanitized, stripped_count = apply_citation_provenance_gate(
            draft,
            enabled=profile.provenance_gate,
        )
        verdict = verify_turn_completion(
            sanitized,
            state,
            registry=registry,
            max_rounds=max_rounds,
            enabled=profile.completion_verifier,
        )
        return sanitized, verdict, stripped_count


__all__ = ["MultiAgentHarness"]
