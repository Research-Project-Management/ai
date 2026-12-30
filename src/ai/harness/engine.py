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
from ai.harness.budget.governor import (
    BudgetDecision,
    BudgetPolicy,
    evaluate_budget,
)
from ai.harness.budget.tracker import RunCostTracker, TokenUsage
from ai.harness.governance.signals import ControlSignal, RunControlBus
from ai.harness.security.airgap import (
    filter_authorized_registry,
    scrub_airgap_context,
)
from ai.harness.security.approval import (
    ApprovalVerdict,
    evaluate_action_approval,
)
from ai.harness.security.guardrails import (
    detect_prompt_injection,
    redact_secrets,
)
from ai.harness.verification.contract import verify_turn_completion
from ai.harness.verification.provenance import apply_citation_provenance_gate
from ai.harness.verification.trace import RunTraceRecorder
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.harness import (
    BlackboardEntry,
    HarnessProfile,
    VerificationVerdict,
)
from ai.shared.contracts.output import DraftOutput
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.session import (
    CompactionReason,
    CompactionResult,
    ContextBudget,
    ContextCompactor,
    SessionSummary,
)


class MultiAgentHarness:
    """Orthogonal control & verification plane depending strictly on `ai.shared.contracts`."""

    def __init__(
        self,
        *,
        default_profile: HarnessProfile | None = None,
        policies: Any | None = None,
        pre_router: Any | None = None,
        round_governance: Any | None = None,
        budget_policy: BudgetPolicy | None = None,
    ) -> None:
        self._default_profile = default_profile or HarnessProfile.full()
        self._policies = policies
        self._pre_router = pre_router
        self._round_governance = round_governance
        self._budget_policy = budget_policy

    def configure_routing(
        self,
        *,
        policies: Any,
        pre_router: Any,
        round_governance: Any,
    ) -> None:
        """Inject orchestration-owned routing without coupling the harness to business modules."""
        self._policies = policies
        self._pre_router = pre_router
        self._round_governance = round_governance

    @property
    def default_profile(self) -> HarnessProfile:
        return self._default_profile

    def resolve_profile(self, config: RunnableConfig | Mapping[str, Any] | None) -> HarnessProfile:
        """Resolve per-run `HarnessProfile` override or fall back to `default_profile`."""
        return HarnessProfile.from_config(config, default=self._default_profile)

    def resolve_budget_policy(
        self,
        config: RunnableConfig | Mapping[str, Any] | None,
    ) -> BudgetPolicy | None:
        """Resolve per-run `BudgetPolicy` override or fall back to `self._budget_policy`."""
        if not isinstance(config, Mapping):
            return self._budget_policy
        configurable = config.get("configurable")
        if not isinstance(configurable, Mapping):
            return self._budget_policy
        raw = configurable.get("budget_policy")
        if raw is None:
            return self._budget_policy
        if isinstance(raw, BudgetPolicy):
            return raw
        if isinstance(raw, Mapping):
            raw_tokens = raw.get("max_tokens")
            raw_cost = raw.get("max_cost_usd")
            raw_warn = raw.get("warn_ratio", 0.8)
            return BudgetPolicy(
                max_tokens=int(raw_tokens) if raw_tokens is not None else None,
                max_cost_usd=float(raw_cost) if raw_cost is not None else None,
                warn_ratio=float(raw_warn),
            )
        return self._budget_policy

    def check_run_budget(
        self,
        usage: RunUsage | None,
        *,
        cost_usd: float = 0.0,
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> BudgetDecision:
        """Evaluate accumulated run token/USD usage against the active `BudgetPolicy`."""
        if not self.resolve_profile(config).execution_governor:
            return BudgetDecision(status="ok", allow_continue=True)
        policy = self.resolve_budget_policy(config)
        if policy is None:
            return BudgetDecision(status="ok", allow_continue=True)

        tracker = RunCostTracker()
        if usage is not None or cost_usd > 0.0:
            input_tokens = max(0, usage.input_tokens) if usage is not None else 0
            output_tokens = max(0, usage.output_tokens) if usage is not None else 0
            total_tokens = max(0, usage.total_tokens) if usage is not None else 0
            if total_tokens > input_tokens + output_tokens:
                input_tokens += total_tokens - (input_tokens + output_tokens)
            tracker.record(
                "run",
                TokenUsage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=max(0.0, float(cost_usd)),
                ),
            )
        return evaluate_budget(tracker, policy)

    async def compact_turn_history(
        self,
        compactor: ContextCompactor,
        messages: Sequence[BaseMessage],
        *,
        existing: SessionSummary | None,
        config: RunnableConfig,
        budget: ContextBudget | None = None,
        reason: CompactionReason = "threshold",
    ) -> CompactionResult:
        """Compact older messages when execution/context governance is active."""
        if not messages or not self.resolve_profile(config).execution_governor:
            return CompactionResult(reason=reason)
        return await compactor.compact(
            messages,
            existing=existing,
            config=config,
            budget=budget,
            reason=reason,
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
        ctx: Any,
        *,
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> RouteDecision | None:
        """Resolve deterministic turns in 0ms without invoking the Supervisor LLM."""
        profile = self.resolve_profile(config)
        if self._pre_router is None:
            return None
        return self._pre_router(ctx, scope_enabled=profile.scope_airgap)

    def intercept_plan(
        self,
        decision: RouteDecision,
        ctx: Any,
        *,
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> tuple[RouteDecision, bool]:
        """Enforce scope policies over a planner decision; return `(adjusted_decision, changed)`."""
        if not self.resolve_profile(config).scope_airgap:
            return decision, False
        if self._policies is None:
            return decision, False
        adjusted = self._policies.apply(decision, ctx)
        return adjusted, (adjusted != decision)

    def record_round_blackboard(
        self,
        outputs: Sequence[AgentResult],
        *,
        existing_entries: Sequence[BlackboardEntry],
        round_index: int,
        registry: AgentRegistry,
        blackboard_enabled: bool,
    ) -> list[BlackboardEntry]:
        """Extract typed Blackboard entries for newly completed specialist outputs."""
        if not blackboard_enabled or len(outputs) <= len(existing_entries):
            return []
        air_gapped = frozenset(
            agent_definition.name
            for agent_definition in registry.definitions
            if agent_definition.air_gapped
        )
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
        """Scrub private space context for air-gapped workers; return `(ctx, scrubbed_count)`."""
        return scrub_airgap_context(
            raw_context,
            target_is_air_gapped=target_is_air_gapped,
            enabled=airgap_enabled,
        )

    def is_duplicate_round(
        self,
        decision: RouteDecision,
        previous_decision: RouteDecision | None,
        *,
        remaining_stages: Sequence[Any] = (),
        verification_feedback: str = "",
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> bool:
        """Return True when execution governance detects an identical repeated delegation round."""
        if not self.resolve_profile(config).execution_governor:
            return False
        if self._round_governance is None:
            return False
        return self._round_governance.is_duplicate_delegation_round(
            decision,
            previous_decision,
            remaining_stages=remaining_stages,
            verification_feedback=verification_feedback,
        )

    def should_replan_after_round(
        self,
        *,
        prior_outputs: Sequence[AgentResult],
        executed_rounds: Sequence[str],
        request_context: Mapping[str, Any] | None,
        registry: AgentRegistry,
        airgap_enabled: bool,
        governor_enabled: bool,
    ) -> bool:
        """Check whether completed worker outputs require reactive replanning."""
        if self._round_governance is None:
            return False
        return self._round_governance.should_reactively_replan(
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
        if profile.scope_airgap:
            scrubbed = redact_secrets(sanitized.content)
            if scrubbed != sanitized.content:
                sanitized = sanitized.model_copy(update={"content": scrubbed})
        verdict = verify_turn_completion(
            sanitized,
            state,
            registry=registry,
            max_rounds=max_rounds,
            enabled=profile.completion_verifier,
        )
        return sanitized, verdict, stripped_count

    def screen_input_text(
        self,
        text: str,
        *,
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> tuple[str, ...]:
        """Detect prompt-injection patterns in `text` when the security pillar is active."""
        if not self.resolve_profile(config).scope_airgap:
            return ()
        return detect_prompt_injection(text)

    def scrub_output_secrets(
        self,
        text: str,
        *,
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> str:
        """Redact credential and token patterns from `text` when the security pillar is active."""
        if not self.resolve_profile(config).scope_airgap:
            return text
        return redact_secrets(text)

    def evaluate_action_risk(
        self,
        *,
        risk_tier: str,
        default_policy: str = "destructive",
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> ApprovalVerdict:
        """Evaluate whether a tool action may proceed, requires HITL confirmation, or is blocked."""
        return evaluate_action_approval(
            risk_tier=risk_tier,
            default_policy=default_policy,
            enabled=self.resolve_profile(config).scope_airgap,
        )

    def create_control_bus(self) -> RunControlBus:
        """Create a fresh per-run `RunControlBus` for broadcasting halt/cancel control signals."""
        return RunControlBus()

    def evaluate_halt_signal(
        self,
        bus: RunControlBus | None,
        *,
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> ControlSignal | None:
        """Return the active halt `ControlSignal` when `bus` is halted and execution governance is active."""
        if bus is None or not bus.is_halted or not self.resolve_profile(config).execution_governor:
            return None
        return bus.latest_signal

    def create_run_trace(
        self,
        *,
        run_id: str = "",
        config: RunnableConfig | Mapping[str, Any] | None = None,
    ) -> RunTraceRecorder:
        """Create a per-run `RunTraceRecorder` bound to the resolved `HarnessProfile`."""
        profile = self.resolve_profile(config)
        return RunTraceRecorder(run_id=run_id, profile_name=profile.name)


__all__ = ["MultiAgentHarness"]
