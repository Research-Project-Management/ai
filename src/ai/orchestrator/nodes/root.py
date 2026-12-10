"""Node container encapsulating Supervisor, Synthesizer, Direct, and Guard nodes."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Send

from ai.harness.engine import MultiAgentHarness
from ai.harness.governance.governor import format_round_signature
from ai.harness.governance.policy import (
    DEFAULT_POLICIES,
    PolicyChain,
    PolicyContext,
)
from ai.orchestrator.context.compaction import NullCompactor
from ai.orchestrator.context.curator import persist_curated_memories
from ai.orchestrator.context.policy import resolve_turn_budget
from ai.orchestrator.guards import CitationIntegrityGuard
from ai.orchestrator.nodes.direct import (
    DirectNodeRunner,
    route_after_direct,
)
from ai.orchestrator.nodes.direct_tools import resolve_space_id
from ai.orchestrator.nodes.invoker import OverflowResilientInvoker
from ai.orchestrator.nodes.specialist import SpecialistNodeRunner
from ai.orchestrator.planning.conflicts import find_output_conflicts
from ai.orchestrator.planning.delegation import build_delegation_plan
from ai.orchestrator.planning.planner import advance_planned_stages, latest_user_query
from ai.orchestrator.planning.synthesis import merge_specialist_artifacts, prepare_synthesis_bundle
from ai.shared.contracts.agent_spec import (
    RESET_AGENT_OUTPUTS,
    RESET_BLACKBOARD,
    RESET_HARNESS_TELEMETRY,
    RESET_RUN_USAGE,
    RootState,
    RoutingDecision,
)
from ai.shared.contracts.auth import get_delegation_token
from ai.shared.contracts.citations import select_indexed_citations
from ai.shared.contracts.harness import HarnessProfile, HarnessTelemetry
from ai.shared.contracts.interaction import PlanState
from ai.shared.contracts.memory import SpaceMemory, memory_to_prompt_dict
from ai.shared.contracts.orchestration import (
    AgentRegistry,
    ContextWindowPolicy,
    DraftOutput,
    OutputGuard,
    RoutePlanner,
)
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.session import ContextCompactor, SessionSummary
from ai.shared.extensions.mcp import McpWorkspaceRegistry
from ai.shared.extensions.presets import PresetRegistry
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text, strip_reasoning, with_nostream

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrchestratorExtensions:
    """Optional runtime extensions shared across root orchestrator nodes."""

    store: BaseStore | None = None
    space_memory: SpaceMemory | None = None
    skill_registry: SkillRegistry = field(default_factory=SkillRegistry)
    preset_registry: PresetRegistry = field(default_factory=PresetRegistry)
    mcp_registry: McpWorkspaceRegistry = field(default_factory=McpWorkspaceRegistry)
    http_client: httpx.AsyncClient | None = None


def has_blocking_output_guards(output_guards: Sequence[OutputGuard]) -> bool:
    """Return True when any configured output guard does not support live token streaming."""
    return any(
        not bool(getattr(guard, "supports_live_streaming", False)) for guard in output_guards
    )


class RootGraphNodes:
    """Testable DI node suite wired by `build_root_graph`."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        fast_llm: ChatRunnable | None = None,
        registry: AgentRegistry,
        planner: RoutePlanner,
        context_policy: ContextWindowPolicy,
        output_guards: Sequence[OutputGuard],
        max_rounds: int,
        max_turn_tokens: int | None = None,
        has_blocking_guards: bool | None = None,
        policies: PolicyChain = DEFAULT_POLICIES,
        compactor: ContextCompactor | None = None,
        harness: MultiAgentHarness | None = None,
        extensions: OrchestratorExtensions | None = None,
        store: BaseStore | None = None,
        space_memory: SpaceMemory | None = None,
        skill_registry: SkillRegistry | None = None,
        preset_registry: PresetRegistry | None = None,
        mcp_registry: McpWorkspaceRegistry | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._planner = planner
        self._context_policy = context_policy
        self._output_guards = tuple(output_guards)
        self._has_blocking_guards = (
            has_blocking_guards
            if has_blocking_guards is not None
            else has_blocking_output_guards(self._output_guards)
        )
        self._max_rounds = max_rounds
        self._max_turn_tokens = max_turn_tokens
        self._policies = policies
        self._compactor: ContextCompactor = compactor or NullCompactor()
        self._harness: MultiAgentHarness = harness or MultiAgentHarness(policies=policies)
        self._invoker = OverflowResilientInvoker(
            llm=llm,
            context_policy=context_policy,
            compactor=self._compactor,
        )
        self._fast_invoker = (
            OverflowResilientInvoker(
                llm=fast_llm,
                context_policy=context_policy,
                compactor=self._compactor,
            )
            if fast_llm is not None
            else self._invoker
        )
        ext = extensions or OrchestratorExtensions()
        self._store = store if store is not None else ext.store
        self._space_memory = space_memory if space_memory is not None else ext.space_memory
        self._skill_registry = skill_registry if skill_registry is not None else ext.skill_registry
        self._preset_registry = (
            preset_registry if preset_registry is not None else ext.preset_registry
        )
        self._mcp_registry = mcp_registry if mcp_registry is not None else ext.mcp_registry
        self._http_client = http_client if http_client is not None else ext.http_client
        self._direct = DirectNodeRunner(
            invoker=self._invoker,
            fast_invoker=self._fast_invoker,
            has_blocking_guards=self._has_blocking_guards,
            space_memory=self._space_memory,
            skill_registry=self._skill_registry,
            preset_registry=self._preset_registry,
            mcp_registry=self._mcp_registry,
            http_client=self._http_client,
        )
        self._specialist = SpecialistNodeRunner(
            registry=self._registry,
            harness=self._harness,
            max_rounds=self._max_rounds,
            max_turn_tokens=self._max_turn_tokens,
        )

    @property
    def has_blocking_guards(self) -> bool:
        return self._has_blocking_guards

    async def turn_init(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Reset transient turn accumulators and optionally enrich workspace preferences & MCP."""
        thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
        self._direct.invalidate_thread(thread_id)

        profile = self._harness.resolve_profile(config)
        updates: dict[str, Any] = {
            "agent_outputs": RESET_AGENT_OUTPUTS,
            "blackboard": RESET_BLACKBOARD,
            "harness_telemetry": RESET_HARNESS_TELEMETRY,
            "harness_profile": profile,
            "peer_findings_enabled": profile.handoff_blackboard,
            "supervisor_delegated": False,
            "verification_feedback": "",
            "verification_retries": 0,
            "citations": [],
            "artifacts": {},
            "usage": RESET_RUN_USAGE,
            "final_response": "",
            "round_count": 0,
            "plan_summary": "",
            "remaining_stages": [],
            "delegation_plan": None,
            "executed_rounds": [],
            "todos": [],
            "direct_tool_round": 0,
            "direct_tool_messages": [],
        }
        raw_req_ctx = state.get("context") or {}
        if isinstance(raw_req_ctx, dict) and isinstance(raw_req_ctx.get("plan_mode"), bool):
            prev_plan = state.get("plan_state") or PlanState()
            updates["plan_state"] = prev_plan.with_active(bool(raw_req_ctx["plan_mode"]))
        space_id = resolve_space_id(state, config)
        if space_id and self._store is not None:
            try:
                await self._mcp_registry.ahydrate_space(space_id)
            except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                logger.warning("Workspace MCP hydration skipped for %s: %s", space_id, exc)
        if space_id and self._space_memory is not None:
            raw_ctx = dict(state.get("context") or {})
            if "workspace_memory" not in raw_ctx:
                try:
                    entries = await self._space_memory.list(space_id, limit=12)
                    if entries:
                        raw_ctx["workspace_memory"] = memory_to_prompt_dict(entries)
                        updates["context"] = raw_ctx
                except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                    logger.debug("Long-term store preference lookup skipped: %s", exc)

        messages = state.get("messages") or ()
        if messages:
            next_summary = await self._harness.compact_turn_history(
                self._compactor,
                messages,
                existing=state.get("session_summary"),
                config=config,
                budget=resolve_turn_budget(state),
            )
            if next_summary is not None:
                updates["session_summary"] = next_summary
        return updates

    def _active_profile(
        self,
        state: RootState,
        config: RunnableConfig | None = None,
    ) -> HarnessProfile:
        if config is not None:
            return self._harness.resolve_profile(config)
        stored = state.get("harness_profile")
        if isinstance(stored, HarnessProfile):
            return stored
        if isinstance(stored, dict):
            return HarnessProfile.model_validate(stored)
        return self._harness.default_profile

    async def supervisor(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Plan round routing via zero-LLM pre-router or Supervisor `RoutePlanner`."""
        profile = self._active_profile(state, config)
        current_round = state.get("round_count", 0) + 1
        hint = (state.get("intent_hint") or "").strip()
        latest_query = latest_user_query(state.get("messages", []))
        req_ctx = state.get("context")
        prior_outputs = state.get("agent_outputs", [])
        has_token = bool(get_delegation_token())
        router_usage = RunUsage()

        budget_decision = self._harness.check_run_budget(state.get("usage"), config=config)
        if not budget_decision.allow_continue:
            prev_rounds = list(state.get("executed_rounds") or [])
            route = "->".join(prev_rounds) if prev_rounds else "direct"
            return {
                "round_count": current_round,
                "routing_decision": RoutingDecision(
                    mode="synthesize" if prior_outputs else "direct",
                    reasoning=f"run budget exceeded: {budget_decision.reason}",
                ),
                "plan_summary": state.get("plan_summary", ""),
                "remaining_stages": (),
                "executed_rounds": prev_rounds,
                "route": route,
                "harness_profile": profile,
                "peer_findings_enabled": profile.handoff_blackboard,
                "supervisor_delegated": False,
                "verification_feedback": "",
                "harness_telemetry": HarnessTelemetry(
                    llm_hops=0,
                    pre_route_bypasses=1,
                    policy_adjustments=0,
                ),
            }

        authorized_registry = self._harness.prepare_planner_registry(
            self._registry,
            req_ctx,
            has_delegation_token=has_token,
            config=config,
        )
        policy_ctx = PolicyContext(
            query=latest_query,
            request_context=req_ctx,
            prior_outputs=prior_outputs,
            registry=authorized_registry,
            intent_hint=hint or None,
            has_delegation_token=has_token,
        )

        pre_routed = self._harness.pre_route(policy_ctx, config=config)
        llm_hops = 0
        pre_bypasses = 0
        policy_adjusted = 0
        used_supervisor_llm = False

        if pre_routed is not None:
            decision = pre_routed
            pre_bypasses = 1
        else:
            planner_state = {**state, "round_count": current_round}
            decision, router_usage = await self._planner.plan(
                planner_state,
                authorized_registry,
                config,
            )
            llm_hops = 1
            used_supervisor_llm = True

        decision, was_adjusted = self._harness.intercept_plan(
            decision,
            policy_ctx,
            config=config,
        )
        if was_adjusted:
            policy_adjusted = 1

        prev_rounds = list(state.get("executed_rounds") or [])
        prior_remaining = state.get("remaining_stages") or ()
        prev_decision = state.get("routing_decision")
        if decision.mode == "delegate" and decision.targets:
            if self._harness.is_duplicate_round(
                decision,
                prev_decision,
                remaining_stages=prior_remaining,
                verification_feedback=str(state.get("verification_feedback") or ""),
                config=config,
            ):
                decision = RoutingDecision(
                    mode="synthesize",
                    reasoning="identical specialist assignment already executed; synthesizing",
                )
            else:
                prev_rounds.append(format_round_signature(decision.targets))
        route = "->".join(prev_rounds) if prev_rounds else "direct"
        plan_summary = decision.plan_summary or state.get("plan_summary", "")
        remaining_stages = advance_planned_stages(
            decision=decision,
            prior_remaining=state.get("remaining_stages") or (),
        )
        delegation_plan = build_delegation_plan(decision, objective=latest_query)

        updates: dict[str, Any] = {
            "round_count": current_round,
            "routing_decision": decision,
            "plan_summary": plan_summary,
            "remaining_stages": remaining_stages,
            "delegation_plan": delegation_plan.model_dump(mode="json") if delegation_plan else None,
            "executed_rounds": prev_rounds,
            "route": route,
            "harness_profile": profile,
            "peer_findings_enabled": profile.handoff_blackboard,
            "supervisor_delegated": used_supervisor_llm and not was_adjusted,
            "verification_feedback": "",
            "harness_telemetry": HarnessTelemetry(
                llm_hops=llm_hops,
                pre_route_bypasses=pre_bypasses,
                policy_adjustments=policy_adjusted,
            ),
        }
        if (
            router_usage.total_tokens > 0
            or router_usage.input_tokens > 0
            or router_usage.output_tokens > 0
        ):
            updates["usage"] = router_usage
        return updates

    def dispatch_from_supervisor(self, state: RootState) -> str | list[Send]:
        """Fan out Send commands to selected specialist slices, or route to direct/synthesizer."""
        return self._specialist.dispatch(state, self._active_profile(state))

    async def round_gate(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Synchronization barrier recording structured Blackboard entries and worker telemetry."""
        return self._specialist.round_gate(state, self._active_profile(state, config))

    def route_after_round(self, state: RootState) -> str:
        """Continue to next supervisor round on planned follow-up or reactive failure/fallback."""
        return self._specialist.route_after_round(state, self._active_profile(state))

    async def direct_respond(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Generate a direct chat answer (or emit pending tool calls for `direct_tools`)."""
        return await self._direct.respond(state, config)

    def route_after_direct(self, state: RootState) -> str:
        """Route to `direct_tools` when `direct_respond` emitted pending tool calls."""
        return route_after_direct(state)

    async def direct_tools(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Execute direct tool calls in an isolated node so `interrupt()` never replays the LLM."""
        return await self._direct.execute_tools(state, config)

    async def synthesizer(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Aggregate specialist outputs and synthesize the final cited response."""
        outputs = state.get("agent_outputs", [])
        merged_artifacts = merge_specialist_artifacts(outputs)
        conflicts = find_output_conflicts(outputs)
        if conflicts:
            merged_artifacts["output_conflicts"] = list(conflicts)

        # Pre-check closed-loop completion verifier before invoking LLM synthesis to avoid streaming
        # an incomplete partial answer when a corrective round will be scheduled.
        pre_draft = DraftOutput(
            content="",
            citations=(),
            artifacts=merged_artifacts,
            agent_outputs=tuple(outputs),
        )
        _, pre_verdict, _ = self._harness.guard_and_verify_output(
            pre_draft,
            state,
            registry=self._registry,
            max_rounds=self._max_rounds,
            config=config,
        )
        if pre_verdict.should_replan and not self._registry.is_empty:
            return {
                "final_response": "",
                "citations": [],
                "artifacts": merged_artifacts,
                "usage": RunUsage(),
            }

        turn_usage = RunUsage()
        forced_summary: SessionSummary | None = None
        synth_llm_hops = 0
        if (
            len(outputs) == 1
            and outputs[0].is_final
            and outputs[0].status == "ok"
            and outputs[0].content.strip()
        ):
            content = outputs[0].content
            merged_citations = list(outputs[0].citations)
        else:
            synth_prompt, merged_citations = prepare_synthesis_bundle(outputs)
            call_cfg = with_nostream(config) if self._has_blocking_guards else config
            response, turn_usage, forced_summary = await self._invoker.invoke(
                state=state,
                config=config,
                system_prompt=synth_prompt,
                call_cfg=call_cfg,
                budget=resolve_turn_budget(state),
            )
            synth_llm_hops = 1
            content = strip_reasoning(extract_text(response.content))
            profile = self._active_profile(state, config)
            if profile.provenance_gate:
                merged_citations = select_indexed_citations(
                    content,
                    merged_citations,
                    allow_legacy_fallback=False,
                )

        updates: dict[str, Any] = {
            "final_response": content,
            "citations": merged_citations,
            "artifacts": merged_artifacts,
            "usage": turn_usage,
        }
        if synth_llm_hops > 0:
            updates["harness_telemetry"] = HarnessTelemetry(llm_hops=synth_llm_hops)
        if forced_summary is not None:
            updates["session_summary"] = forced_summary
        return updates

    async def output_guard(self, state: RootState, config: RunnableConfig) -> dict[str, Any]:
        """Run Harness provenance/completion verification and custom `OutputGuard` validators."""
        draft = DraftOutput(
            content=state.get("final_response", ""),
            citations=tuple(state.get("citations") or ()),
            artifacts=dict(state.get("artifacts") or {}),
            agent_outputs=tuple(state.get("agent_outputs") or ()),
        )
        draft, verdict, stripped_citations = self._harness.guard_and_verify_output(
            draft,
            state,
            registry=self._registry,
            max_rounds=self._max_rounds,
            config=config,
        )
        for guard in self._output_guards:
            if isinstance(guard, CitationIntegrityGuard):
                continue
            draft = await guard.validate(draft, state, config)

        if verdict.should_replan and not self._registry.is_empty:
            return {
                "verification_feedback": verdict.feedback,
                "verification_retries": int(state.get("verification_retries", 0)) + 1,
                "artifacts": dict(draft.artifacts),
                "harness_telemetry": HarnessTelemetry(
                    phantom_citations_stripped=stripped_citations,
                    verifier_replans=1,
                ),
            }

        profile = self._active_profile(state, config)
        consolidated_ledger = self._harness.consolidate_turn_ledger(
            state.get("entity_ledger") or (),
            state.get("blackboard") or (),
            draft.artifacts,
            blackboard_enabled=profile.handoff_blackboard,
        )
        space_id = resolve_space_id(state, config)
        if self._space_memory is not None and space_id and profile.handoff_blackboard:
            await persist_curated_memories(
                self._space_memory,
                space_id=space_id,
                blackboard=state.get("blackboard") or (),
                entity_ledger=consolidated_ledger,
            )
        out_updates: dict[str, Any] = {
            "messages": [AIMessage(content=draft.content)],
            "final_response": draft.content,
            "citations": list(draft.citations),
            "artifacts": dict(draft.artifacts),
            "verification_feedback": "",
        }
        if consolidated_ledger:
            out_updates["entity_ledger"] = consolidated_ledger
        if stripped_citations > 0:
            out_updates["harness_telemetry"] = HarnessTelemetry(
                phantom_citations_stripped=stripped_citations
            )
        return out_updates

    def route_after_output_guard(self, state: RootState) -> str:
        """Route back to `supervisor` when the completion verifier requests self-correction."""
        if not self._registry.is_empty and str(state.get("verification_feedback") or "").strip():
            return "supervisor"
        return "end"


__all__ = [
    "OrchestratorExtensions",
    "RootGraphNodes",
    "has_blocking_output_guards",
]
