"""Dependency-injected node container for the orchestrator control plane."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Send

from ai.harness.engine import MultiAgentHarness
from ai.harness.governance.policy import (
    DEFAULT_POLICIES,
    PolicyChain,
)
from ai.orchestrator.composition import OrchestratorExtensions
from ai.orchestrator.context.compaction import NullCompactor
from ai.orchestrator.context.planner import ContextPlanner
from ai.orchestrator.governance.lifecycle import execution_event
from ai.orchestrator.pipeline.classifier.classify_node import (
    classify as classify_pipeline,
)
from ai.orchestrator.pipeline.classifier.context_plan import plan_context as plan_context_node
from ai.orchestrator.pipeline.classifier.semantic import SemanticClassifier
from ai.orchestrator.pipeline.executor.direct import (
    DirectNodeRunner,
    route_after_direct,
)
from ai.orchestrator.pipeline.executor.invoker import OverflowResilientInvoker
from ai.orchestrator.pipeline.initializer import initialize
from ai.orchestrator.pipeline.planner.fast_route import fast_route, materialize_plan
from ai.orchestrator.pipeline.planner.plan_node import supervise as plan_supervisor
from ai.orchestrator.pipeline.planner.validate_plan import coordinate
from ai.orchestrator.pipeline.specialist import SpecialistNodeRunner
from ai.orchestrator.pipeline.synthesizer.synthesize_node import (
    synthesize as synthesize_output,
)
from ai.orchestrator.pipeline.termination import (
    dispatch_from_supervisor,
    route_after_validation,
)
from ai.orchestrator.pipeline.termination import (
    route_after_round as route_after_round_node,
)
from ai.orchestrator.pipeline.termination import (
    terminate as terminate_node,
)
from ai.orchestrator.pipeline.validator import validate as validate_output
from ai.orchestrator.runtime.round import resolve_active_profile
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.context_policy import ContextWindowPolicy
from ai.shared.contracts.control_plane import (
    ContextCompactionMode,
    ContextPlanningMode,
    ContextSelectionMode,
    CoordinatorMode,
    FanoutMode,
    ReplanMode,
)
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.contracts.output import OutputGuard
from ai.shared.contracts.routing.planner import RoutePlanner
from ai.shared.contracts.session import ContextCompactor
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.factory import ChatRunnable
from ai.shared.resilience.metrics import ClassificationMetrics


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
        default_llm: ChatRunnable | None = None,
        llm: ChatRunnable | None = None,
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
        classification_metrics: ClassificationMetrics | None = None,
        semantic_classifier: SemanticClassifier | None = None,
        context_planner: ContextPlanner | None = None,
        context_planning_mode: ContextPlanningMode = "adaptive",
        context_compaction_mode: ContextCompactionMode = "enabled",
        context_selection_mode: ContextSelectionMode = "scoped",
        coordinator_mode: CoordinatorMode = "validated",
        fanout_mode: FanoutMode = "planned",
        replan_mode: ReplanMode = "enabled",
    ) -> None:
        # Legacy `llm` is the primary response model when both names are supplied.
        active_llm = llm or default_llm
        if active_llm is None:
            raise ValueError("default_llm or legacy llm is required")
        fast_llm = default_llm or active_llm
        self._llm = active_llm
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
        self._compactor: ContextCompactor = (
            (compactor or NullCompactor())
            if context_compaction_mode == "enabled"
            else NullCompactor()
        )
        self._harness: MultiAgentHarness = harness or MultiAgentHarness(policies=policies)
        self._invoker = OverflowResilientInvoker(
            llm=active_llm,
            context_policy=context_policy,
            compactor=self._compactor,
        )
        self._fast_invoker = self._invoker
        if fast_llm is not active_llm:
            self._fast_invoker = OverflowResilientInvoker(
                llm=fast_llm,
                context_policy=context_policy,
                compactor=self._compactor,
            )
        ext = extensions or OrchestratorExtensions()
        self._store = store if store is not None else ext.store
        self._space_memory = space_memory if space_memory is not None else ext.space_memory
        self._skill_registry = skill_registry if skill_registry is not None else ext.skill_registry
        self._classification_metrics = classification_metrics
        self._semantic_classifier = semantic_classifier
        self._context_planner = context_planner
        self._context_planning_mode: ContextPlanningMode = context_planning_mode
        self._context_compaction_mode: ContextCompactionMode = context_compaction_mode
        self._coordinator_mode: CoordinatorMode = coordinator_mode
        self._fanout_mode: FanoutMode = fanout_mode
        self._replan_mode: ReplanMode = replan_mode
        self._direct = DirectNodeRunner(
            invoker=self._invoker,
            fast_invoker=self._fast_invoker,
            has_blocking_guards=self._has_blocking_guards,
            space_memory=self._space_memory,
            skill_registry=self._skill_registry,
        )
        self._specialist = SpecialistNodeRunner(
            registry=self._registry,
            harness=self._harness,
            max_rounds=self._max_rounds,
            max_turn_tokens=self._max_turn_tokens,
            context_selection_mode=context_selection_mode,
        )

    @property
    def has_blocking_guards(self) -> bool:
        return self._has_blocking_guards

    async def initialize(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        return await initialize(self, state, config)

    async def classify(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        """Classify input, apply admission policy, and plan bounded context."""
        classify_updates = await classify_pipeline(
            state,
            config,
            self._classification_metrics,
            self._semantic_classifier,
        )
        classified_state = cast(WorkflowState, {**state, **classify_updates})
        context_updates = await plan_context_node(
            classified_state,
            config,
            planner=self._context_planner,
            mode=self._context_planning_mode,
        )
        return {**classify_updates, **context_updates}

    def _active_profile(
        self,
        state: WorkflowState,
        config: RunnableConfig | None = None,
    ) -> HarnessProfile:
        return resolve_active_profile(self._harness, state, config)

    async def supervise(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        """Resolve fast-path routing or invoke LLM planning, then validate delegation."""
        is_initial = (
            state.get("routing_decision") is None
            and not str(state.get("verification_feedback") or "").strip()
        )
        prior_gov_events: list[Any] = []
        plan_input_state = state
        select_updates: dict[str, Any] = {}
        if is_initial:
            profile = self._active_profile(state, config)
            select_updates = fast_route(
                state=state,
                config=config,
                harness=self._harness,
                registry=self._registry,
                profile=profile,
            )
            prior_gov_events = list(select_updates.get("governance_events") or ())
            selected_state = cast(WorkflowState, {**state, **select_updates})
            if selected_state.get("routing_decision") is not None:
                materialized = materialize_plan(selected_state)
                planned_state = cast(WorkflowState, {**selected_state, **materialized})
                coord_updates = coordinate(planned_state, mode=self._coordinator_mode)
                final_state = cast(WorkflowState, {**planned_state, **coord_updates})
                return {
                    **select_updates,
                    **materialized,
                    **coord_updates,
                    "governance_events": [*prior_gov_events, execution_event(final_state)],
                }
            plan_input_state = selected_state

        classification = state.get("classification_result")
        pre_route_already_ran = is_initial and not (
            classification is not None and classification.execution.execution_mode == "delegate"
        )
        plan_updates = await plan_supervisor(
            self,
            plan_input_state,
            config,
            skip_pre_route=pre_route_already_ran,
        )
        planned_state = cast(WorkflowState, {**plan_input_state, **plan_updates})
        coord_updates = coordinate(planned_state, mode=self._coordinator_mode)
        final_state = cast(WorkflowState, {**planned_state, **coord_updates})
        combined: dict[str, Any] = {
            **select_updates,
            **plan_updates,
            **coord_updates,
            "governance_events": [
                *prior_gov_events,
                *(plan_updates.get("governance_events") or ()),
                execution_event(final_state),
            ],
        }
        return combined

    def dispatch_from_supervisor(self, state: WorkflowState) -> str | list[Send]:
        """Dispatch validated specialist slices or route to direct/synthesizer."""
        return dispatch_from_supervisor(
            state,
            specialist=self._specialist,
            harness=self._harness,
            fanout_mode=self._fanout_mode,
        )

    async def terminate(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        """Synchronization barrier recording structured Blackboard entries and worker telemetry."""
        return await terminate_node(
            state, config, specialist=self._specialist, harness=self._harness
        )

    def route_after_round(self, state: WorkflowState) -> str:
        """Continue to next supervisor round on planned follow-up or reactive failure/fallback."""
        return route_after_round_node(
            state,
            specialist=self._specialist,
            harness=self._harness,
            replan_mode=self._replan_mode,
        )

    async def direct(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        """Generate a direct chat answer or emit pending direct tool calls."""
        return await self._direct.respond(state, config)

    def route_after_direct(self, state: WorkflowState) -> str:
        """Route to direct tools when calls are pending."""
        return route_after_direct(state)

    async def direct_tools(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        """Execute direct tool calls in an isolated node so `interrupt()` never replays the LLM."""
        return await self._direct.execute_tools(state, config)

    async def synthesizer(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        return await synthesize_output(self, state, config)

    async def validate(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        return await validate_output(self, state, config)

    def route_after_validation(self, state: WorkflowState) -> str:
        """Route back to the supervisor when validation requests self-correction."""
        return route_after_validation(state, registry=self._registry)


__all__ = [
    "RootGraphNodes",
    "has_blocking_output_guards",
]
