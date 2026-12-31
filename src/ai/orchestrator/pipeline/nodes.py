"""Dependency-injected node container for the orchestrator control plane."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Send

from ai.harness.engine import MultiAgentHarness
from ai.observability.metrics import ClassificationMetrics
from ai.orchestrator.composition import OrchestratorExtensions
from ai.orchestrator.context.history.compact import NullCompactor
from ai.orchestrator.context.planner import ContextPlanner
from ai.orchestrator.governance.routing import (
    DEFAULT_POLICIES,
    PolicyChain,
    pre_route_turn,
)
from ai.orchestrator.governance.run import GovernanceRun
from ai.orchestrator.pipeline.classifier.classify_node import (
    classify as classify_pipeline,
)
from ai.orchestrator.pipeline.classifier.semantic import SemanticClassifier
from ai.orchestrator.pipeline.execution import ExecutionDispatcher
from ai.orchestrator.pipeline.execution.agent_runner import AgentRunner
from ai.orchestrator.pipeline.execution.profile import resolve_active_profile
from ai.orchestrator.pipeline.execution.round_joiner import join_round as join_round_node
from ai.orchestrator.pipeline.execution.round_joiner import (
    route_after_round as route_after_round_node,
)
from ai.orchestrator.pipeline.execution.round_joiner import route_after_validation
from ai.orchestrator.pipeline.execution.runners.answer import (
    AnswerRunner,
    route_after_answer,
)
from ai.orchestrator.pipeline.execution.runners.model_invoker import OverflowResilientInvoker
from ai.orchestrator.pipeline.execution.workers.invoke import make_specialist_node
from ai.orchestrator.pipeline.initializer import initialize
from ai.orchestrator.pipeline.supervisor.plan import supervise as plan_supervisor
from ai.orchestrator.pipeline.supervisor.route import fast_route, materialize_plan
from ai.orchestrator.pipeline.supervisor.validate import coordinate
from ai.orchestrator.pipeline.synthesizer.node import (
    synthesize as synthesize_output,
)
from ai.orchestrator.pipeline.validation.output import validate as validate_output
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
from ai.shared.contracts.history.session import ContextCompactor
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.contracts.output import OutputGuard
from ai.shared.contracts.routing.execution import ExecutionRoute
from ai.shared.contracts.routing.planner import RoutePlanner
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.factory import ChatRunnable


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
        execution_llm: ChatRunnable | None = None,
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
        governance: GovernanceRun | None = None,
    ) -> None:
        active_llm = execution_llm
        if active_llm is None:
            raise ValueError("execution_llm is required")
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
        self._governance = governance or GovernanceRun()
        self._compactor: ContextCompactor = (
            (compactor or NullCompactor())
            if context_compaction_mode == "enabled"
            else NullCompactor()
        )
        self._harness: MultiAgentHarness = harness or MultiAgentHarness()
        self._harness.configure_routing(
            policies=policies,
            pre_router=pre_route_turn,
            round_governance=self._governance.round_governance,
        )
        self._invoker = OverflowResilientInvoker(
            llm=active_llm,
            context_policy=context_policy,
            compactor=self._compactor,
        )
        self._fast_invoker = self._invoker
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
        self._answer_runner = AnswerRunner(
            invoker=self._invoker,
            fast_invoker=self._fast_invoker,
            has_blocking_guards=self._has_blocking_guards,
            space_memory=self._space_memory,
            skill_registry=self._skill_registry,
        )
        self._agent_runner = AgentRunner(
            registry=self._registry,
            harness=self._harness,
            max_rounds=self._max_rounds,
            max_turn_tokens=self._max_turn_tokens,
            context_selection_mode=context_selection_mode,
        )
        self._execution_dispatcher = ExecutionDispatcher(
            agent_runner=self._agent_runner,
            harness=self._harness,
        )

    @property
    def has_blocking_guards(self) -> bool:
        return self._has_blocking_guards

    async def initialize(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        return await initialize(self, state, config)

    async def classify(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        """Classify input and apply admission policy."""
        classify_updates = await classify_pipeline(
            state,
            config,
            self._classification_metrics,
            self._semantic_classifier,
            self._governance,
        )
        return classify_updates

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
                governance=self._governance,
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
                    "governance_events": [
                        *prior_gov_events,
                        self._governance.execution_event(final_state),
                    ],
                }
            plan_input_state = selected_state

        classification = state.get("classification_result")
        pre_route_already_ran = is_initial and not (
            classification is not None and classification.requires_agent
        )
        plan_updates = await plan_supervisor(
            self,
            plan_input_state,
            config,
            skip_pre_route=pre_route_already_ran,
            governance=self._governance,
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
                self._governance.execution_event(final_state),
            ],
        }
        return combined

    def dispatch_execution(self, state: WorkflowState) -> str | list[Send]:
        """Dispatch supervisor-approved work through the execution seam."""
        return self._execution_dispatcher.dispatch(state, fanout_mode=self._fanout_mode)

    async def prepare_execution(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        """Enter the execution phase before selecting a concrete worker path."""
        del config
        return await self._execution_dispatcher.prepare(state)

    async def join_round(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        """Synchronization barrier recording structured Blackboard entries and worker telemetry."""
        return await join_round_node(
            state,
            config,
            agent_runner=self._agent_runner,
            harness=self._harness,
            replan_mode=self._replan_mode,
        )

    def route_after_round(self, state: WorkflowState) -> str:
        """Continue to next supervisor round on planned follow-up or reactive failure/fallback."""
        return route_after_round_node(
            state,
            agent_runner=self._agent_runner,
            harness=self._harness,
            replan_mode=self._replan_mode,
        )

    async def answer(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        """Generate a direct chat answer or emit pending direct tool calls."""
        return await self._answer_runner.respond(state, config)

    def route_after_answer(self, state: WorkflowState) -> str:
        """Route to direct tools when calls are pending."""
        return "tool_runner" if route_after_answer(state) == "tool_runner" else "done"

    async def tool_runner(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        """Execute direct tool calls in an isolated node so `interrupt()` never replays the LLM."""
        return await self._answer_runner.execute_tools(state, config)

    def agent_node(self, definition: Any):
        """Build one private execution worker for a registered agent."""
        return make_specialist_node(definition, has_guards=self.has_blocking_guards)

    def route_after_execution(self, state: WorkflowState) -> str:
        """Leave the private execution graph through the correct root phase."""
        next_phase = state.get("execution_next")
        if next_phase in {"supervisor", "synthesizer", "validator"}:
            return str(next_phase)
        route = ExecutionRoute.from_decision(
            state.get("routing_decision"),
            blocked=state.get("coordination_status") == "blocked",
            has_outputs=bool(state.get("agent_outputs")),
        )
        if route.status == "blocked" and route.mode == "agent":
            return "synthesizer"
        if route.mode == "agent":
            return self.route_after_round(state)
        return "validator"

    async def synthesizer(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        return await synthesize_output(self, state, config)

    async def validate(self, state: WorkflowState, config: RunnableConfig) -> dict[str, Any]:
        return await validate_output(self, state, config)

    def route_after_validation(self, state: WorkflowState) -> str:
        """Route back to the supervisor when validation requests self-correction."""
        # Validation is a second entry point into the planning loop.  It must
        # obey the same round budget as execution; otherwise a verifier that
        # keeps returning feedback can bypass ``AgentRunner.route_after_round``
        # and re-enter the supervisor indefinitely.
        if int(state.get("round_count", 0)) >= self._max_rounds:
            return "end"
        return route_after_validation(state, registry=self._registry)


__all__ = [
    "RootGraphNodes",
    "has_blocking_output_guards",
]
