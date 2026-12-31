"""Root StateGraph assembly for the multi-agent orchestrator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from ai.harness.engine import MultiAgentHarness
from ai.observability.metrics import (
    ClassificationMetrics,
    StageExecutionMetrics,
    measure_stage,
)
from ai.orchestrator.composition import OrchestratorExtensions
from ai.orchestrator.context.budget import SlidingWindowContextPolicy
from ai.orchestrator.context.history.compact import NullCompactor
from ai.orchestrator.context.planner import ContextPlanner, LLMContextPlanner
from ai.orchestrator.pipeline.classifier.semantic import (
    LLMSemanticClassifier,
    SemanticClassifier,
)
from ai.orchestrator.pipeline.execution.graph import build_execution_graph
from ai.orchestrator.pipeline.nodes import RootGraphNodes
from ai.orchestrator.pipeline.supervisor.llm import LLMSupervisorPlanner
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
from ai.shared.contracts.harness import HarnessTelemetry
from ai.shared.contracts.history.session import ContextCompactor
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.contracts.output import OutputGuard
from ai.shared.contracts.routing.planner import RoutePlanner
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.factory import ChatRunnable

_EXECUTION_APPEND_FIELDS = frozenset(
    {"messages", "agent_outputs", "blackboard", "runtime_events", "governance_events"}
)


def _append_delta(before: Any, after: Any) -> list[Any]:
    """Return only items appended by a subgraph, preserving reducer semantics."""
    before_items = list(before or ()) if isinstance(before, (list, tuple)) else []
    after_items = list(after or ()) if isinstance(after, (list, tuple)) else []
    if after_items[: len(before_items)] == before_items:
        return after_items[len(before_items) :]
    return [item for item in after_items if item not in before_items]


def _execution_updates(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Project a subgraph snapshot to root-level updates.

    The private execution graph returns a complete state snapshot. Returning
    that snapshot directly would feed already-accumulated values back into
    additive reducers, doubling counters and token usage at the graph boundary.
    """
    updates: dict[str, Any] = {}
    for key, value in after.items():
        previous = before.get(key)
        if key in _EXECUTION_APPEND_FIELDS:
            delta = _append_delta(previous, value)
            if delta:
                updates[key] = delta
            continue
        if key == "harness_telemetry":
            current = (
                previous
                if isinstance(previous, HarnessTelemetry)
                else HarnessTelemetry.model_validate(previous or {})
            )
            observed = (
                value
                if isinstance(value, HarnessTelemetry)
                else HarnessTelemetry.model_validate(value)
            )
            updates[key] = HarnessTelemetry(
                **{
                    field: max(0, int(getattr(observed, field)) - int(getattr(current, field)))
                    for field in HarnessTelemetry.model_fields
                }
            )
            continue
        if key == "usage":
            current = (
                previous if isinstance(previous, RunUsage) else RunUsage.model_validate(previous or {})
            )
            observed = value if isinstance(value, RunUsage) else RunUsage.model_validate(value)
            updates[key] = RunUsage(
                input_tokens=max(0, observed.input_tokens - current.input_tokens),
                output_tokens=max(0, observed.output_tokens - current.output_tokens),
                total_tokens=max(0, observed.total_tokens - current.total_tokens),
                cached_tokens=max(0, observed.cached_tokens - current.cached_tokens),
                latency_ms=observed.latency_ms,
            )
            continue
        if previous != value:
            updates[key] = value
    return updates


def build_root_graph(
    *,
    default_llm: ChatRunnable | None = None,
    orchestrator_llm: ChatRunnable | None = None,
    execution_llm: ChatRunnable | None = None,
    registry: AgentRegistry,
    planner: RoutePlanner | None = None,
    context_policy: ContextWindowPolicy | None = None,
    compactor: ContextCompactor | None = None,
    harness: MultiAgentHarness | None = None,
    output_guards: Sequence[OutputGuard] = (),
    max_rounds: int = 4,
    max_turn_tokens: int | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    extensions: OrchestratorExtensions | None = None,
    store: BaseStore | None = None,
    space_memory: SpaceMemory | None = None,
    skill_registry: SkillRegistry | None = None,
    classification_metrics: ClassificationMetrics | None = None,
    semantic_classifier: SemanticClassifier | None = None,
    enable_semantic_classification: bool = False,
    context_planner: ContextPlanner | None = None,
    enable_semantic_context_planning: bool = False,
    context_planning_mode: ContextPlanningMode = "adaptive",
    context_compaction_mode: ContextCompactionMode = "enabled",
    context_selection_mode: ContextSelectionMode = "scoped",
    coordinator_mode: CoordinatorMode = "validated",
    fanout_mode: FanoutMode = "planned",
    replan_mode: ReplanMode = "enabled",
    stage_metrics: StageExecutionMetrics | None = None,
) -> CompiledStateGraph:
    """Build and compile the root orchestration StateGraph."""
    active_default_llm = default_llm or execution_llm
    if active_default_llm is None:
        raise ValueError("default_llm or execution_llm is required")
    active_execution_llm = execution_llm or active_default_llm
    active_orchestrator_llm = orchestrator_llm or active_default_llm
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")

    base_ext = extensions or OrchestratorExtensions()
    active_extensions = OrchestratorExtensions(
        store=store if store is not None else base_ext.store,
        space_memory=space_memory if space_memory is not None else base_ext.space_memory,
        skill_registry=skill_registry if skill_registry is not None else base_ext.skill_registry,
    )
    active_registry = registry
    active_context_policy: ContextWindowPolicy = context_policy or SlidingWindowContextPolicy()
    active_guards = tuple(output_guards)
    active_planner: RoutePlanner = planner or LLMSupervisorPlanner(
        active_orchestrator_llm or active_default_llm,
        context_policy=active_context_policy,
        max_rounds=max_rounds,
        skill_registry=active_extensions.skill_registry,
    )

    nodes = RootGraphNodes(
        execution_llm=active_execution_llm,
        registry=active_registry,
        planner=active_planner,
        context_policy=active_context_policy,
        output_guards=active_guards,
        max_rounds=max_rounds,
        max_turn_tokens=max_turn_tokens,
        compactor=compactor or NullCompactor(),
        harness=harness,
        extensions=active_extensions,
        classification_metrics=classification_metrics,
        semantic_classifier=(
            semantic_classifier
            or (
                LLMSemanticClassifier(active_orchestrator_llm)
                if enable_semantic_classification
                else None
            )
        ),
        context_planner=(
            context_planner
            or (
                LLMContextPlanner(active_orchestrator_llm)
                if enable_semantic_context_planning
                else None
            )
        ),
        context_planning_mode=context_planning_mode,
        context_compaction_mode=context_compaction_mode,
        context_selection_mode=context_selection_mode,
        coordinator_mode=coordinator_mode,
        fanout_mode=fanout_mode,
        replan_mode=replan_mode,
    )

    def _timed(stage: str, node):
        return measure_stage(stage_metrics, stage)(node) if stage_metrics is not None else node

    builder = StateGraph(WorkflowState)
    builder.add_node("initializer", _timed("initializer", nodes.initialize))
    builder.add_node("classifier", _timed("classifier", nodes.classify))
    builder.add_node("supervisor", _timed("supervisor", nodes.supervise))
    execution_graph = build_execution_graph(nodes, active_registry)

    async def _run_execution(state: WorkflowState, config):
        result = await execution_graph.ainvoke(state, config=config)
        return _execution_updates(state, result)

    builder.add_node("execution", _timed("execution", _run_execution))
    builder.add_node("synthesizer", _timed("synthesizer", nodes.synthesizer))
    builder.add_node("validator", _timed("validator", nodes.validate))

    builder.add_edge(START, "initializer")
    builder.add_edge("initializer", "classifier")
    builder.add_edge("classifier", "supervisor")
    builder.add_edge("supervisor", "execution")
    builder.add_conditional_edges(
        "execution",
        nodes.route_after_execution,
        {
            "supervisor": "supervisor",
            "synthesizer": "synthesizer",
            "validator": "validator",
        },
    )
    builder.add_edge("synthesizer", "validator")
    builder.add_conditional_edges(
        "validator",
        nodes.route_after_validation,
        {"supervisor": "supervisor", "end": END},
    )
    return builder.compile(checkpointer=checkpointer, store=active_extensions.store)


__all__ = [
    "build_root_graph",
]
