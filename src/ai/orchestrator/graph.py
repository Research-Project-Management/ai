"""Root StateGraph assembly for the multi-agent orchestrator."""

from __future__ import annotations

from collections.abc import Sequence

import httpx
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from ai.harness.engine import MultiAgentHarness
from ai.orchestrator.composition import OrchestratorExtensions
from ai.orchestrator.context.compaction import NullCompactor
from ai.orchestrator.context.planner import ContextPlanner, LLMContextPlanner
from ai.orchestrator.context.policy import SlidingWindowContextPolicy
from ai.orchestrator.pipeline.classifier.semantic import (
    LLMSemanticClassifier,
    SemanticClassifier,
)
from ai.orchestrator.pipeline.nodes import RootGraphNodes
from ai.orchestrator.pipeline.planner.supervisor import LLMSupervisorPlanner
from ai.orchestrator.pipeline.worker.invocation import SpecialistNode, make_specialist_node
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
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.contracts.output import OutputGuard
from ai.shared.contracts.routing.planner import RoutePlanner
from ai.shared.contracts.session import ContextCompactor
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.extensions.mcp import McpSpaceRegistry
from ai.shared.extensions.presets import PresetRegistry
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.factory import ChatRunnable
from ai.shared.resilience.metrics import ClassificationMetrics, StageExecutionMetrics, measure_stage


def build_root_graph(
    *,
    default_llm: ChatRunnable | None = None,
    llm: ChatRunnable | None = None,
    orchestrator_llm: ChatRunnable | None = None,
    registry: AgentRegistry | None = None,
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
    preset_registry: PresetRegistry | None = None,
    mcp_registry: McpSpaceRegistry | None = None,
    http_client: httpx.AsyncClient | None = None,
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
    active_default_llm = default_llm or llm
    if active_default_llm is None:
        raise ValueError("default_llm or legacy llm is required")
    active_orchestrator_llm = orchestrator_llm or active_default_llm
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")

    base_ext = extensions or OrchestratorExtensions()
    active_extensions = OrchestratorExtensions(
        store=store if store is not None else base_ext.store,
        space_memory=space_memory if space_memory is not None else base_ext.space_memory,
        skill_registry=skill_registry if skill_registry is not None else base_ext.skill_registry,
        preset_registry=preset_registry
        if preset_registry is not None
        else base_ext.preset_registry,
        mcp_registry=mcp_registry if mcp_registry is not None else base_ext.mcp_registry,
        http_client=http_client if http_client is not None else base_ext.http_client,
    )
    active_registry = registry or AgentRegistry()
    active_context_policy: ContextWindowPolicy = context_policy or SlidingWindowContextPolicy()
    active_guards = tuple(output_guards)
    active_planner: RoutePlanner = planner or LLMSupervisorPlanner(
        active_orchestrator_llm or active_default_llm,
        context_policy=active_context_policy,
        max_rounds=max_rounds,
        skill_registry=active_extensions.skill_registry,
    )

    nodes = RootGraphNodes(
        default_llm=active_default_llm,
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
    builder.add_node("context_planner", _timed("context_planner", nodes.plan_context))
    builder.add_node("selector", _timed("selector", nodes.selector))
    builder.add_node("selection_plan", _timed("selection_plan", nodes.finalize_selection))
    builder.add_node("planner", _timed("planner", nodes.plan))
    builder.add_node("coordinator", _timed("coordinator", nodes.coordinator))
    builder.add_node("direct_executor", _timed("direct_executor", nodes.direct_executor))
    builder.add_node(
        "direct_tool_executor", _timed("direct_tool_executor", nodes.direct_tool_executor)
    )
    builder.add_node("synthesizer", _timed("synthesizer", nodes.synthesizer))
    builder.add_node("validator", _timed("validator", nodes.validate))

    builder.add_edge(START, "initializer")
    builder.add_edge("initializer", "classifier")
    builder.add_edge("classifier", "context_planner")
    builder.add_edge("context_planner", "selector")
    builder.add_edge("selector", "selection_plan")
    builder.add_conditional_edges(
        "selection_plan",
        nodes.dispatch_from_selector,
        {
            "planner": "planner",
            "direct_executor": "direct_executor",
            "synthesizer": "synthesizer",
        },
    )
    builder.add_edge("planner", "coordinator")
    builder.add_conditional_edges(
        "coordinator",
        nodes.dispatch_from_coordinator,
        {
            "direct_executor": "direct_executor",
            "synthesizer": "synthesizer",
        },
    )

    if not active_registry.is_empty:
        builder.add_node("termination", _timed("termination", nodes.terminate))
        for agent_definition in active_registry.definitions:
            builder.add_node(
                agent_definition.name,
                _timed(
                    agent_definition.name,
                    make_specialist_node(
                        agent_definition,
                        has_guards=nodes.has_blocking_guards,
                    ),
                ),
            )
            builder.add_edge(agent_definition.name, "termination")
        builder.add_conditional_edges(
            "termination",
            nodes.route_after_round,
            {"planner": "planner", "synthesizer": "synthesizer"},
        )

    builder.add_conditional_edges(
        "direct_executor",
        nodes.route_after_direct,
        {"direct_tool_executor": "direct_tool_executor", "validator": "validator"},
    )
    builder.add_edge("direct_tool_executor", "direct_executor")
    builder.add_edge("synthesizer", "validator")
    builder.add_conditional_edges(
        "validator",
        nodes.route_after_validation,
        {"planner": "planner", "end": END},
    )
    return builder.compile(checkpointer=checkpointer, store=active_extensions.store)


__all__ = [
    "SpecialistNode",
    "build_root_graph",
    "make_specialist_node",
]
