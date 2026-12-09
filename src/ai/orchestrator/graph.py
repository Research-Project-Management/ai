"""Root StateGraph assembly for the multi-agent orchestrator."""

from __future__ import annotations

from collections.abc import Sequence

import httpx
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from ai.harness.engine import MultiAgentHarness
from ai.orchestrator.compaction import NullCompactor
from ai.orchestrator.context_policy import SlidingWindowContextPolicy
from ai.orchestrator.nodes import OrchestratorExtensions, RootGraphNodes
from ai.orchestrator.planner import LLMSupervisorPlanner
from ai.orchestrator.specialist_node import (
    SpecialistNode,
    make_specialist_node,
    normalize_agent_output,
)
from ai.shared.contracts.agent_spec import RootState
from ai.shared.contracts.memory import SpaceMemory
from ai.shared.contracts.orchestration import (
    AgentRegistry,
    ContextWindowPolicy,
    OutputGuard,
    RoutePlanner,
)
from ai.shared.contracts.session import ContextCompactor
from ai.shared.extensions.mcp import McpWorkspaceRegistry
from ai.shared.extensions.presets import PresetRegistry
from ai.shared.extensions.skills import SkillRegistry
from ai.shared.llm.factory import ChatRunnable

_make_specialist_node = make_specialist_node
_normalize_agent_output = normalize_agent_output


def build_root_graph(
    *,
    llm: ChatRunnable,
    fast_llm: ChatRunnable | None = None,
    router_llm: ChatRunnable | None = None,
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
    mcp_registry: McpWorkspaceRegistry | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> CompiledStateGraph:
    """Build and compile the root orchestration StateGraph."""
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
        router_llm or llm,
        context_policy=active_context_policy,
        max_rounds=max_rounds,
        skill_registry=active_extensions.skill_registry,
    )

    nodes = RootGraphNodes(
        llm=llm,
        fast_llm=fast_llm,
        registry=active_registry,
        planner=active_planner,
        context_policy=active_context_policy,
        output_guards=active_guards,
        max_rounds=max_rounds,
        max_turn_tokens=max_turn_tokens,
        compactor=compactor or NullCompactor(),
        harness=harness,
        extensions=active_extensions,
    )

    builder = StateGraph(RootState)
    builder.add_node("turn_init", nodes.turn_init)
    builder.add_node("supervisor", nodes.supervisor)
    builder.add_node("direct_respond", nodes.direct_respond)
    builder.add_node("direct_tools", nodes.direct_tools)
    builder.add_node("synthesizer", nodes.synthesizer)
    builder.add_node("output_guard", nodes.output_guard)

    builder.add_edge(START, "turn_init")
    builder.add_edge("turn_init", "supervisor")
    builder.add_conditional_edges("supervisor", nodes.dispatch_from_supervisor)

    if not active_registry.is_empty:
        builder.add_node("round_gate", nodes.round_gate)
        for spec in active_registry.specs:
            builder.add_node(
                spec.name,
                make_specialist_node(
                    spec,
                    has_guards=nodes.has_blocking_guards,
                    max_rounds=max_rounds,
                ),
            )
            builder.add_edge(spec.name, "round_gate")
        builder.add_conditional_edges(
            "round_gate",
            nodes.route_after_round,
            {"supervisor": "supervisor", "synthesizer": "synthesizer"},
        )

    builder.add_conditional_edges(
        "direct_respond",
        nodes.route_after_direct,
        {"direct_tools": "direct_tools", "output_guard": "output_guard"},
    )
    builder.add_edge("direct_tools", "direct_respond")
    builder.add_edge("synthesizer", "output_guard")
    builder.add_conditional_edges(
        "output_guard",
        nodes.route_after_output_guard,
        {"supervisor": "supervisor", "end": END},
    )
    return builder.compile(checkpointer=checkpointer, store=active_extensions.store)


__all__ = [
    "SpecialistNode",
    "build_root_graph",
    "make_specialist_node",
    "normalize_agent_output",
]
