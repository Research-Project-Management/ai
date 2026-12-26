"""Unit tests for ADR-001 Context Spine delegation guard in `RootGraphNodes.plan`."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.orchestrator.context.policy import SlidingWindowContextPolicy
from ai.orchestrator.pipeline.nodes import RootGraphNodes
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.planner import RoutePlanner
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState


class _FixedPlanner(RoutePlanner):
    def __init__(self, decision: RouteDecision) -> None:
        self._decision = decision

    async def plan(
        self,
        state: WorkflowState,
        registry: AgentRegistry,
        config: RunnableConfig,
    ) -> tuple[RouteDecision, RunUsage]:
        del state, registry, config
        return self._decision, RunUsage()


def _build_nodes(
    *,
    planner: RoutePlanner,
    agent_names: tuple[str, ...],
) -> RootGraphNodes:
    async def _noop(state: WorkflowState, config: RunnableConfig) -> str:
        del state, config
        return "ok"

    stub_llm = RunnableLambda(lambda _inp: AIMessage(content="ok"))
    registry = AgentRegistry(
        [
            AgentDefinition(name=name, description=f"Spec {name}", handler=_noop)
            for name in agent_names
        ]
    )
    return RootGraphNodes(
        default_llm=stub_llm,
        registry=registry,
        planner=planner,
        context_policy=SlidingWindowContextPolicy(),
        output_guards=(),
        has_blocking_guards=False,
        max_rounds=2,
    )


async def test_delegation_guard_drops_auth_specialists_when_unauthenticated() -> None:
    nodes = _build_nodes(
        planner=_FixedPlanner(
            RouteDecision(
                mode="delegate",
                targets=(
                    AgentTaskAssignment(agent="rag_agent", instruction="Search docs"),
                    AgentTaskAssignment(agent="project_agent", instruction="List projects"),
                ),
                needs_followup=False,
            )
        ),
        agent_names=("rag_agent", "project_agent", "library_agent"),
    )
    state: WorkflowState = {
        "messages": [HumanMessage(content="Ai đang phụ trách Citation Viewer UI?")],
        "round_count": 0,
    }
    res = await nodes.supervise(state, {"configurable": {"space_id": "sp-1"}})
    assert res["route"] == "rag_agent"
    assert [t.agent for t in res["routing_decision"].targets] == ["rag_agent"]


async def test_delegation_guard_routes_to_direct_never_rag_when_only_auth_agents() -> None:
    planner = _FixedPlanner(
        RouteDecision(
            mode="delegate",
            targets=(AgentTaskAssignment(agent="library_agent", instruction="Search items"),),
            needs_followup=True,
        )
    )
    nodes_with_rag = _build_nodes(
        planner=planner,
        agent_names=("rag_agent", "library_agent"),
    )
    state: WorkflowState = {
        "messages": [HumanMessage(content="Tài liệu Helios-AI đạt accuracy mấy?")],
        "round_count": 0,
    }
    res = await nodes_with_rag.supervise(state, {"configurable": {"space_id": "sp-1"}})
    assert res["route"] == "direct"
    assert res["routing_decision"].mode == "direct"
    assert res["routing_decision"].targets == ()


async def test_delegation_guard_gates_editor_without_inlined_file_content_and_allows_inlined() -> (
    None
):
    editor_planner = _FixedPlanner(
        RouteDecision(
            mode="delegate",
            targets=(AgentTaskAssignment(agent="editor_agent", instruction="Create page"),),
            needs_followup=False,
        )
    )
    nodes = _build_nodes(
        planner=editor_planner,
        agent_names=("rag_agent", "editor_agent"),
    )
    state_no_inline: WorkflowState = {
        "messages": [HumanMessage(content="Create a new page")],
        "round_count": 0,
        "context": {"page_id": "p-1"},
    }
    res_blocked = await nodes.supervise(state_no_inline, {"configurable": {"space_id": "sp-1"}})
    assert res_blocked["route"] == "direct"
    assert res_blocked["routing_decision"].mode == "direct"

    state_inlined: WorkflowState = {
        "messages": [HumanMessage(content="Polish abstract")],
        "round_count": 0,
        "context": {"page_id": "p-1", "file_content": "\\section{Intro}\nHello."},
    }
    res_inlined = await nodes.supervise(state_inlined, {"configurable": {"space_id": "sp-1"}})
    assert res_inlined["route"] == "editor_agent"
    assert [t.agent for t in res_inlined["routing_decision"].targets] == ["editor_agent"]


async def test_delegation_policy_preserves_targets_with_token_and_guards_intent_hint() -> None:
    nodes = _build_nodes(
        planner=_FixedPlanner(
            RouteDecision(
                mode="delegate",
                targets=(AgentTaskAssignment(agent="project_agent", instruction="List tasks"),),
                needs_followup=False,
            )
        ),
        agent_names=("rag_agent", "project_agent", "library_agent"),
    )
    state: WorkflowState = {
        "messages": [HumanMessage(content="Liệt kê work items")],
        "round_count": 0,
    }
    with bind_delegation_token("Bearer user-jwt"):
        res_auth = await nodes.supervise(state, {"configurable": {"space_id": "sp-1"}})
        res_hint_auth = await nodes.supervise(
            {**state, "intent_hint": "library_agent"},
            {"configurable": {"space_id": "sp-1"}},
        )
    assert res_auth["route"] == "project_agent"
    assert res_hint_auth["route"] == "library_agent"

    # Without a delegation token, intent_hint must route to direct (never silently to rag_agent).
    res_hint_unauth = await nodes.supervise(
        {**state, "intent_hint": "library_agent"},
        {"configurable": {"space_id": "sp-1"}},
    )
    assert res_hint_unauth["route"] == "direct"
    assert res_hint_unauth["routing_decision"].mode == "direct"


async def test_attached_source_policy_respects_intent_hint_and_compile_fixes() -> None:
    editor_planner = _FixedPlanner(
        RouteDecision(
            mode="delegate",
            targets=(AgentTaskAssignment(agent="editor_agent", instruction="Edit paper"),),
            needs_followup=False,
        )
    )
    nodes = _build_nodes(
        planner=editor_planner,
        agent_names=("rag_agent", "editor_agent"),
    )
    attached_ctx = {
        "file_content": "\\section{Method}\nDraft text.",
        "attached_sources": [
            {
                "kind": "upload",
                "source_id": "file-pdf-1",
                "file_id": "file-pdf-1",
                "title": "Experiment.pdf",
                "has_pdf": True,
            }
        ],
    }

    # 1. Planner-routed editor turn referencing PDF -> enforces rag_agent read prerequisite
    res_pdf = await nodes.supervise(
        {
            "messages": [HumanMessage(content="Update section 2 using this PDF")],
            "round_count": 0,
            "context": attached_ctx,
        },
        {"configurable": {"space_id": "sp-1"}},
    )
    assert res_pdf["route"] == "rag_agent"
    assert [t.agent for t in res_pdf["routing_decision"].targets] == ["rag_agent"]
    assert res_pdf["routing_decision"].needs_followup is True

    # 2. Explicit intent_hint="editor_agent" is respected without hijacking
    res_hint = await nodes.supervise(
        {
            "messages": [HumanMessage(content="Fix section 2")],
            "round_count": 0,
            "intent_hint": "editor_agent",
            "context": attached_ctx,
        },
        {"configurable": {"space_id": "sp-1"}},
    )
    assert res_hint["route"] == "editor_agent"
    assert [t.agent for t in res_hint["routing_decision"].targets] == ["editor_agent"]

    # 3. Pure LaTeX syntax/compile fix turn is not hijacked by attached paper
    res_compile = await nodes.supervise(
        {
            "messages": [HumanMessage(content="Fix the missing $ compile error on line 42")],
            "round_count": 0,
            "context": attached_ctx,
        },
        {"configurable": {"space_id": "sp-1"}},
    )
    assert res_compile["route"] == "editor_agent"
    assert [t.agent for t in res_compile["routing_decision"].targets] == ["editor_agent"]
