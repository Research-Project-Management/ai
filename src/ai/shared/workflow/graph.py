"""Shared StateGraph for tool agents: `[hydrate] -> plan -> gate -> execute -> synthesize`."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ai.shared.contracts.agent_spec import AgentOutput, AgentSpec, RootState
from ai.shared.contracts.run_control import RunUsage
from ai.shared.workflow.turn import build_turn_tail, latest_query

Node = Callable[..., Awaitable[dict[str, Any]]]
ExtraStateBuilder = Callable[[RootState, dict[str, Any], dict[str, Any]], dict[str, Any]]
ExtraArtifactsBuilder = Callable[[Mapping[str, Any]], dict[str, Any]]

_DIRECT_ENTITY_ID_KEYS = frozenset(
    {
        "item_id",
        "collection_id",
        "work_item_id",
        "project_id",
        "page_id",
        "file_id",
        "experiment_id",
        "run_id",
        "sweep_id",
        "artifact_id",
        "protocol_id",
        "capsule_id",
        "document_id",
    }
)
_NESTED_ENTITY_CONTAINER_TO_ID_KEY: dict[str, str] = {
    "item": "item_id",
    "paper": "item_id",
    "collection": "collection_id",
    "work_item": "work_item_id",
    "project": "project_id",
    "page": "page_id",
    "file": "file_id",
    "experiment": "experiment_id",
    "run": "run_id",
    "sweep": "sweep_id",
    "artifact": "artifact_id",
    "protocol": "protocol_id",
    "capsule": "capsule_id",
}
_AMBIGUITY_MARKERS = ("ambiguous", "multiple ", "specify exact id", "which project")


@dataclass(frozen=True, slots=True)
class ToolBatchHarvest:
    """Structured post-execution signals harvested from a specialist's tool observations."""

    verified_entities: dict[str, list[str]]
    todos: list[dict[str, Any]]
    unresolved_questions: tuple[str, ...]
    all_tools_failed: bool


def _record_entity_id(
    bucket: dict[str, list[str]],
    seen: set[tuple[str, str]],
    key: str,
    raw_val: object,
) -> None:
    if not isinstance(raw_val, str):
        return
    val = raw_val.strip()
    if not val or sum(len(v) for v in bucket.values()) >= 24:
        return
    pair = (key, val)
    if pair not in seen:
        seen.add(pair)
        bucket.setdefault(key, []).append(val)


def _walk_observation_data(
    node: object,
    bucket: dict[str, list[str]],
    seen: set[tuple[str, str]],
    *,
    depth: int = 0,
) -> None:
    if depth > 4 or sum(len(v) for v in bucket.values()) >= 24:
        return
    if isinstance(node, Mapping):
        for k, v in node.items():
            key = str(k)
            if key in _DIRECT_ENTITY_ID_KEYS:
                if isinstance(v, str):
                    _record_entity_id(bucket, seen, key, v)
                elif isinstance(v, list | tuple):
                    for elem in v[:8]:
                        _record_entity_id(bucket, seen, key, elem)
            elif key in _NESTED_ENTITY_CONTAINER_TO_ID_KEY and isinstance(v, Mapping):
                _record_entity_id(
                    bucket, seen, _NESTED_ENTITY_CONTAINER_TO_ID_KEY[key], v.get("id")
                )
                _walk_observation_data(v, bucket, seen, depth=depth + 1)
            elif isinstance(v, Mapping | list | tuple):
                _walk_observation_data(v, bucket, seen, depth=depth + 1)
    elif isinstance(node, list | tuple):
        for item in node[:10]:
            _walk_observation_data(item, bucket, seen, depth=depth + 1)


def harvest_tool_observations(observations: Sequence[Mapping[str, Any]]) -> ToolBatchHarvest:
    """Harvest verified entity IDs, latest checklist todos, and total-failure/ambiguity signals."""
    entities: dict[str, list[str]] = {}
    seen_ids: set[tuple[str, str]] = set()
    latest_todos: list[dict[str, Any]] = []
    ambiguity_questions: list[str] = []
    ok_count = 0
    error_count = 0
    rejected_count = 0

    for obs in observations:
        if not isinstance(obs, Mapping):
            continue
        status = str(obs.get("status") or "")
        tool_name = str(obs.get("tool") or "")
        data = obs.get("data")
        if status == "ok":
            ok_count += 1
            if tool_name == "todo_write" and isinstance(data, Mapping):
                raw_todos = data.get("todos")
                if isinstance(raw_todos, list):
                    latest_todos = [dict(t) for t in raw_todos if isinstance(t, Mapping)]
            else:
                _walk_observation_data(data, entities, seen_ids)
        elif status == "rejected":
            rejected_count += 1
        elif status == "error":
            error_count += 1
            err_text = str(obs.get("error") or "").strip()
            low_err = err_text.lower()
            if err_text and any(m in low_err for m in _AMBIGUITY_MARKERS):
                if err_text not in ambiguity_questions and len(ambiguity_questions) < 3:
                    ambiguity_questions.append(err_text)

    all_failed = error_count > 0 and ok_count == 0 and rejected_count == 0
    unresolved = tuple(ambiguity_questions) if all_failed and ambiguity_questions else ()
    return ToolBatchHarvest(
        verified_entities=entities,
        todos=latest_todos,
        unresolved_questions=unresolved,
        all_tools_failed=all_failed,
    )


def compile_tool_agent_graph(
    state_schema: type,
    nodes: Mapping[str, Node],
    *,
    max_steps: int,
) -> CompiledStateGraph:
    """Compile the plan/gate/execute loop shared by editor, library, and project agents.

    Required nodes: `plan_and_act`, `policy_gate`, `execute_and_verify`, `synthesize_response`.
    An optional `hydrate_context` node runs first when provided.
    """

    def route_after_plan(state: Mapping[str, Any]) -> str:
        if state.get("clarify_questions"):
            return "end"
        if state.get("done", False) or not state.get("pending_calls"):
            return "synthesize"
        return "gate"

    def route_after_gate(state: Mapping[str, Any]) -> str:
        if state.get("approved_calls"):
            return "execute"
        observations = state.get("observations") or ()
        has_retryable_gate_error = bool(observations) and (
            isinstance(observations[-1], Mapping) and observations[-1].get("status") == "error"
        )
        if (
            not state.get("done", False)
            and int(state.get("step", 0)) < max_steps
            and has_retryable_gate_error
        ):
            return "plan"
        return "synthesize"

    def route_after_execute(state: Mapping[str, Any]) -> str:
        if state.get("done", False) or int(state.get("step", 0)) >= max_steps:
            return "synthesize"
        return "plan"

    builder = StateGraph(state_schema)
    for name, node in nodes.items():
        builder.add_node(name, node)

    entry = "hydrate_context" if "hydrate_context" in nodes else "plan_and_act"
    builder.add_edge(START, entry)
    if entry == "hydrate_context":
        builder.add_edge("hydrate_context", "plan_and_act")
    builder.add_conditional_edges(
        "plan_and_act",
        route_after_plan,
        {"gate": "policy_gate", "synthesize": "synthesize_response", "end": END},
    )
    builder.add_conditional_edges(
        "policy_gate",
        route_after_gate,
        {
            "execute": "execute_and_verify",
            "plan": "plan_and_act",
            "synthesize": "synthesize_response",
        },
    )
    builder.add_conditional_edges(
        "execute_and_verify",
        route_after_execute,
        {"plan": "plan_and_act", "synthesize": "synthesize_response"},
    )
    builder.add_edge("synthesize_response", END)
    return builder.compile()


def build_tool_agent_spec(
    *,
    name: str,
    description: str,
    capabilities: tuple[str, ...],
    timeout_seconds: float,
    subgraph: CompiledStateGraph,
    empty_query_message: str,
    build_extra_state: ExtraStateBuilder | None = None,
    build_extra_artifacts: ExtraArtifactsBuilder | None = None,
) -> AgentSpec:
    """Wrap a compiled tool-agent subgraph into a Root Orchestrator `AgentSpec`."""

    async def _run_agent(state: RootState, run_config: RunnableConfig) -> AgentOutput:
        configurable: dict[str, Any] = dict(run_config.get("configurable") or {})
        context: dict[str, Any] = dict(state.get("context") or {})

        query = latest_query(state)
        if not query:
            return AgentOutput(
                agent=name,
                content=empty_query_message,
                status="error",
                error="empty query",
            )

        space_id = str(configurable.get("space_id") or context.get("space_id") or "").strip()
        user_id = str(context.get("user_id") or configurable.get("user_id") or "").strip()
        sub_input: dict[str, Any] = {
            "query": query,
            "conversation_tail": build_turn_tail(
                state,
                exclude_query=query,
            ),
            "space_id": space_id,
            "user_id": user_id,
            "step": 0,
            "pending_calls": [],
            "approved_calls": [],
            "clarify_questions": [],
            "observations": [],
            "citations": [],
            "draft_answer": "",
            "done": False,
        }
        if build_extra_state is not None:
            sub_input.update(build_extra_state(state, context, configurable))

        result: Mapping[str, Any] = await subgraph.ainvoke(sub_input, config=run_config)
        observations = result.get("observations") or ()
        harvest = harvest_tool_observations(observations)
        raw_usage = result.get("usage")
        artifacts: dict[str, Any] = {
            "steps": int(result.get("step", 1)),
            "tool_calls_executed": len(observations),
        }
        explicit_clarify = [
            str(q).strip() for q in (result.get("clarify_questions") or ()) if str(q or "").strip()
        ]
        combined_unresolved = list(
            dict.fromkeys([*explicit_clarify, *harvest.unresolved_questions])
        )
        if harvest.verified_entities:
            artifacts["verified_entities"] = harvest.verified_entities
        if harvest.todos:
            artifacts["todos"] = harvest.todos
        if combined_unresolved:
            artifacts["unresolved_questions"] = tuple(combined_unresolved[:4])
        if harvest.all_tools_failed:
            artifacts["all_tools_failed"] = True
            artifacts["low_evidence"] = True
        if build_extra_artifacts is not None:
            artifacts.update(build_extra_artifacts(result))

        return AgentOutput(
            agent=name,
            task_id=str(state.get("active_task_id") or ""),
            content=str(result.get("final_answer") or ""),
            status="ok",
            citations=tuple(result.get("citations") or ()),
            artifacts=artifacts,
            usage=raw_usage if isinstance(raw_usage, RunUsage) else RunUsage(),
            is_final=not harvest.all_tools_failed and not bool(combined_unresolved),
        )

    return AgentSpec(
        name=name,
        description=description,
        handler=_run_agent,
        capabilities=capabilities,
        timeout_seconds=timeout_seconds,
    )
