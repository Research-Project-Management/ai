"""Runtime entrypoints that adapt a compiled agent workflow to the agent contract."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from ai.shared.agent_runtime.observations import harvest_tool_observations
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.space_identity import resolve_agent_space_scope
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.workflow.turn import build_turn_tail, latest_query

ExtraStateBuilder = Callable[[WorkflowState, dict[str, Any], dict[str, Any]], dict[str, Any]]
ExtraArtifactsBuilder = Callable[[Mapping[str, Any]], dict[str, Any]]


def build_tool_agent_entrypoint(
    *,
    name: str,
    description: str,
    capabilities: tuple[str, ...],
    timeout_seconds: float,
    workflow: CompiledStateGraph,
    empty_query_message: str,
    build_extra_state: ExtraStateBuilder | None = None,
    build_extra_artifacts: ExtraArtifactsBuilder | None = None,
) -> AgentDefinition:
    """Create the runtime seam from the shared contract to one agent workflow."""

    async def _run_agent(state: WorkflowState, run_config: RunnableConfig) -> AgentResult:
        configurable: dict[str, Any] = dict(run_config.get("configurable") or {})
        context: dict[str, Any] = dict(state.get("context") or {})
        query = latest_query(state)
        if not query:
            return AgentResult(
                agent=name,
                content=empty_query_message,
                status="error",
                stop_reason="error",
                error_source="internal",
                error="empty query",
            )

        scope = resolve_agent_space_scope(configurable, context)
        space_id = scope.space_id
        user_id = str(context.get("user_id") or configurable.get("user_id") or "").strip()
        workflow_input: dict[str, Any] = {
            "query": query,
            "conversation_tail": build_turn_tail(state, exclude_query=query),
            "space_id": space_id,
            "space_type": scope.space_type,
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
            workflow_input.update(build_extra_state(state, context, configurable))

        result: Mapping[str, Any] = await workflow.ainvoke(workflow_input, config=run_config)
        observations = result.get("observations") or ()
        harvest = harvest_tool_observations(observations)
        artifacts: dict[str, Any] = {
            "steps": int(result.get("step", 1)),
            "tool_calls_executed": len(observations),
        }
        explicit_clarify = [
            str(question).strip()
            for question in (result.get("clarify_questions") or ())
            if str(question or "").strip()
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

        raw_usage = result.get("usage")
        raw_error = result.get("error")
        status = "error" if result.get("status") == "error" or raw_error else "ok"
        error = str(raw_error) if raw_error is not None else None
        return AgentResult(
            agent=name,
            task_id=str(state.get("active_task_id") or ""),
            content=str(result.get("final_answer") or ""),
            status=status,
            stop_reason="error" if status == "error" else "completed",
            error_source="internal" if status == "error" else None,
            error=error,
            citations=tuple(result.get("citations") or ()),
            artifacts=artifacts,
            usage=raw_usage if isinstance(raw_usage, RunUsage) else RunUsage(),
            is_final=status == "ok"
            and not harvest.all_tools_failed
            and not bool(combined_unresolved),
        )

    return AgentDefinition(
        name=name,
        description=description,
        handler=_run_agent,
        capabilities=capabilities,
        timeout_seconds=timeout_seconds,
    )
