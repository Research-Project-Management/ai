"""Workflow node runner implementing the 5-node `project_agent` state machine."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agents.project.gateway.contracts import (
    ProjectGateway,
    ProjectGatewayError,
    ProjectLabel,
    ProjectMember,
    ProjectSummary,
    WorkflowState,
)
from ai.agents.project.resolution.context_builder import format_project_context
from ai.agents.project.resolution.contracts import ProjectContextSnapshot
from ai.agents.project.tools.contracts import (
    ProjectToolRegistry,
    ProjectToolResult,
    ProjectToolRuntime,
)
from ai.agents.project.workflow.prompts import (
    build_planner_prompt,
    build_synthesizer_prompt,
    format_observations_block,
)
from ai.agents.project.workflow.state import ProjectState
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.events import LangGraphToolEvents, ToolEventPublisher
from ai.shared.workflow.execute import run_tool_batch
from ai.shared.workflow.gate import build_confirmation_payload, run_policy_gate
from ai.shared.workflow.plan import ToolAgentConfig, bind_planner_tools, run_plan_step
from ai.shared.workflow.synthesize import format_conversation_tail, run_synthesize_step

logger = logging.getLogger(__name__)


class ProjectWorkflowNodes:
    """Encapsulates injected dependencies and node handlers for the `project_agent` subgraph."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        gateway: ProjectGateway,
        tool_registry: ProjectToolRegistry,
        agent_config: ToolAgentConfig,
        event_publisher: ToolEventPublisher | None = None,
        hooks: Sequence[ToolHook] = (),
    ) -> None:
        self._llm = llm
        self._gateway = gateway
        self._tool_registry = tool_registry
        self._agent_config = agent_config
        self._hooks = tuple(hooks)
        self._events: ToolEventPublisher = event_publisher or LangGraphToolEvents("project_agent")
        self._catalog_text = tool_registry.format_catalog()
        self._planner_llm, self._native_tools_bound = bind_planner_tools(
            llm, tool_registry.to_openai_tools()
        )

    def _build_runtime(self, state: ProjectState) -> ProjectToolRuntime:
        return ProjectToolRuntime.from_state(state, self._gateway)

    async def hydrate_context(self, state: ProjectState, config: RunnableConfig) -> dict[str, Any]:
        del config
        raw_ctx = dict(state.get("raw_context") or {})
        space_id = str(state.get("space_id") or raw_ctx.get("space_id") or "").strip()
        user_id = str(state.get("user_id") or raw_ctx.get("user_id") or "").strip()
        raw_pid = state.get("project_id") or raw_ctx.get("project_id")
        project_id = str(raw_pid).strip() if isinstance(raw_pid, str) and raw_pid.strip() else None

        runtime = self._build_runtime(state)
        projects = runtime.projects
        if not projects:
            try:
                projects = await self._gateway.projects.list_projects()
            except (ProjectGatewayError, TimeoutError, OSError) as exc:
                logger.warning("project_agent hydration failed to list projects: %s", exc)
                projects = []
            runtime.projects = projects

        scope_type = str(raw_ctx.get("scope_type") or "").strip().lower()
        active_module = str(raw_ctx.get("active_module") or "").strip().lower()
        personal_experiments = scope_type == "personal" and active_module == "experiments"

        if not project_id and len(projects) == 1 and not personal_experiments:
            project_id = projects[0].id

        active_project: ProjectSummary | None = None
        states: list[WorkflowState] = []
        members: list[ProjectMember] = []
        labels: list[ProjectLabel] = []

        if project_id:
            active_project = next(
                (p for p in projects if p.id == project_id or p.identifier == project_id),
                None,
            )
            try:
                if active_project is None:
                    active_project = await self._gateway.projects.get_project(project_id)
                project_id = active_project.id or project_id
                states, members, labels = await asyncio.gather(
                    self._gateway.projects.list_workflow_states(project_id),
                    self._gateway.projects.list_members(project_id, limit=100),
                    self._gateway.projects.list_labels(project_id),
                )
            except (ProjectGatewayError, TimeoutError, OSError) as exc:
                logger.warning("project_agent hydration failed for project %s: %s", project_id, exc)

        snapshot = ProjectContextSnapshot(
            active_project=active_project,
            projects=tuple(projects),
            workflow_states=tuple(states),
            members=tuple(members),
            labels=tuple(labels),
            user_id=user_id,
            space_id=space_id,
        )
        snapshot_text = format_project_context(snapshot)
        exp_ctx = raw_ctx.get("experiments")
        if isinstance(exp_ctx, Mapping) and exp_ctx:
            exp_parts: list[str] = []
            for key in ("scope", "active_view", "selected_group_id", "active_run_id"):
                val = str(exp_ctx.get(key) or "").strip()
                if val:
                    exp_parts.append(f"{key}={val}")
            sel_runs = exp_ctx.get("selected_run_ids")
            if isinstance(sel_runs, Sequence) and not isinstance(sel_runs, str | bytes) and sel_runs:
                clean_sel = [str(r).strip() for r in sel_runs if str(r).strip()][:20]
                if clean_sel:
                    exp_parts.append(f"selected_run_ids={clean_sel}")
            if exp_parts:
                snapshot_text = (
                    f"{snapshot_text}\nActive Experiments Selection: {', '.join(exp_parts)}"
                )

        if project_id:
            if states:
                runtime.states_by_project[project_id] = states
            if members:
                runtime.members_by_project[project_id] = members
            if labels:
                runtime.labels_by_project[project_id] = labels

        cache_updates = runtime.to_state_updates()
        cache_updates.pop("widgets", None)
        return {
            "project_id": project_id,
            "context_snapshot_text": snapshot_text,
            **cache_updates,
        }

    async def plan_and_act(self, state: ProjectState, config: RunnableConfig) -> dict[str, Any]:
        query = str(state.get("query") or "")
        next_step = int(state.get("step", 0)) + 1
        return await run_plan_step(
            self._planner_llm,
            system_prompt=build_planner_prompt(
                self._catalog_text,
                step=next_step,
                max_steps=self._agent_config.max_steps,
            ),
            user_content=format_conversation_tail(state.get("conversation_tail"))
            + format_observations_block(
                query=query,
                context_snapshot_text=str(state.get("context_snapshot_text") or ""),
                observations=state.get("observations") or (),
                peer_findings=state.get("peer_findings") or (),
            ),
            config=config,
            step=next_step,
            prior_usage=state.get("usage"),
            max_calls=6,
            native_tools_bound=self._native_tools_bound,
        )

    async def policy_gate(self, state: ProjectState, config: RunnableConfig) -> dict[str, Any]:
        autonomy = (config.get("configurable") or {}).get("autonomy_level")
        return run_policy_gate(
            pending=state.get("pending_calls") or [],
            observations=state.get("observations") or [],
            get_spec=self._tool_registry.get,
            policy=self._agent_config.hitl_policy,
            step=int(state.get("step", 1)),
            id_prefix="pj",
            build_confirmation=lambda spec, iid, args: build_confirmation_payload(
                interrupt_id=iid, spec=spec, validated_args=args
            ),
            autonomy_level=str(autonomy) if isinstance(autonomy, str) else None,
        )

    async def execute_and_verify(
        self, state: ProjectState, config: RunnableConfig
    ) -> dict[str, Any]:
        runtime = self._build_runtime(state)
        outcome = await run_tool_batch(
            approved=state.get("approved_calls") or [],
            get_spec=self._tool_registry.get,
            invoke=lambda spec, args: spec.handler(runtime, args),
            failure=lambda tool, msg: ProjectToolResult(tool=tool, status="error", error=msg),
            gateway_error=ProjectGatewayError,
            events=self._events,
            config=config,
            timeout_seconds=self._agent_config.tool_timeout_seconds,
            observations=state.get("observations") or [],
            citations=state.get("citations") or [],
            hooks=self._hooks,
        )
        return {
            "approved_calls": [],
            "observations": outcome.observations,
            **runtime.to_state_updates(),
            "citations": outcome.citations,
            "done": outcome.is_terminal,
        }

    async def synthesize_response(
        self, state: ProjectState, config: RunnableConfig
    ) -> dict[str, Any]:
        widgets = state.get("widgets") or []
        return await run_synthesize_step(
            self._llm,
            draft_answer=state.get("draft_answer"),
            allow_draft_fast_path=not widgets,
            system_prompt=build_synthesizer_prompt(has_widgets=bool(widgets)),
            user_content=format_observations_block(
                query=str(state.get("query") or ""),
                context_snapshot_text=str(state.get("context_snapshot_text") or ""),
                observations=state.get("observations") or (),
                peer_findings=state.get("peer_findings") or (),
            ),
            conversation_tail=state.get("conversation_tail"),
            prior_usage=state.get("usage"),
            config=config,
        )


def build_project_nodes(
    *,
    llm: ChatRunnable,
    gateway: ProjectGateway,
    tool_registry: ProjectToolRegistry,
    agent_config: ToolAgentConfig,
    event_publisher: ToolEventPublisher | None = None,
    hooks: Sequence[ToolHook] = (),
) -> dict[str, Callable[..., Awaitable[dict[str, Any]]]]:
    """Build pure async LangGraph node callables for `project_agent`."""
    runner = ProjectWorkflowNodes(
        llm=llm,
        gateway=gateway,
        tool_registry=tool_registry,
        agent_config=agent_config,
        event_publisher=event_publisher,
        hooks=hooks,
    )
    return {
        "hydrate_context": runner.hydrate_context,
        "plan_and_act": runner.plan_and_act,
        "policy_gate": runner.policy_gate,
        "execute_and_verify": runner.execute_and_verify,
        "synthesize_response": runner.synthesize_response,
    }
