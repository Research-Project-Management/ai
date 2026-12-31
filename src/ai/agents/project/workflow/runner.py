"""Workflow node runner implementing the 5-node `project_agent` state machine."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agent_runtime.workflow.events import LangGraphToolEvents, ToolEventPublisher
from ai.agent_runtime.workflow.execute import run_tool_batch
from ai.agent_runtime.workflow.gate import build_confirmation_payload, run_policy_gate
from ai.agent_runtime.workflow.handoff import handoff_text
from ai.agent_runtime.workflow.plan import ToolAgentConfig, bind_planner_tools, run_plan_step
from ai.agent_runtime.workflow.synthesize import format_conversation_tail, run_synthesize_step
from ai.agents.project.application.service import ProjectApplication
from ai.agents.project.capabilities.tools.contracts import ProjectToolResult
from ai.agents.project.prompting.prompts import (
    build_planner_prompt,
    build_synthesizer_prompt,
    format_observations_block,
)
from ai.agents.project.workflow.state import ProjectState
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable


class ProjectWorkflowRunner:
    """Driving LangGraph node runner communicating exclusively through Ring-1 `ProjectApplication`."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        app: ProjectApplication,
        agent_config: ToolAgentConfig,
        event_publisher: ToolEventPublisher | None = None,
        hooks: Sequence[ToolHook] = (),
    ) -> None:
        self._llm = llm
        self._app = app
        self._agent_config = agent_config
        self._hooks = tuple(hooks)
        self._events: ToolEventPublisher = event_publisher or LangGraphToolEvents("project_agent")
        self._catalog_text = app.tool_registry.format_catalog()
        self._planner_llm, self._native_tools_bound = bind_planner_tools(
            llm, app.tool_registry.to_openai_tools()
        )

    async def hydrate_context(self, state: ProjectState, config: RunnableConfig) -> dict[str, Any]:
        del config
        return await self._app.hydrate(state)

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
                handoff_text=handoff_text(state),
            ),
            config=config,
            step=next_step,
            prior_usage=state.get("usage"),
            max_calls=6,
            native_tools_bound=self._native_tools_bound,
        )

    async def policy_gate(self, state: ProjectState, config: RunnableConfig) -> dict[str, Any]:
        return run_policy_gate(
            pending=state.get("pending_calls") or [],
            observations=state.get("observations") or [],
            get_spec=self._app.tool_registry.get,
            policy=self._agent_config.hitl_policy,
            step=int(state.get("step", 1)),
            id_prefix="pj",
            build_confirmation=lambda spec, iid, args: build_confirmation_payload(
                interrupt_id=iid, spec=spec, validated_args=args
            ),
            config=config,
        )

    async def execute_and_verify(
        self, state: ProjectState, config: RunnableConfig
    ) -> dict[str, Any]:
        runtime = self._app.build_runtime(state)
        outcome = await run_tool_batch(
            approved=state.get("approved_calls") or [],
            get_spec=self._app.tool_registry.get,
            invoke=lambda spec, args: self._app.execute_tool(runtime, spec, args),
            failure=lambda tool, msg: ProjectToolResult(tool=tool, status="error", error=msg),
            gateway_error=self._app.gateway_error,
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
                handoff_text=handoff_text(state),
            ),
            conversation_tail=state.get("conversation_tail"),
            prior_usage=state.get("usage"),
            config=config,
        )


def build_project_nodes(
    *,
    llm: ChatRunnable,
    app: ProjectApplication,
    agent_config: ToolAgentConfig,
    event_publisher: ToolEventPublisher | None = None,
    hooks: Sequence[ToolHook] = (),
) -> dict[str, Callable[..., Awaitable[dict[str, Any]]]]:
    """Build pure async LangGraph node callables for `project_agent`."""
    runner = ProjectWorkflowRunner(
            llm=llm,
        app=app,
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
