"""5-node LangGraph workflow runner for `experiment_agent` (Ring 2a — Zero-Skip Driving Adapter)."""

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
from ai.agents.experiment.application.contracts import ExperimentToolResult
from ai.agents.experiment.application.service import ExperimentApplication
from ai.agents.experiment.prompting.prompts import (
    build_planner_prompt,
    build_synthesizer_prompt,
    format_observations_block,
)
from ai.agents.experiment.workflow.state import ExperimentState
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable


class ExperimentWorkflowNodes:
    """Driving LangGraph node runner communicating exclusively through Ring 1 `ExperimentApplication`."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        application: ExperimentApplication,
        agent_config: ToolAgentConfig,
        event_publisher: ToolEventPublisher | None = None,
        hooks: Sequence[ToolHook] = (),
    ) -> None:
        self._llm = llm
        self._application = application
        self._agent_config = agent_config
        self._hooks = tuple(hooks)
        self._events: ToolEventPublisher = event_publisher or LangGraphToolEvents(
            "experiment_agent"
        )
        self._catalog_text = application.tool_registry.format_catalog()
        self._planner_llm, self._native_tools_bound = bind_planner_tools(
            llm, application.tool_registry.to_openai_tools()
        )

    async def hydrate_context(
        self, state: ExperimentState, config: RunnableConfig
    ) -> dict[str, Any]:
        del config
        return await self._application.hydrate(state)

    async def plan_and_act(self, state: ExperimentState, config: RunnableConfig) -> dict[str, Any]:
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

    async def policy_gate(self, state: ExperimentState, config: RunnableConfig) -> dict[str, Any]:
        return run_policy_gate(
            pending=state.get("pending_calls") or [],
            observations=state.get("observations") or [],
            get_spec=self._application.tool_registry.get,
            policy=self._agent_config.hitl_policy,
            step=int(state.get("step", 1)),
            id_prefix="exp",
            build_confirmation=lambda spec, iid, args: build_confirmation_payload(
                interrupt_id=iid, spec=spec, validated_args=args
            ),
            config=config,
        )

    async def execute_and_verify(
        self, state: ExperimentState, config: RunnableConfig
    ) -> dict[str, Any]:
        runtime = self._application.build_runtime(state)
        outcome = await run_tool_batch(
            approved=state.get("approved_calls") or [],
            get_spec=self._application.tool_registry.get,
            invoke=lambda spec, args: spec.handler(runtime, args),
            failure=lambda tool, msg: ExperimentToolResult(tool=tool, status="error", error=msg),
            gateway_error=self._application.gateway_error,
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
        self, state: ExperimentState, config: RunnableConfig
    ) -> dict[str, Any]:
        widgets = state.get("widgets") or []
        exported_assets = state.get("exported_assets") or []
        return await run_synthesize_step(
            self._llm,
            draft_answer=state.get("draft_answer"),
            allow_draft_fast_path=not widgets and not exported_assets,
            system_prompt=build_synthesizer_prompt(
                has_exported_assets=bool(exported_assets),
                has_widgets=bool(widgets),
            ),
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


def build_experiment_nodes(
    *,
    llm: ChatRunnable,
    application: ExperimentApplication,
    agent_config: ToolAgentConfig,
    event_publisher: ToolEventPublisher | None = None,
    hooks: Sequence[ToolHook] = (),
) -> dict[str, Callable[..., Awaitable[dict[str, Any]]]]:
    """Build pure async LangGraph node callables for `experiment_agent`."""
    runner = ExperimentWorkflowNodes(
            llm=llm,
        application=application,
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
