"""Workflow node runner implementing the 5-node `editor_agent` state machine."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agents.editor.capabilities.tools.application import EditorApplication
from ai.agents.editor.capabilities.tools.contracts import EditorToolResult
from ai.agents.editor.workflow.contracts import EditorAgentConfig
from ai.agents.editor.workflow.events import (
    LangGraphEditorEvents,
    NullEditorEvents,
)
from ai.agents.editor.workflow.prompts import (
    build_planner_prompt,
    build_synthesizer_prompt,
    format_observations_block,
)
from ai.agents.editor.workflow.state import EditorState
from ai.shared.contracts.hooks import ToolHook
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.execute import run_tool_batch
from ai.shared.workflow.gate import build_confirmation_payload, run_policy_gate
from ai.shared.workflow.plan import bind_planner_tools, run_plan_step
from ai.shared.workflow.synthesize import format_conversation_tail, run_synthesize_step


class EditorWorkflowNodes:
    """Driving LangGraph node runner communicating exclusively through Ring-1 `EditorApplication`."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        app: EditorApplication,
        agent_config: EditorAgentConfig,
        event_publisher: LangGraphEditorEvents | NullEditorEvents | None = None,
        hooks: Sequence[ToolHook] = (),
    ) -> None:
        self._llm = llm
        self._app = app
        self._agent_config = agent_config
        self._hooks = tuple(hooks)
        self._events: LangGraphEditorEvents | NullEditorEvents = (
            event_publisher or LangGraphEditorEvents()
        )
        self._catalog_text = app.tool_registry.format_catalog()
        self._planner_llm, self._native_tools_bound = bind_planner_tools(
            llm, app.tool_registry.to_openai_tools()
        )

    async def hydrate_context(self, state: EditorState, config: RunnableConfig) -> dict[str, Any]:
        del config
        return await self._app.hydrate(
            state,
            viewport_radius_lines=self._agent_config.viewport_radius_lines,
            max_file_chars=self._agent_config.max_file_chars,
        )

    async def plan_and_act(self, state: EditorState, config: RunnableConfig) -> dict[str, Any]:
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
                patches=state.get("patches") or (),
                peer_findings=state.get("peer_findings") or (),
                for_synthesis=False,
            ),
            config=config,
            step=next_step,
            prior_usage=state.get("usage"),
            max_calls=6,
            native_tools_bound=self._native_tools_bound,
        )

    async def policy_gate(self, state: EditorState, config: RunnableConfig) -> dict[str, Any]:
        autonomy = (config.get("configurable") or {}).get("autonomy_level")
        return run_policy_gate(
            pending=state.get("pending_calls") or [],
            observations=state.get("observations") or [],
            get_spec=self._app.tool_registry.get,
            policy=self._agent_config.hitl_policy,
            step=int(state.get("step", 1)),
            id_prefix="ed",
            build_confirmation=lambda spec, iid, args: build_confirmation_payload(
                interrupt_id=iid, spec=spec, validated_args=args
            ),
            autonomy_level=str(autonomy) if isinstance(autonomy, str) else None,
            config=config,
        )

    async def execute_and_verify(
        self, state: EditorState, config: RunnableConfig
    ) -> dict[str, Any]:
        runtime = self._app.build_runtime(
            state,
            max_patches_per_turn=self._agent_config.max_patches_per_turn,
        )

        async def preview_patch_hook(ctx: Any) -> None:
            result = ctx.result
            if result.status == "ok" and result.patch is not None:
                await self._events.emit_patch_preview(result.patch, len(runtime.patches), config)

        outcome = await run_tool_batch(
            approved=state.get("approved_calls") or [],
            get_spec=self._app.tool_registry.get,
            invoke=lambda spec, args: spec.handler(runtime, args),
            failure=lambda tool, msg: EditorToolResult(tool=tool, status="error", error=msg),
            gateway_error=self._app.gateway_error,
            events=self._events,
            config=config,
            timeout_seconds=self._agent_config.tool_timeout_seconds,
            observations=state.get("observations") or [],
            citations=state.get("citations") or [],
            hooks=(preview_patch_hook, *self._hooks),
        )
        new_page_id = str(state.get("page_id") or "")
        for obs in outcome.observations:
            if obs.get("tool") == "create_page" and obs.get("status") == "ok":
                data = obs.get("data")
                if isinstance(data, dict):
                    created_id = str(data.get("page_id") or data.get("id") or "").strip()
                    if created_id:
                        new_page_id = created_id
        return {
            "page_id": new_page_id,
            "approved_calls": [],
            "observations": outcome.observations,
            **self._app.serialize_runtime_updates(runtime),
            "citations": outcome.citations,
            "done": outcome.is_terminal,
        }

    async def synthesize_response(
        self, state: EditorState, config: RunnableConfig
    ) -> dict[str, Any]:
        patches = state.get("patches") or []
        draft = str(state.get("draft_answer") or "").strip()
        usage = state.get("usage")
        fallback_usage = usage if isinstance(usage, RunUsage) else RunUsage()

        # Fast-path when turn generated clean verified patches with no explanatory draft.
        observations = state.get("observations") or []
        has_patch_warnings = any(bool(p.get("warnings")) for p in patches if isinstance(p, dict))
        has_error_obs = any(
            isinstance(obs, dict) and obs.get("status") == "error" for obs in observations
        )
        if patches and not draft and not has_patch_warnings and not has_error_obs:
            if len(patches) == 1:
                title = str(patches[0].get("title") or "Edit").strip()
                file_path = str(patches[0].get("file_path") or "document").strip()
                return {
                    "final_answer": f"{title} (`{file_path}`).",
                    "usage": fallback_usage,
                }
            summary_lines = [
                f"- {str(p.get('title') or 'Edit').strip()} (`{str(p.get('file_path') or 'document').strip()}`)"
                for p in patches
                if isinstance(p, dict)
            ]
            return {
                "final_answer": "\n".join(summary_lines),
                "usage": fallback_usage,
            }

        return await run_synthesize_step(
            self._llm,
            draft_answer=draft,
            allow_draft_fast_path=True,
            system_prompt=build_synthesizer_prompt(
                has_patches=bool(patches),
                has_citations=bool(state.get("citations")),
            ),
            user_content=format_observations_block(
                query=str(state.get("query") or ""),
                context_snapshot_text=str(state.get("context_snapshot_text") or ""),
                observations=state.get("observations") or (),
                patches=patches,
                peer_findings=state.get("peer_findings") or (),
                for_synthesis=True,
            ),
            conversation_tail=state.get("conversation_tail"),
            prior_usage=usage,
            config=config,
        )


def build_editor_nodes(
    *,
    llm: ChatRunnable,
    app: EditorApplication,
    agent_config: EditorAgentConfig,
    event_publisher: LangGraphEditorEvents | NullEditorEvents | None = None,
    hooks: Sequence[ToolHook] = (),
) -> dict[str, Callable[..., Awaitable[dict[str, Any]]]]:
    """Build pure async LangGraph node callables for `editor_agent`."""
    runner = EditorWorkflowNodes(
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
