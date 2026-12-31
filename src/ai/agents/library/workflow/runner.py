"""Workflow node runner implementing `plan_and_act -> policy_gate -> execute_and_verify -> synthesize_response`."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agent_runtime.workflow.events import LangGraphToolEvents, ToolEventPublisher
from ai.agent_runtime.workflow.execute import run_tool_batch
from ai.agent_runtime.workflow.gate import extract_known_entity_ids, run_policy_gate
from ai.agent_runtime.workflow.handoff import handoff_text
from ai.agent_runtime.workflow.plan import ToolAgentConfig, bind_planner_tools, run_plan_step
from ai.agent_runtime.workflow.synthesize import (
    format_conversation_tail,
    run_synthesize_step,
)
from ai.agents.library.application.contracts import (
    LibraryLifecycleEvent,
    LibraryOperation,
)
from ai.agents.library.application.service import LibraryApplication
from ai.agents.library.capabilities.tools.contracts import ToolResult
from ai.agents.library.prompting.prompts import (
    build_planner_prompt,
    build_synthesizer_prompt,
    format_observations_block,
)
from ai.agents.library.workflow.state import LibraryState
from ai.agents.library.workflow.verification import verify_observations
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable

_MAX_TITLE_SCAN_DEPTH = 10


def _collect_known_titles(value: Any, out: dict[str, str], *, _depth: int = 0) -> None:
    if _depth >= _MAX_TITLE_SCAN_DEPTH:
        return
    if isinstance(value, dict):
        title = value.get("title") or value.get("name")
        if isinstance(title, str) and title.strip():
            clean_title = title.strip()
            for id_key in ("id", "item_id", "itemId"):
                item_id = value.get(id_key)
                if isinstance(item_id, str) and item_id.strip():
                    out.setdefault(item_id.strip(), clean_title)
        for sub in value.values():
            _collect_known_titles(sub, out, _depth=_depth + 1)
    elif isinstance(value, list | tuple):
        for elem in value:
            _collect_known_titles(elem, out, _depth=_depth + 1)


class LibraryWorkflowRunner:
    """Driving LangGraph node runner communicating exclusively through Ring-1 `LibraryApplication`."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        application: LibraryApplication,
        agent_config: ToolAgentConfig,
        event_publisher: ToolEventPublisher | None = None,
        hooks: Sequence[ToolHook] = (),
    ) -> None:
        self._llm = llm
        self._application = application
        self._hooks = tuple(hooks)
        self._agent_config = agent_config
        self._events: ToolEventPublisher = event_publisher or LangGraphToolEvents("library_agent")
        self._catalog_text = application.tool_registry.format_catalog()
        self._planner_llm, self._native_tools_bound = bind_planner_tools(
            llm, application.tool_registry.to_openai_tools()
        )

    async def plan_and_act(self, state: LibraryState, config: RunnableConfig) -> dict[str, Any]:
        query = str(state.get("query") or "")
        next_step = int(state.get("step", 0)) + 1
        handoff_block = handoff_text(state)
        result = await run_plan_step(
            self._planner_llm,
            system_prompt=build_planner_prompt(
                self._catalog_text,
                step=next_step,
                max_steps=self._agent_config.max_steps,
            ),
            user_content=format_conversation_tail(state.get("conversation_tail"))
            + (handoff_block + "\n\n" if handoff_block else "")
            + format_observations_block(
                query=query,
                observations=state.get("observations") or [],
                attached_items=state.get("attached_items") or (),
            ),
            config=config,
            step=next_step,
            prior_usage=state.get("usage"),
            max_calls=4,
            native_tools_bound=self._native_tools_bound,
        )
        operation = state.get("operation")
        if isinstance(operation, LibraryOperation):
            status = "needs_clarification" if result.get("clarify_questions") else "planning"
            result["operation"] = operation.model_copy(update={"status": status})
        return result

    async def policy_gate(self, state: LibraryState, config: RunnableConfig) -> dict[str, Any]:
        observations = list(state.get("observations") or [])
        known_titles: dict[str, str] = {}
        _collect_known_titles(state.get("attached_items") or (), known_titles)
        _collect_known_titles(observations, known_titles)
        known_ids = extract_known_entity_ids(
            observations,
            context={"attached_items": list(state.get("attached_items") or ())},
        )
        return run_policy_gate(
            pending=state.get("pending_calls") or [],
            observations=observations,
            get_spec=self._application.tool_registry.get,
            policy=self._agent_config.hitl_policy,
            step=int(state.get("step", 1)),
            id_prefix="lib",
            build_confirmation=lambda spec, interrupt_id, tool_args: spec.build_confirmation(
                interrupt_id=interrupt_id, validated_args=tool_args, known_titles=known_titles
            ),
            known_entity_ids=known_ids if known_ids else None,
            config=config,
        )

    async def execute_and_verify(
        self, state: LibraryState, config: RunnableConfig
    ) -> dict[str, Any]:
        outcome = await run_tool_batch(
            approved=state.get("approved_calls") or [],
            get_spec=self._application.tool_registry.get,
            invoke=lambda tool_spec, tool_args: self._application.invoke_tool(
                tool_spec, state, tool_args
            ),
            failure=lambda tool, msg: ToolResult(tool=tool, status="error", error=msg),
            gateway_error=self._application.gateway_error,
            events=self._events,
            config=config,
            timeout_seconds=self._agent_config.tool_timeout_seconds,
            observations=state.get("observations") or [],
            citations=state.get("citations") or [],
            hooks=self._hooks,
        )
        verified, verification_error = verify_observations(outcome.observations)
        async_status = any(
            isinstance(item.get("data"), dict)
            and str(item["data"].get("status") or "").lower()
            in {"queued", "accepted", "processing"}
            for item in outcome.observations
        )
        operation_verified = verified and not async_status
        operation = state.get("operation")
        updates: dict[str, Any] = {
            "approved_calls": [],
            "observations": outcome.observations,
            "citations": outcome.citations,
            "done": outcome.is_terminal,
            "verification": {
                "verified": operation_verified,
                "async_accepted": async_status,
                "error": verification_error,
            },
        }
        if isinstance(operation, LibraryOperation):
            updates["operation"] = operation.model_copy(
                update={
                    "status": "queued" if async_status else ("completed" if verified else "failed"),
                    "verified": operation_verified,
                    "error": verification_error,
                }
            )
            updates["lifecycle_events"] = [
                LibraryLifecycleEvent(
                    operation_id=operation.operation_id,
                    entity_id=operation.operation_id,
                    from_state="executing",
                    to_state="completed" if verified else "failed",
                    reason="tool batch postcondition verified"
                    if verified
                    else (verification_error or "postcondition verification failed"),
                )
            ]
        return updates

    async def synthesize_response(
        self, state: LibraryState, config: RunnableConfig
    ) -> dict[str, Any]:
        handoff_block = handoff_text(state)
        return await run_synthesize_step(
            self._llm,
            draft_answer=state.get("draft_answer"),
            system_prompt=build_synthesizer_prompt(),
            user_content=(handoff_block + "\n\n" if handoff_block else "")
            + format_observations_block(
                query=str(state.get("query") or ""),
                observations=state.get("observations") or [],
                attached_items=state.get("attached_items") or (),
                handoff_text="",
            ),
            conversation_tail=state.get("conversation_tail"),
            prior_usage=state.get("usage"),
            config=config,
        )

    def as_node_map(self) -> dict[str, Callable[..., Awaitable[dict[str, Any]]]]:
        """Return pure async LangGraph node callables for this workflow runner."""
        return {
            "plan_and_act": self.plan_and_act,
            "policy_gate": self.policy_gate,
            "execute_and_verify": self.execute_and_verify,
            "synthesize_response": self.synthesize_response,
        }
