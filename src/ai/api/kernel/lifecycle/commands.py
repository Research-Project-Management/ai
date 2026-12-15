"""Slash-command interception and synthetic command SSE event construction."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from ai.api.kernel.admission.context import bind_run_context
from ai.api.kernel.admission.errors import translate_upstream_errors
from ai.api.kernel.container import RuntimeContainerPort
from ai.api.kernel.schemas import ChatRequest
from ai.shared.contracts.context import SpaceContext
from ai.shared.contracts.interaction import PlanState
from ai.shared.contracts.run_control import RunUsage, ThreadLease
from ai.shared.llm.override import LLMOverride


def build_command_events(space: SpaceContext, reply: str) -> list[tuple[str, dict[str, Any]]]:
    """Build the canonical synthetic `(event_type, data)` frames for a slash-command reply."""
    return [
        ("run.started", {"trace_id": space.trace_id, "chat_id": space.chat_id}),
        ("text.delta", {"delta": reply, "index": 0}),
        (
            "run.finished",
            {
                "trace_id": space.trace_id,
                "route": "command",
                "reason": "completed",
                "citations": [],
                "usage": RunUsage().model_dump(),
            },
        ),
    ]


async def execute_slash_command(
    *,
    container: RuntimeContainerPort,
    payload: ChatRequest,
    space: SpaceContext,
    graph: CompiledStateGraph,
    run_config: RunnableConfig,
    acquire_lease: Callable[..., Awaitable[ThreadLease | None]],
    llm_override: LLMOverride | None = None,
    stateless: bool = False,
) -> tuple[str | None, ChatRequest]:
    """Intercept user slash commands before LLM execution (outside conversation history)."""
    last_user_idx: int | None = None
    for idx in range(len(payload.messages) - 1, -1, -1):
        if payload.messages[idx].role == "user":
            last_user_idx = idx
            break
    if last_user_idx is None:
        return None, payload

    dispatch = container.command_registry.dispatch(payload.messages[last_user_idx].content)
    if dispatch is None:
        return None, payload

    if dispatch.remember_kv is not None and container.space_memory is not None:
        key, val = dispatch.remember_kv
        try:
            await container.space_memory.put(space.space_id, key=key, value=val, source="user")
        except ValueError as exc:
            # Surface memory validation limits to the user instead of crashing with HTTP 500.
            return f"Could not save memory: {exc}", payload

    mutates_checkpoint = bool(
        graph.checkpointer is not None
        and (
            dispatch.force_compact
            or (
                dispatch.handled
                and dispatch.context_patch
                and isinstance(dispatch.context_patch.get("plan_mode"), bool)
            )
        )
    )
    lease = (
        await acquire_lease(container, space, stateless=stateless) if mutates_checkpoint else None
    )
    try:
        if dispatch.force_compact and graph.checkpointer is not None:
            snap = await graph.aget_state(run_config)
            values = snap.values if isinstance(snap.values, dict) else {}
            existing_msgs = values.get("messages") or ()
            if existing_msgs:
                with (
                    bind_run_context(
                        llm_override=llm_override,
                        delegation_token=space.delegation_token.get_secret_value(),
                        tool_metrics=container.tool_metrics,
                        audit_store=container.audit_store,
                        trace_id=space.trace_id,
                        space_id=space.space_id,
                    ),
                    translate_upstream_errors(
                        trace_id=space.trace_id,
                        is_byok=bool(llm_override is not None and llm_override.is_byok),
                    ),
                ):
                    summary = await container.compactor.compact(
                        existing_msgs,
                        existing=values.get("session_summary"),
                        config=run_config,
                        force=True,
                    )
                if summary is not None:
                    await graph.aupdate_state(run_config, {"session_summary": summary})

        if dispatch.handled:
            if (
                dispatch.context_patch
                and isinstance(dispatch.context_patch.get("plan_mode"), bool)
                and graph.checkpointer is not None
            ):
                snap = await graph.aget_state(run_config)
                values = snap.values if isinstance(snap.values, dict) else {}
                prev_plan = values.get("plan_state") or PlanState()
                next_plan = prev_plan.with_active(bool(dispatch.context_patch["plan_mode"]))
                await graph.aupdate_state(run_config, {"plan_state": next_plan})
            return dispatch.reply, payload
    finally:
        if lease is not None:
            await lease.release()

    merged_ctx = dict(payload.context)
    if dispatch.context_patch:
        merged_ctx.update(dispatch.context_patch)
    updated_messages = list(payload.messages)
    if dispatch.steer_text is not None:
        updated_messages[last_user_idx] = updated_messages[last_user_idx].model_copy(
            update={"content": dispatch.steer_text}
        )
    return None, payload.model_copy(update={"context": merged_ctx, "messages": updated_messages})
