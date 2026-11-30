"""Shared request preparation, lease acquisition, and background run dispatch for API routers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fastapi import HTTPException, Request, status
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from ai.api.dependencies import (
    bind_run_context,
    build_space_context,
    enforce_space_rate_limit,
    enforce_space_token_budget,
)
from ai.api.errors import translate_upstream_error
from ai.api.run_runner import BackgroundRunRunner
from ai.api.schemas import ChatMessageInput, ChatRequest, ResumeRequest
from ai.api.sse import RunSpec
from ai.bootstrap import AppContainer
from ai.orchestrator.contracts import InputGuard, InputGuardViolation
from ai.shared.contracts.context import SpaceContext
from ai.shared.contracts.interaction import PlanState
from ai.shared.contracts.rate_limit import RateLimiter, RateLimitResult
from ai.shared.contracts.run_control import (
    RunCancellationRegistry,
    ThreadBusyError,
    ThreadLease,
)
from ai.shared.llm.catalog import resolve_catalog_override
from ai.shared.llm.factory import LLMOverride, parse_llm_override
from ai.shared.llm.output import extract_text
from ai.shared.resilience.concurrency import ConcurrencyLimitError, ConcurrencyPermit
from ai.shared.resilience.mutations import JournalStore
from ai.shared.resilience.observability import TokenBudget


def to_langchain_messages(items: list[ChatMessageInput]) -> list[BaseMessage]:
    converted: list[BaseMessage] = []
    for item in items:
        if item.role == "user":
            converted.append(HumanMessage(content=item.content))
        elif item.role == "assistant":
            converted.append(AIMessage(content=item.content))
        else:
            converted.append(SystemMessage(content=item.content))
    return converted


def build_run_config(space: SpaceContext) -> RunnableConfig:
    return {
        "configurable": space.to_configurable(),
        "metadata": {"space_id": space.space_id},
        "recursion_limit": 25,
    }


async def validate_messages(
    messages: list[BaseMessage],
    input_guards: tuple[InputGuard, ...],
    run_config: RunnableConfig,
) -> list[BaseMessage]:
    validated = messages
    try:
        for guard in input_guards:
            validated = await guard.validate_messages(validated, run_config)
    except InputGuardViolation as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "input_guard_rejected", "reason": str(exc)},
        ) from exc
    return validated


def _message_role(msg: BaseMessage) -> str:
    if isinstance(msg, HumanMessage):
        return "user"
    if isinstance(msg, AIMessage):
        return "assistant"
    return "system"


def _message_key(msg: BaseMessage) -> tuple[str, str]:
    return (_message_role(msg), extract_text(msg.content).strip())


def _kmp_last_match(
    haystack: Sequence[tuple[str, str]],
    needle: Sequence[tuple[str, str]],
) -> int:
    """Find the rightmost start index of `needle` in `haystack` in O(M + N) via KMP."""
    m = len(needle)
    n = len(haystack)
    if m == 0 or m > n:
        return -1

    lps = [0] * m
    length = 0
    i = 1
    while i < m:
        if needle[i] == needle[length]:
            length += 1
            lps[i] = length
            i += 1
        elif length > 0:
            length = lps[length - 1]
        else:
            lps[i] = 0
            i += 1

    last_match = -1
    j = 0
    for idx, item in enumerate(haystack):
        while j > 0 and item != needle[j]:
            j = lps[j - 1]
        if item == needle[j]:
            j += 1
            if j == m:
                last_match = idx - m + 1
                j = lps[j - 1]
    return last_match


def select_new_checkpoint_messages(
    incoming: list[BaseMessage],
    existing: Sequence[BaseMessage],
) -> list[BaseMessage]:
    """Return only trailing message(s) not yet persisted in `existing` in O(M + N) time."""
    if not existing or not incoming:
        return incoming

    n_existing = len(existing)
    if len(incoming) < n_existing:
        return incoming

    existing_keys = [_message_key(m) for m in existing]
    incoming_keys = [_message_key(m) for m in incoming]

    offset = _kmp_last_match(incoming_keys, existing_keys)
    if offset >= 0:
        return incoming[offset + n_existing :]

    if len(incoming) > n_existing:
        prefix = incoming[:n_existing]
        if [_message_role(m) for m in prefix] == [_message_role(m) for m in existing] and all(
            _message_key(inc_msg)[1] == _message_key(ex_msg)[1]
            for inc_msg, ex_msg in zip(prefix, existing, strict=True)
            if isinstance(ex_msg, HumanMessage)
        ):
            return incoming[n_existing:]

    return incoming


async def resolve_graph_messages(
    graph: CompiledStateGraph,
    run_config: RunnableConfig,
    lc_messages: list[BaseMessage],
    *,
    stateless: bool,
) -> list[BaseMessage]:
    if stateless or graph.checkpointer is None:
        return lc_messages
    snapshot = await graph.aget_state(run_config)
    values = snapshot.values if isinstance(snapshot.values, dict) else {}
    existing = values.get("messages") or ()
    if not isinstance(existing, Sequence) or isinstance(existing, str | bytes):
        return lc_messages
    return select_new_checkpoint_messages(lc_messages, existing)


def build_chat_graph_input(
    payload: ChatRequest,
    space: SpaceContext,
    messages: list[BaseMessage],
) -> dict[str, Any]:
    merged_context = dict(payload.context)
    merged_context.pop("llm_override", None)
    if space.page_id is not None and "page_id" not in merged_context:
        merged_context["page_id"] = space.page_id
    if space.document_ids and "document_ids" not in merged_context:
        merged_context["document_ids"] = list(space.document_ids)
    return {
        "messages": messages,
        "intent_hint": payload.intent_hint,
        "model_id": payload.model_id,
        "context": merged_context,
    }


def effective_token_budget(
    budget: TokenBudget,
    override: LLMOverride | None,
) -> TokenBudget | None:
    return None if (override is not None and override.is_byok) else budget


def _extract_user_id(payload: ChatRequest | ResumeRequest, raw_request: Request) -> str | None:
    header_uid = (raw_request.headers.get("x-user-id") or "").strip()
    if header_uid:
        return header_uid
    raw_ctx = payload.context if isinstance(payload.context, dict) else {}
    ctx_uid = raw_ctx.get("user_id")
    if isinstance(ctx_uid, str) and ctx_uid.strip():
        return ctx_uid.strip()
    return None


async def prepare_run_request(
    payload: ChatRequest | ResumeRequest,
    raw_request: Request,
    container: AppContainer,
    limiter: RateLimiter,
    token_budget: TokenBudget,
    cancel_registry: RunCancellationRegistry,
    x_trace_id: str | None,
) -> tuple[SpaceContext, RateLimitResult, RunnableConfig, LLMOverride | None]:
    space = build_space_context(payload, raw_request, x_trace_id=x_trace_id)
    user_id = _extract_user_id(payload, raw_request)
    limit_result = await enforce_space_rate_limit(
        space.space_id,
        limiter,
        user_id=user_id,
        user_limiter=container.user_rate_limiter,
    )
    byok_override = parse_llm_override(payload.context)
    if byok_override is None:
        await enforce_space_token_budget(space.space_id, token_budget)
    llm_override = byok_override or resolve_catalog_override(
        payload.model_id, container.settings.llm
    )
    await cancel_registry.clear(space.space_id, space.chat_id)
    run_cfg = build_run_config(space)
    raw_autonomy = payload.context.get("autonomy_level") if isinstance(payload.context, dict) else None
    if isinstance(raw_autonomy, str) and raw_autonomy.strip().lower() in {
        "supervised",
        "balanced",
        "autonomous",
    }:
        run_cfg.setdefault("configurable", {})["autonomy_level"] = raw_autonomy.strip().lower()
    return space, limit_result, run_cfg, llm_override


async def require_pending_interrupt(
    graph: CompiledStateGraph,
    run_config: RunnableConfig,
) -> None:
    """Verify the thread checkpoint has at least one pending HITL interrupt before resuming."""
    if graph.checkpointer is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "no_pending_interrupt",
                "message": "This thread has no pending interrupt to resume.",
            },
        )
    snapshot = await graph.aget_state(run_config)
    if not getattr(snapshot, "interrupts", None):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "no_pending_interrupt",
                "message": "This thread has no pending interrupt to resume.",
            },
        )


async def prepare_run_input(
    payload: ChatRequest | ResumeRequest,
    raw_request: Request,
    container: AppContainer,
    limiter: RateLimiter,
    token_budget: TokenBudget,
    cancel_registry: RunCancellationRegistry,
    x_trace_id: str | None,
    input_guards: tuple[InputGuard, ...] = (),
) -> tuple[SpaceContext, RateLimitResult, RunnableConfig, LLMOverride | None, Any, str | None]:
    """Prepare request context, slash commands, rate-limit, input guards, and graph input."""
    space, limit_result, run_config, llm_override = await prepare_run_request(
        payload, raw_request, container, limiter, token_budget, cancel_registry, x_trace_id
    )
    if isinstance(payload, ChatRequest):
        cmd_reply, effective_payload = await execute_slash_command(
            container=container,
            payload=payload,
            space=space,
            graph=container.root_graph,
            run_config=run_config,
            llm_override=llm_override,
            stateless=payload.stateless,
        )
        if cmd_reply is not None:
            return space, limit_result, run_config, llm_override, None, cmd_reply
        lc_messages = await validate_messages(
            to_langchain_messages(effective_payload.messages), input_guards, run_config
        )
        delta_messages = await resolve_graph_messages(
            container.root_graph, run_config, lc_messages, stateless=effective_payload.stateless
        )
        graph_input: Any = build_chat_graph_input(effective_payload, space, delta_messages)
    else:
        await require_pending_interrupt(container.root_graph, run_config)
        graph_input = Command(resume=payload.decision)
    return space, limit_result, run_config, llm_override, graph_input, None


async def acquire_thread_lease(
    container: AppContainer,
    space: SpaceContext,
    *,
    stateless: bool,
) -> ThreadLease | None:
    if stateless or not space.chat_id.strip():
        return None
    try:
        return await container.thread_leases.acquire(space.space_id, space.chat_id)
    except ThreadBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "thread_busy",
                "message": "Another run is already in progress for this chat.",
            },
        ) from exc


async def acquire_concurrency_permit(
    container: AppContainer,
    space: SpaceContext,
) -> ConcurrencyPermit:
    """Reserve global and per-space bulkhead capacity or fail fast with HTTP 503."""
    try:
        return await container.concurrency_gate.acquire(space.space_id)
    except ConcurrencyLimitError as exc:
        code = "server_overloaded" if exc.scope == "global" else "space_concurrency_limit"
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": code,
                "scope": exc.scope,
                "limit": exc.limit,
                "active": exc.active,
                "trace_id": space.trace_id,
                "message": "Too many concurrent AI runs in progress. Please retry shortly.",
            },
            headers={"Retry-After": str(exc.retry_after_seconds)},
        ) from exc


async def acquire_run_slots(
    container: AppContainer,
    space: SpaceContext,
    *,
    stateless: bool,
) -> tuple[ThreadLease | None, ConcurrencyPermit]:
    """Atomically acquire concurrency bulkhead permit and per-thread lease with rollback."""
    permit = await acquire_concurrency_permit(container, space)
    try:
        lease = await acquire_thread_lease(container, space, stateless=stateless)
    except Exception:
        await permit.release()
        raise
    return lease, permit


async def start_background_run(
    *,
    container: AppContainer,
    graph: CompiledStateGraph,
    graph_input: Any,
    space: SpaceContext,
    run_config: RunnableConfig,
    cancel_registry: RunCancellationRegistry,
    token_budget: TokenBudget,
    llm_override: LLMOverride | None,
    mutation_journal: JournalStore,
    stateless: bool = False,
) -> tuple[str, RunSpec]:
    """Acquire bulkhead permit + lease, build `RunSpec`, and launch a detached background run."""
    lease, permit = await acquire_run_slots(container, space, stateless=stateless)
    spec = RunSpec(
        graph=graph,
        graph_input=graph_input,
        run_config=run_config,
        specialist_names=container.agent_registry.names,
        trace_id=space.trace_id,
        space_id=space.space_id,
        chat_id=space.chat_id,
        lease=lease,
        concurrency_permit=permit,
        cancel_registry=cancel_registry,
        token_budget=effective_token_budget(token_budget, llm_override),
        llm_override=llm_override,
        delegation_token=space.delegation_token.get_secret_value(),
        tool_metrics=container.tool_metrics,
        mutation_journal=mutation_journal,
        audit_store=container.audit_store,
    )
    runner = BackgroundRunRunner(container.background_tasks)
    run_id = await runner.start(hub=container.stream_hub, spec=spec)
    return run_id, spec


async def execute_slash_command(
    *,
    container: AppContainer,
    payload: ChatRequest,
    space: SpaceContext,
    graph: CompiledStateGraph,
    run_config: RunnableConfig,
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
        await container.space_memory.put(space.space_id, key=key, value=val, source="user")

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
        await acquire_thread_lease(container, space, stateless=stateless)
        if mutates_checkpoint
        else None
    )
    try:
        if dispatch.force_compact and graph.checkpointer is not None:
            snap = await graph.aget_state(run_config)
            values = snap.values if isinstance(snap.values, dict) else {}
            existing_msgs = values.get("messages") or ()
            if existing_msgs:
                with bind_run_context(
                    llm_override=llm_override,
                    delegation_token=space.delegation_token.get_secret_value(),
                    tool_metrics=container.tool_metrics,
                    audit_store=container.audit_store,
                    trace_id=space.trace_id,
                    space_id=space.space_id,
                ):
                    try:
                        summary = await container.compactor.compact(
                            existing_msgs,
                            existing=values.get("session_summary"),
                            config=run_config,
                            force=True,
                        )
                    except Exception as exc:
                        http_exc = translate_upstream_error(
                            exc,
                            trace_id=space.trace_id,
                            is_byok=bool(llm_override is not None and llm_override.is_byok),
                        )
                        if http_exc is not None:
                            raise http_exc from exc
                        raise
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
