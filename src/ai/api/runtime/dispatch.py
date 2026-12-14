"""Shared request preparation, lease acquisition, and background run dispatch for API routers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from fastapi import HTTPException, Request, status
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from ai.api.container import RuntimeContainerPort
from ai.api.gate.auth import (
    build_space_context,
    enforce_space_rate_limit,
    enforce_space_token_budget,
)
from ai.api.runtime.commands import execute_slash_command
from ai.api.runtime.diff import resolve_graph_messages, to_langchain_messages
from ai.api.runtime.reception import build_input_envelope
from ai.api.runtime.runner import BackgroundRunRunner
from ai.api.schemas import ChatRequest, ResumeRequest
from ai.api.stream.sse import RunSpec
from ai.shared.config.server import AppEnvironment
from ai.shared.contracts.context import SpaceContext
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.input import InputGuard, InputGuardViolation
from ai.shared.contracts.model_binding import ResolvedModelBinding
from ai.shared.contracts.rate_limit import RateLimiter, RateLimitResult
from ai.shared.contracts.reception import InputEnvelope
from ai.shared.contracts.run_control import (
    LeaseUnavailableError,
    RunCancellationRegistry,
    ThreadBusyError,
    ThreadLease,
)
from ai.shared.llm.catalog import resolve_catalog_override, resolve_user_model
from ai.shared.llm.override import LLMOverride, parse_llm_override
from ai.shared.llm.selection import resolve_model_binding
from ai.shared.net.ssrf import validate_public_http_url
from ai.shared.resilience.concurrency import ConcurrencyLimitError, ConcurrencyPermit
from ai.shared.resilience.mutations import JournalStore
from ai.shared.resilience.token_budget import TokenBudget


@dataclass(frozen=True, slots=True)
class PreparedRun:
    """Validated, rate-limited, and graph-ready execution context for a chat or resume request."""

    space: SpaceContext
    limit_result: RateLimitResult
    run_config: RunnableConfig
    llm_override: LLMOverride | None
    model_binding: ResolvedModelBinding
    budget_scope: str
    graph: CompiledStateGraph
    graph_input: Any
    stateless: bool
    input_envelope: InputEnvelope | None = None
    command_reply: str | None = None


def build_run_config(space: SpaceContext) -> RunnableConfig:
    return {
        "configurable": space.to_configurable(),
        "metadata": {"space_id": space.space_id},
        # Four control-plane nodes can surround each specialist round; leave room for
        # the configured four rounds plus validation/replanning without truncating a valid run.
        "recursion_limit": 64,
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


def build_chat_graph_input(
    payload: ChatRequest,
    space: SpaceContext,
    messages: list[BaseMessage],
    input_envelope: InputEnvelope | None = None,
) -> dict[str, Any]:
    merged_context = dict(payload.context)
    merged_context.pop("llm_override", None)
    merged_context.pop("harness_profile", None)
    if space.page_id is not None and "page_id" not in merged_context:
        merged_context["page_id"] = space.page_id
    if space.document_ids and "document_ids" not in merged_context:
        merged_context["document_ids"] = list(space.document_ids)
    return {
        "messages": messages,
        "intent_hint": payload.intent_hint,
        "model_id": payload.model_id,
        "context": merged_context,
        "input_envelope": input_envelope,
    }


def effective_token_budget(
    budget: TokenBudget,
    override: LLMOverride | None,
    byok_budget: TokenBudget | None = None,
) -> TokenBudget | None:
    if override is not None and override.is_byok:
        return byok_budget
    return budget


def _budget_scope(space_id: str, override: LLMOverride | None) -> str:
    if override is not None and override.is_byok:
        return f"byok:{override.key_fingerprint()}"
    return space_id


def _extract_user_id(payload: ChatRequest | ResumeRequest, raw_request: Request) -> str | None:
    header_uid = (raw_request.headers.get("x-user-id") or "").strip()
    if header_uid:
        return header_uid
    raw_ctx = payload.context if isinstance(payload.context, dict) else {}
    ctx_uid = raw_ctx.get("user_id")
    if isinstance(ctx_uid, str) and ctx_uid.strip():
        return ctx_uid.strip()
    return None


def _is_stateless_chat(payload: ChatRequest) -> bool:
    return payload.stateless or not bool((payload.chat_id or "").strip())


def _select_graph(container: RuntimeContainerPort, *, stateless: bool) -> CompiledStateGraph:
    return container.stateless_root_graph if stateless else container.root_graph


async def prepare_run_request(
    payload: ChatRequest | ResumeRequest,
    raw_request: Request,
    container: RuntimeContainerPort,
    limiter: RateLimiter,
    token_budget: TokenBudget,
    cancel_registry: RunCancellationRegistry,
    x_trace_id: str | None,
) -> tuple[
    SpaceContext,
    RateLimitResult,
    RunnableConfig,
    LLMOverride | None,
    ResolvedModelBinding,
]:
    space = build_space_context(payload, raw_request, x_trace_id=x_trace_id)
    user_id = _extract_user_id(payload, raw_request)
    limit_result = await enforce_space_rate_limit(
        space.space_id,
        limiter,
        user_id=user_id,
        user_limiter=container.user_rate_limiter,
    )
    try:
        byok_override = parse_llm_override(payload.context)
        if byok_override is not None and byok_override.base_url:
            await validate_public_http_url(
                byok_override.base_url,
                resolve_dns=container.settings.server.app_env != AppEnvironment.TEST,
            )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "unsafe_llm_base_url", "message": str(exc)},
        ) from exc
    active_budget = container.byok_budget if byok_override is not None else token_budget
    await enforce_space_token_budget(
        _budget_scope(space.space_id, byok_override),
        active_budget,
        scope_label="BYOK credential" if byok_override is not None else "Workspace",
    )
    try:
        resolve_user_model(payload.model_id, role="response")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "invalid_model", "message": str(exc)},
        ) from exc
    llm_override = byok_override or resolve_catalog_override(
        payload.model_id, container.settings.llm
    )
    model_binding = resolve_model_binding(
        container.settings.llm,
        role="response",
        override=llm_override,
        user_selected=bool(payload.model_id or byok_override),
    )
    del cancel_registry
    run_cfg = build_run_config(space)
    raw_autonomy = (
        payload.context.get("autonomy_level") if isinstance(payload.context, dict) else None
    )
    if isinstance(raw_autonomy, str) and raw_autonomy.strip().lower() in {
        "supervised",
        "balanced",
        "autonomous",
    }:
        run_cfg.setdefault("configurable", {})["autonomy_level"] = raw_autonomy.strip().lower()
    raw_profile = (
        payload.context.get("harness_profile") if isinstance(payload.context, dict) else None
    )
    if raw_profile is not None:
        presets = HarnessProfile.named_presets()
        if isinstance(raw_profile, str) and raw_profile.strip().lower() in presets:
            run_cfg.setdefault("configurable", {})["harness_profile"] = presets[
                raw_profile.strip().lower()
            ]
        elif isinstance(raw_profile, dict):
            try:
                run_cfg.setdefault("configurable", {})["harness_profile"] = (
                    HarnessProfile.model_validate(raw_profile)
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"error": "invalid_harness_profile", "message": str(exc)},
                ) from exc
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "invalid_harness_profile",
                    "message": f"Unknown harness_profile '{raw_profile}'. Expected one of {sorted(presets)}.",
                },
            )
    return space, limit_result, run_cfg, llm_override, model_binding


async def require_pending_interrupt(
    graph: CompiledStateGraph,
    run_config: RunnableConfig,
) -> None:
    """Verify the thread checkpoint has at least one pending HITL interrupt in the same space."""
    snapshot = await graph.aget_state(run_config) if graph.checkpointer is not None else None
    if snapshot is None or not getattr(snapshot, "interrupts", None):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "no_pending_interrupt",
                "message": "This thread has no pending interrupt to resume.",
            },
        )
    req_space = (run_config.get("metadata") or {}).get("space_id")
    snap_meta = getattr(snapshot, "metadata", None)
    snap_space = snap_meta.get("space_id") if isinstance(snap_meta, dict) else None
    if req_space and snap_space and snap_space != req_space:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error": "thread_not_found",
                "message": "Thread not found in space.",
            },
        )


async def prepare_run_input(
    payload: ChatRequest | ResumeRequest,
    raw_request: Request,
    container: RuntimeContainerPort,
    limiter: RateLimiter,
    token_budget: TokenBudget,
    cancel_registry: RunCancellationRegistry,
    x_trace_id: str | None,
    input_guards: tuple[InputGuard, ...] = (),
    channel: Literal["chat", "chat_sync", "resume"] = "chat",
) -> PreparedRun:
    """Prepare request context, graph selection, slash commands, rate-limit, guards, and input."""
    space, limit_result, run_config, llm_override, model_binding = await prepare_run_request(
        payload, raw_request, container, limiter, token_budget, cancel_registry, x_trace_id
    )
    if isinstance(payload, ChatRequest):
        is_stateless = _is_stateless_chat(payload)
        graph = _select_graph(container, stateless=is_stateless)
        cmd_reply, effective_payload = await execute_slash_command(
            container=container,
            payload=payload,
            space=space,
            graph=graph,
            run_config=run_config,
            acquire_lease=acquire_thread_lease,
            llm_override=llm_override,
            stateless=is_stateless,
        )
        if cmd_reply is not None:
            return PreparedRun(
                space=space,
                limit_result=limit_result,
                run_config=run_config,
                llm_override=llm_override,
                model_binding=model_binding,
                budget_scope=_budget_scope(space.space_id, llm_override),
                graph=graph,
                graph_input=None,
                stateless=is_stateless,
                command_reply=cmd_reply,
            )
        lc_messages = await validate_messages(
            to_langchain_messages(effective_payload.messages), input_guards, run_config
        )
        delta_messages = await resolve_graph_messages(
            graph, run_config, lc_messages, stateless=is_stateless
        )
        input_envelope = build_input_envelope(
            effective_payload,
            space,
            lc_messages,
            channel=channel,
        )
        graph_input: Any = build_chat_graph_input(
            effective_payload,
            space,
            delta_messages,
            input_envelope=input_envelope,
        )
        return PreparedRun(
            space=space,
            limit_result=limit_result,
            run_config=run_config,
            llm_override=llm_override,
            model_binding=model_binding,
            budget_scope=_budget_scope(space.space_id, llm_override),
            graph=graph,
            graph_input=graph_input,
            stateless=is_stateless,
            input_envelope=input_envelope,
        )

    graph = container.root_graph
    await require_pending_interrupt(graph, run_config)
    return PreparedRun(
        space=space,
        limit_result=limit_result,
        run_config=run_config,
        llm_override=llm_override,
        model_binding=model_binding,
        budget_scope=_budget_scope(space.space_id, llm_override),
        graph=graph,
        graph_input=Command(resume=payload.decision),
        stateless=False,
    )


async def acquire_thread_lease(
    container: RuntimeContainerPort,
    space_or_id: SpaceContext | str,
    chat_id: str = "",
    *,
    stateless: bool = False,
) -> ThreadLease | None:
    """Acquire an exclusive thread lease, translating contention to 409 and outages to 503."""
    if isinstance(space_or_id, SpaceContext):
        resolved_space = space_or_id.space_id
        resolved_chat = space_or_id.chat_id
    else:
        resolved_space = space_or_id
        resolved_chat = chat_id

    if stateless or not resolved_chat.strip():
        return None
    thread_leases: Any = getattr(container, "thread_leases", None)
    if thread_leases is None:
        return None
    try:
        lease: ThreadLease | None = await thread_leases.acquire(resolved_space, resolved_chat)
    except ThreadBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "thread_busy",
                "message": "Another run is already in progress for this chat.",
            },
        ) from exc
    except LeaseUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "lease_unavailable",
                "message": "Thread coordination store is temporarily unavailable. Please retry.",
            },
        ) from exc
    if lease is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "thread_busy",
                "message": "Another run is already in progress for this chat.",
            },
        )
    return lease


async def acquire_concurrency_permit(
    container: RuntimeContainerPort,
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
    container: RuntimeContainerPort,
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


def build_run_spec(
    container: RuntimeContainerPort,
    prepared: PreparedRun,
    *,
    lease: ThreadLease | None,
    permit: ConcurrencyPermit,
    cancel_registry: RunCancellationRegistry,
    token_budget: TokenBudget,
    mutation_journal: JournalStore,
) -> RunSpec:
    """Assemble a complete `RunSpec` from container services and a `PreparedRun`."""
    return RunSpec(
        graph=prepared.graph,
        graph_input=prepared.graph_input,
        run_config=prepared.run_config,
        specialist_names=container.agent_registry.names,
        trace_id=prepared.space.trace_id,
        space_id=prepared.space.space_id,
        chat_id=prepared.space.chat_id,
        lease=lease,
        concurrency_permit=permit,
        cancel_registry=cancel_registry,
        token_budget=effective_token_budget(
            token_budget, prepared.llm_override, container.byok_budget
        ),
        llm_override=prepared.llm_override,
        model_binding=prepared.model_binding,
        budget_scope=prepared.budget_scope,
        delegation_token=prepared.space.delegation_token.get_secret_value(),
        tool_metrics=container.tool_metrics,
        mutation_journal=mutation_journal,
        audit_store=container.audit_store,
        redis_client=container.redis_client,
        compactor=container.compactor,
        background_tasks=container.background_tasks,
        thread_leases=container.thread_leases,
        model_name=container.settings.llm.model,
        stateless=prepared.stateless,
    )


async def start_background_run(
    *,
    container: RuntimeContainerPort,
    prepared: PreparedRun,
    cancel_registry: RunCancellationRegistry,
    token_budget: TokenBudget,
    mutation_journal: JournalStore,
) -> tuple[str, RunSpec]:
    """Acquire bulkhead permit + lease, build `RunSpec`, and launch a detached background run."""
    lease, permit = await acquire_run_slots(container, prepared.space, stateless=prepared.stateless)
    try:
        await cancel_registry.clear(prepared.space.space_id, prepared.space.chat_id)
        spec = build_run_spec(
            container,
            prepared,
            lease=lease,
            permit=permit,
            cancel_registry=cancel_registry,
            token_budget=token_budget,
            mutation_journal=mutation_journal,
        )
        runner = BackgroundRunRunner(container.background_tasks)
    except BaseException:
        try:
            await permit.release()
        finally:
            if lease is not None:
                await lease.release()
        raise
    # Ownership of (permit, lease) transfers atomically to BackgroundRunRunner.start().
    run_id = await runner.start(hub=container.stream_hub, spec=spec)
    return run_id, spec


__all__ = [
    "PreparedRun",
    "acquire_concurrency_permit",
    "acquire_run_slots",
    "acquire_thread_lease",
    "build_chat_graph_input",
    "build_run_config",
    "build_run_spec",
    "effective_token_budget",
    "prepare_run_input",
    "prepare_run_request",
    "require_pending_interrupt",
    "start_background_run",
    "validate_messages",
]
