"""Request validation, model/budget resolution, and LangGraph input preparation for API routers."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

from fastapi import HTTPException, Request, status
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from ai.api.kernel.admission.context import (
    build_space_context,
)
from ai.api.kernel.admission.limits import (
    admit_rate_limit,
    reserve_space_token_budget,
)
from ai.api.kernel.container import RuntimeContainerPort
from ai.api.kernel.lifecycle.commands import execute_slash_command
from ai.api.kernel.lifecycle.execution import acquire_thread_lease
from ai.api.kernel.lifecycle.message_diff import (
    resolve_graph_messages,
    to_langchain_messages,
)
from ai.api.kernel.lifecycle.reception import build_input_envelope
from ai.api.kernel.schemas import ChatRequest, ResumeRequest
from ai.orchestrator.runtime import PreparedRun, budget_scope, effective_token_budget
from ai.shared.config.server import AppEnvironment
from ai.shared.contracts.agents.registry import normalize_intent_hint
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.history.session import estimate_tokens
from ai.shared.contracts.identity.space import SpaceContext, read_space_identity
from ai.shared.contracts.input import InputGuard, InputGuardViolation
from ai.shared.contracts.model_binding import ResolvedModelBinding
from ai.shared.contracts.rate_limit import RateLimiter, RateLimitResult
from ai.shared.contracts.reception import InputEnvelope
from ai.shared.contracts.run_control import RunCancellationRegistry, RunUsage
from ai.shared.llm.catalog import resolve_catalog_override, resolve_user_model
from ai.shared.llm.override import LLMOverride, parse_llm_override
from ai.shared.llm.selection import resolve_model_binding
from ai.shared.net.ssrf import validate_public_http_url
from ai.shared.resilience.token_budget import TokenBudget


def build_run_config(space: SpaceContext) -> RunnableConfig:
    return {
        "configurable": space.to_configurable(),
        "metadata": {
            "space_id": space.space_id,
            "space_type": space.space_type,
        },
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
    # Scope comes only from the verified SpaceContext/configurable state.
    merged_context.pop("space_id", None)
    merged_context.pop("space_type", None)
    if space.page_id is not None:
        merged_context["page_id"] = space.page_id
    if space.document_ids:
        merged_context["document_ids"] = list(space.document_ids)
    return {
        "messages": messages,
        "intent_hint": normalize_intent_hint(payload.intent_hint) or payload.intent_hint,
        "model_id": payload.model_id,
        "grounding_required": payload.grounding_required,
        "evidence_scope": payload.evidence_scope,
        "context": merged_context,
        "input_envelope": input_envelope,
    }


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


def _estimate_run_usage(payload: ChatRequest | ResumeRequest, container: RuntimeContainerPort) -> RunUsage:
    """Reserve a conservative request envelope before an LLM run starts."""
    raw_messages = getattr(payload, "messages", ())
    input_tokens = sum(
        estimate_tokens(str(getattr(message, "content", ""))) for message in raw_messages
    )
    if isinstance(payload, ResumeRequest):
        input_tokens += estimate_tokens(payload.decision)
    output_cap = max(
        256,
        container.settings.llm.max_tokens,
        container.settings.llm.reasoning_max_tokens,
    )
    return RunUsage(
        input_tokens=input_tokens,
        output_tokens=output_cap,
        total_tokens=input_tokens + output_cap,
    )


async def _reserve_prepared_budget(
    prepared: PreparedRun,
    payload: ChatRequest | ResumeRequest,
    container: RuntimeContainerPort,
    token_budget: TokenBudget,
) -> PreparedRun:
    budget = effective_token_budget(token_budget, prepared.llm_override, container.byok_budget)
    if budget is None:
        return prepared
    reservation, _ = await reserve_space_token_budget(
        prepared.budget_scope,
        budget,
        _estimate_run_usage(payload, container),
        scope_label="BYOK credential" if prepared.llm_override is not None else "Workspace",
    )
    return replace(prepared, budget_reservation=reservation)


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
    active_module = str(payload.context.get("active_module") or "").strip().lower()
    if active_module in {"projects", "library", "experiments", "writing"} and not (
        space.delegation_token.get_secret_value()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": "delegation_required",
                "message": "A user token is required to access this Space's business data.",
            },
        )
    user_id = _extract_user_id(payload, raw_request)
    limit_result = await admit_rate_limit(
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
    try:
        resolve_user_model(payload.model_id, role="default")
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
        role="default",
        override=llm_override,
        user_selected=bool(payload.model_id or byok_override),
    )
    del cancel_registry
    run_cfg = build_run_config(space)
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
    run_metadata = run_config.get("metadata") or {}
    req_identity = read_space_identity(run_metadata)
    snap_meta = getattr(snapshot, "metadata", None)
    snap_identity = read_space_identity(snap_meta)
    if (
        req_identity is None
        or snap_identity is None
        or snap_identity != req_identity
    ):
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
                budget_scope=budget_scope(space.space_id, llm_override),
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
        readiness = getattr(container.knowledge_store, "has_space_content", None)
        if readiness is not None:
            try:
                corpus_ready = bool(await readiness(space_id=space.space_id))
                graph_input["context"]["corpus_ready"] = corpus_ready
                graph_input["input_envelope"] = input_envelope.model_copy(
                    update={
                        "request_context": {
                            **input_envelope.request_context,
                            "corpus_ready": corpus_ready,
                        }
                    }
                )
            except (OSError, RuntimeError, TimeoutError, ValueError):
                # Unknown readiness is fail-closed: RAG must never execute without
                # an authoritative positive corpus check.
                graph_input["context"]["corpus_ready"] = None
        prepared = PreparedRun(
            space=space,
            limit_result=limit_result,
            run_config=run_config,
            llm_override=llm_override,
            model_binding=model_binding,
            budget_scope=budget_scope(space.space_id, llm_override),
            graph=graph,
            graph_input=graph_input,
            stateless=is_stateless,
            input_envelope=input_envelope,
        )
        return await _reserve_prepared_budget(prepared, effective_payload, container, token_budget)

    graph = container.root_graph
    await require_pending_interrupt(graph, run_config)
    prepared = PreparedRun(
        space=space,
        limit_result=limit_result,
        run_config=run_config,
        llm_override=llm_override,
        model_binding=model_binding,
        budget_scope=budget_scope(space.space_id, llm_override),
        graph=graph,
        graph_input=Command(resume=payload.decision),
        stateless=False,
    )
    return await _reserve_prepared_budget(prepared, payload, container, token_budget)


__all__ = [
    "build_chat_graph_input",
    "build_run_config",
    "prepare_run_input",
    "prepare_run_request",
    "require_pending_interrupt",
    "validate_messages",
]
