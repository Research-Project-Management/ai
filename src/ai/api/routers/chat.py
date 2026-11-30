"""Chat and HITL resume endpoints (SSE streaming, synchronous, stateful & stateless)."""

import logging
import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Request, Response
from fastapi.responses import StreamingResponse
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from ai.api.dependencies import (
    bind_run_context,
    get_cancel_registry,
    get_container,
    get_input_guards,
    get_mutation_journal,
    get_rate_limiter,
    get_token_budget,
    rate_limit_headers,
    verify_internal_key,
)
from ai.api.errors import translate_upstream_error
from ai.api.run_dispatch import (
    acquire_run_slots as _acquire_run_slots,
)
from ai.api.run_dispatch import (
    build_chat_graph_input as _build_chat_graph_input,
)
from ai.api.run_dispatch import (
    effective_token_budget as _effective_token_budget,
)
from ai.api.run_dispatch import (
    execute_slash_command,
    start_background_run,
)
from ai.api.run_dispatch import (
    prepare_run_request as _prepare_request,
)
from ai.api.run_dispatch import (
    require_pending_interrupt as _require_pending_interrupt,
)
from ai.api.run_dispatch import (
    resolve_graph_messages as _resolve_graph_messages,
)
from ai.api.run_dispatch import (
    to_langchain_messages as _to_langchain_messages,
)
from ai.api.run_dispatch import (
    validate_messages as _validate_messages,
)
from ai.api.schemas import ChatRequest, ChatResponse, ResumeRequest
from ai.api.sse import (
    RunSpec,
    format_sse,
    serialize_artifacts,
    serialize_citations,
    stream_graph_events,
)
from ai.bootstrap import AppContainer
from ai.orchestrator.contracts import InputGuard
from ai.shared.contracts.context import SpaceContext
from ai.shared.contracts.rate_limit import RateLimiter, RateLimitResult
from ai.shared.contracts.run_control import RunCancellationRegistry, RunUsage
from ai.shared.llm.factory import LLMOverride
from ai.shared.resilience.mutations import JournalStore, build_revert_artifact
from ai.shared.resilience.observability import TokenBudget

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"], dependencies=[Depends(verify_internal_key)])


def _is_stateless_request(payload: ChatRequest) -> bool:
    return payload.stateless or not bool((payload.chat_id or "").strip())


def _select_graph(container: AppContainer, *, stateless: bool) -> CompiledStateGraph:
    if stateless:
        return container.stateless_root_graph
    return container.root_graph


def _sse_headers(limit_result: RateLimitResult) -> dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        **rate_limit_headers(limit_result),
    }


def _apply_headers(response: Response, headers: dict[str, str]) -> None:
    for name, value in headers.items():
        response.headers[name] = value


def _extract_response_usage(result: dict[str, Any], started: float) -> RunUsage:
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    raw_usage = result.get("usage")
    base = raw_usage if isinstance(raw_usage, RunUsage) else RunUsage()
    return base.with_latency(elapsed_ms)


async def _build_sync_response(
    *,
    graph: CompiledStateGraph,
    result: dict[str, Any],
    run_config: RunnableConfig,
    trace_id: str,
    started: float,
    stateless: bool,
    space_id: str,
    token_budget: TokenBudget | None,
    mutation_journal: JournalStore | None = None,
) -> ChatResponse:
    usage = _extract_response_usage(result, started)
    if token_budget is not None:
        await token_budget.record(space_id, usage)
    artifacts = serialize_artifacts(result.get("artifacts"))
    revert_art = build_revert_artifact(mutation_journal, space_id=space_id, trace_id=trace_id)
    if revert_art is not None:
        artifacts = {**artifacts, "revertible_turn": revert_art}
    if graph.checkpointer is not None:
        snapshot = await graph.aget_state(run_config)
        if snapshot.interrupts:
            return ChatResponse(
                content="",
                route=str(result.get("route") or "direct"),
                status="interrupted",
                citations=serialize_citations(result.get("citations")),
                artifacts=artifacts,
                interrupts=[item.value for item in snapshot.interrupts],
                usage=usage,
                stateless=stateless,
                trace_id=trace_id,
            )

    return ChatResponse(
        content=str(result.get("final_response") or ""),
        route=str(result.get("route") or "direct"),
        status="completed",
        citations=serialize_citations(result.get("citations")),
        artifacts=artifacts,
        usage=usage,
        stateless=stateless,
        trace_id=trace_id,
    )


async def _stream_graph_response(
    *,
    container: AppContainer,
    graph: CompiledStateGraph,
    graph_input: Any,
    space: SpaceContext,
    limit_result: RateLimitResult,
    run_config: RunnableConfig,
    cancel_registry: RunCancellationRegistry,
    token_budget: TokenBudget,
    llm_override: LLMOverride | None,
    mutation_journal: JournalStore,
    stateless: bool = False,
) -> StreamingResponse:
    if not stateless and space.chat_id.strip():
        await start_background_run(
            container=container,
            graph=graph,
            graph_input=graph_input,
            space=space,
            run_config=run_config,
            cancel_registry=cancel_registry,
            token_budget=token_budget,
            llm_override=llm_override,
            mutation_journal=mutation_journal,
            stateless=False,
        )

        async def _tail() -> AsyncIterator[str]:
            async for env in container.stream_hub.subscribe(
                space.space_id, space.chat_id, after_seq=0
            ):
                yield env.to_sse()

        return StreamingResponse(
            _tail(),
            media_type="text/event-stream",
            headers=_sse_headers(limit_result),
        )

    lease, permit = await _acquire_run_slots(container, space, stateless=stateless)
    spec = RunSpec(
        graph=graph,
        graph_input=graph_input,
        run_config=run_config,
        specialist_names=container.agent_registry.names,
        trace_id=space.trace_id,
        chat_id=space.chat_id,
        space_id=space.space_id,
        cancel_registry=cancel_registry,
        token_budget=_effective_token_budget(token_budget, llm_override),
        llm_override=llm_override,
        delegation_token=space.delegation_token.get_secret_value(),
        tool_metrics=container.tool_metrics,
        mutation_journal=mutation_journal,
        audit_store=container.audit_store,
        lease=lease,
        concurrency_permit=permit,
    )
    return StreamingResponse(
        stream_graph_events(spec),
        media_type="text/event-stream",
        headers=_sse_headers(limit_result),
    )


async def _invoke_graph_sync(
    *,
    container: AppContainer,
    response: Response,
    graph: CompiledStateGraph,
    graph_input: Any,
    space: SpaceContext,
    limit_result: RateLimitResult,
    run_config: RunnableConfig,
    token_budget: TokenBudget,
    llm_override: LLMOverride | None,
    mutation_journal: JournalStore,
    started: float,
    stateless: bool,
) -> ChatResponse:
    lease, permit = await _acquire_run_slots(container, space, stateless=stateless)
    _apply_headers(response, rate_limit_headers(limit_result))
    try:
        with bind_run_context(
            delegation_token=space.delegation_token.get_secret_value(),
            llm_override=llm_override,
            tool_metrics=container.tool_metrics,
            mutation_journal=mutation_journal,
            audit_store=container.audit_store,
            space_id=space.space_id,
            trace_id=space.trace_id,
        ):
            try:
                result = await graph.ainvoke(graph_input, config=run_config)
            except Exception as exc:
                http_exc = translate_upstream_error(
                    exc,
                    trace_id=space.trace_id,
                    is_byok=bool(llm_override is not None and llm_override.is_byok),
                )
                if http_exc is not None:
                    logger.warning(
                        "Upstream AI error in sync invoke (trace_id=%s, status=%s): %s",
                        space.trace_id,
                        http_exc.status_code,
                        exc,
                    )
                    raise http_exc from exc
                raise
        return await _build_sync_response(
            graph=graph,
            result=result,
            run_config=run_config,
            trace_id=space.trace_id,
            started=started,
            stateless=stateless,
            space_id=space.space_id,
            token_budget=_effective_token_budget(token_budget, llm_override),
            mutation_journal=mutation_journal,
        )
    finally:
        await permit.release()
        if lease is not None:
            await lease.release()


@router.post("/chat")
async def chat_stream(
    payload: ChatRequest,
    raw_request: Request,
    container: Annotated[AppContainer, Depends(get_container)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    token_budget: Annotated[TokenBudget, Depends(get_token_budget)],
    cancel_registry: Annotated[RunCancellationRegistry, Depends(get_cancel_registry)],
    input_guards: Annotated[tuple[InputGuard, ...], Depends(get_input_guards)],
    mutation_journal: Annotated[JournalStore, Depends(get_mutation_journal)],
    x_trace_id: Annotated[str | None, Header(alias="X-Trace-Id")] = None,
) -> StreamingResponse:
    space, limit_result, run_config, llm_override = await _prepare_request(
        payload, raw_request, container, limiter, token_budget, cancel_registry, x_trace_id
    )
    is_stateless = _is_stateless_request(payload)
    graph = _select_graph(container, stateless=is_stateless)
    cmd_reply, effective_payload = await execute_slash_command(
        container=container,
        payload=payload,
        space=space,
        graph=graph,
        run_config=run_config,
        llm_override=llm_override,
        stateless=is_stateless,
    )
    if cmd_reply is not None:
        async def _cmd_sse() -> AsyncIterator[str]:
            yield format_sse("run.started", {"trace_id": space.trace_id, "chat_id": space.chat_id})
            yield format_sse("text.delta", {"delta": cmd_reply, "index": 0})
            yield format_sse(
                "run.finished",
                {
                    "trace_id": space.trace_id,
                    "route": "command",
                    "reason": "completed",
                    "citations": [],
                    "usage": RunUsage().model_dump(),
                },
            )

        return StreamingResponse(
            _cmd_sse(),
            media_type="text/event-stream",
            headers=_sse_headers(limit_result),
        )

    lc_messages = await _validate_messages(
        _to_langchain_messages(effective_payload.messages),
        input_guards,
        run_config,
    )
    delta_messages = await _resolve_graph_messages(
        graph,
        run_config,
        lc_messages,
        stateless=is_stateless,
    )
    return await _stream_graph_response(
        container=container,
        graph=graph,
        graph_input=_build_chat_graph_input(effective_payload, space, delta_messages),
        space=space,
        limit_result=limit_result,
        run_config=run_config,
        cancel_registry=cancel_registry,
        token_budget=token_budget,
        llm_override=llm_override,
        mutation_journal=mutation_journal,
        stateless=is_stateless,
    )


@router.post("/chat/sync", response_model=ChatResponse)
async def chat_sync(
    payload: ChatRequest,
    raw_request: Request,
    response: Response,
    container: Annotated[AppContainer, Depends(get_container)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    token_budget: Annotated[TokenBudget, Depends(get_token_budget)],
    cancel_registry: Annotated[RunCancellationRegistry, Depends(get_cancel_registry)],
    input_guards: Annotated[tuple[InputGuard, ...], Depends(get_input_guards)],
    mutation_journal: Annotated[JournalStore, Depends(get_mutation_journal)],
    x_trace_id: Annotated[str | None, Header(alias="X-Trace-Id")] = None,
) -> ChatResponse:
    started = time.perf_counter()
    space, limit_result, run_config, llm_override = await _prepare_request(
        payload, raw_request, container, limiter, token_budget, cancel_registry, x_trace_id
    )
    is_stateless = _is_stateless_request(payload)
    graph = _select_graph(container, stateless=is_stateless)
    cmd_reply, effective_payload = await execute_slash_command(
        container=container,
        payload=payload,
        space=space,
        graph=graph,
        run_config=run_config,
        llm_override=llm_override,
        stateless=is_stateless,
    )
    if cmd_reply is not None:
        _apply_headers(response, rate_limit_headers(limit_result))
        return ChatResponse(
            content=cmd_reply,
            route="command",
            status="completed",
            usage=RunUsage(),
            stateless=is_stateless,
            trace_id=space.trace_id,
        )

    lc_messages = await _validate_messages(
        _to_langchain_messages(effective_payload.messages),
        input_guards,
        run_config,
    )
    delta_messages = await _resolve_graph_messages(
        graph,
        run_config,
        lc_messages,
        stateless=is_stateless,
    )
    return await _invoke_graph_sync(
        container=container,
        response=response,
        graph=graph,
        graph_input=_build_chat_graph_input(effective_payload, space, delta_messages),
        space=space,
        limit_result=limit_result,
        run_config=run_config,
        token_budget=token_budget,
        llm_override=llm_override,
        mutation_journal=mutation_journal,
        started=started,
        stateless=is_stateless,
    )


@router.post("/chat/resume")
async def chat_resume_stream(
    payload: ResumeRequest,
    raw_request: Request,
    container: Annotated[AppContainer, Depends(get_container)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    token_budget: Annotated[TokenBudget, Depends(get_token_budget)],
    cancel_registry: Annotated[RunCancellationRegistry, Depends(get_cancel_registry)],
    mutation_journal: Annotated[JournalStore, Depends(get_mutation_journal)],
    x_trace_id: Annotated[str | None, Header(alias="X-Trace-Id")] = None,
) -> StreamingResponse:
    space, limit_result, run_config, llm_override = await _prepare_request(
        payload, raw_request, container, limiter, token_budget, cancel_registry, x_trace_id
    )
    await _require_pending_interrupt(container.root_graph, run_config)
    return await _stream_graph_response(
        container=container,
        graph=container.root_graph,
        graph_input=Command(resume=payload.decision),
        space=space,
        limit_result=limit_result,
        run_config=run_config,
        cancel_registry=cancel_registry,
        token_budget=token_budget,
        llm_override=llm_override,
        mutation_journal=mutation_journal,
        stateless=False,
    )


@router.post("/chat/resume/sync", response_model=ChatResponse)
async def chat_resume_sync(
    payload: ResumeRequest,
    raw_request: Request,
    response: Response,
    container: Annotated[AppContainer, Depends(get_container)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    token_budget: Annotated[TokenBudget, Depends(get_token_budget)],
    cancel_registry: Annotated[RunCancellationRegistry, Depends(get_cancel_registry)],
    mutation_journal: Annotated[JournalStore, Depends(get_mutation_journal)],
    x_trace_id: Annotated[str | None, Header(alias="X-Trace-Id")] = None,
) -> ChatResponse:
    started = time.perf_counter()
    space, limit_result, run_config, llm_override = await _prepare_request(
        payload, raw_request, container, limiter, token_budget, cancel_registry, x_trace_id
    )
    await _require_pending_interrupt(container.root_graph, run_config)
    return await _invoke_graph_sync(
        container=container,
        response=response,
        graph=container.root_graph,
        graph_input=Command(resume=payload.decision),
        space=space,
        limit_result=limit_result,
        run_config=run_config,
        token_budget=token_budget,
        llm_override=llm_override,
        mutation_journal=mutation_journal,
        started=started,
        stateless=False,
    )
