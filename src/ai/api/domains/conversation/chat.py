"""Chat and HITL resume endpoints (SSE streaming, synchronous, stateful & stateless)."""

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, Header, Request, Response
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from ai.api.kernel.admission.context import (
    bind_run_context,
)
from ai.api.kernel.admission.dependencies import (
    get_cancel_registry,
    get_container,
    get_input_guards,
    get_mutation_journal,
    get_rate_limiter,
    get_token_budget,
)
from ai.api.kernel.admission.errors import translate_upstream_errors
from ai.api.kernel.admission.limits import (
    rate_limit_headers,
)
from ai.api.kernel.admission.security import (
    verify_internal_key,
)
from ai.api.kernel.container import RuntimeContainerPort
from ai.api.kernel.lifecycle.commands import build_command_events
from ai.api.kernel.lifecycle.disconnect import ClientDisconnected, invoke_until_disconnect
from ai.api.kernel.lifecycle.execution import (
    acquire_run_slots,
    build_run_spec,
    start_background_run,
)
from ai.api.kernel.lifecycle.preparation import prepare_run_input
from ai.api.kernel.schemas import ChatRequest, ChatResponse, ResumeRequest
from ai.api.kernel.streaming.sse import (
    format_sse,
    serialize_artifacts,
    serialize_citations,
    stream_graph_events,
)
from ai.orchestrator.context.history.post_turn import (
    invalidate_corpus_on_mutations,
    schedule_post_turn_compaction,
)
from ai.orchestrator.governance.grounding import release_answer
from ai.orchestrator.runtime import (
    PreparedRun,
    RuntimePipeline,
    effective_token_budget,
    release_budget_reservation,
)
from ai.shared.contracts.input import InputGuard
from ai.shared.contracts.rate_limit import RateLimiter, RateLimitResult
from ai.shared.contracts.run_control import RunCancellationRegistry, RunUsage
from ai.shared.output.response import (
    assemble_error_response,
    compile_response,
    resolve_response_outcome,
)
from ai.shared.resilience.mutations import JournalStore, build_revert_artifact
from ai.shared.resilience.timeout.propagation import attach_budget
from ai.shared.resilience.token_budget import TokenBudget

logger = logging.getLogger(__name__)
runtime_pipeline = RuntimePipeline()


router = APIRouter(tags=["chat"], dependencies=[Depends(verify_internal_key)])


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


def _interrupt_content(interrupts: list[Any]) -> str:
    """Project a usable prompt for sync clients while preserving raw interrupt data."""
    for item in interrupts:
        value = getattr(item, "value", item)
        if isinstance(value, dict):
            for key in ("description", "message", "question"):
                text = str(value.get(key) or "").strip()
                if text:
                    return text
    return "Cần xác nhận để tiếp tục thao tác này."


async def _build_sync_response(
    *,
    prepared: PreparedRun,
    result: dict[str, Any],
    started: float,
    token_budget: TokenBudget | None,
    byok_budget: TokenBudget | None = None,
    mutation_journal: JournalStore | None = None,
    redis_client: Any | None = None,
) -> ChatResponse:
    usage = _extract_response_usage(result, started)
    if token_budget is not None and prepared.budget_reservation is not None:
        active_budget = effective_token_budget(
            token_budget, prepared.llm_override, byok_budget
        )
        if active_budget is not None:
            await active_budget.settle(prepared.budget_scope, prepared.budget_reservation, usage)
    elif token_budget is not None:
        await token_budget.record(prepared.budget_scope, usage)
    artifacts = serialize_artifacts(result.get("artifacts"))
    route = str(result.get("route") or "direct")
    citations = serialize_citations(result.get("citations"))
    grounding_required = bool(
        prepared.input_envelope
        and prepared.input_envelope.request_context.get("grounding_required") is True
    )
    evidence_scope = (
        str(prepared.input_envelope.request_context.get("evidence_scope") or "space")
        if prepared.input_envelope
        else None
    )
    final_response, citations, grounded = release_answer(
        required=grounding_required,
        scope=evidence_scope,
        route=route,
        content=str(result.get("final_response") or ""),
        citations=citations,
    )
    if not grounded:
        artifacts = {
            **artifacts,
            "answer_outcome": "insufficient",
            "abstained": True,
        }
    if mutation_journal is not None:
        await mutation_journal.aflush()
    await invalidate_corpus_on_mutations(
        redis_client,
        mutation_journal,
        space_id=prepared.space.space_id,
        trace_id=prepared.space.trace_id,
    )
    revert_art = build_revert_artifact(
        mutation_journal,
        space_id=prepared.space.space_id,
        trace_id=prepared.space.trace_id,
        turn_artifacts=artifacts,
    )
    if revert_art is not None:
        artifacts = {**artifacts, "revertible_turn": revert_art}
    if prepared.graph.checkpointer is not None:
        snapshot = await prepared.graph.aget_state(prepared.run_config)
        if snapshot.interrupts:
            interrupt_values = [item.value for item in snapshot.interrupts]
            return ChatResponse(
                response=compile_response(
                    content=_interrupt_content(interrupt_values),
                    status="interrupted",
                    route=route,
                    outcome="interrupted",
                    citations=citations,
                    artifacts=artifacts,
                    trace_id=prepared.space.trace_id,
                    usage=usage,
                    interrupts=interrupt_values,
                    stateless=prepared.stateless,
                ),
            )

    return ChatResponse(
        response=compile_response(
            content=final_response,
            status="completed",
            route=route,
            outcome=cast(Any, resolve_response_outcome(status="completed", artifacts=artifacts)),
            citations=citations,
            artifacts=artifacts,
            trace_id=prepared.space.trace_id,
            usage=usage,
            stateless=prepared.stateless,
        ),
    )


async def _stream_prepared_run(
    *,
    container: RuntimeContainerPort,
    prepared: PreparedRun,
    cancel_registry: RunCancellationRegistry,
    token_budget: TokenBudget,
    mutation_journal: JournalStore,
) -> StreamingResponse:
    if prepared.command_reply is not None:
        events = build_command_events(prepared.space, prepared.command_reply)

        async def _cmd_sse() -> AsyncIterator[str]:
            for ev_type, data in events:
                yield format_sse(ev_type, data)

        return StreamingResponse(
            _cmd_sse(),
            media_type="text/event-stream",
            headers=_sse_headers(prepared.limit_result),
        )

    prepared = replace(
        prepared,
        run_config=attach_budget(prepared.run_config, container.settings.chat.timeout_seconds),
    )

    if not prepared.stateless and prepared.space.chat_id.strip():
        await start_background_run(
            container=container,
            prepared=prepared,
            cancel_registry=cancel_registry,
            token_budget=token_budget,
            mutation_journal=mutation_journal,
        )

        async def _tail() -> AsyncIterator[str]:
            async for env in container.stream_hub.subscribe(
                prepared.space.space_id, prepared.space.chat_id, after_seq=0
            ):
                yield env.to_sse()

        return StreamingResponse(
            _tail(),
            media_type="text/event-stream",
            headers=_sse_headers(prepared.limit_result),
        )

    try:
        lease, permit = await acquire_run_slots(container, prepared.space, stateless=prepared.stateless)
    except BaseException:
        await release_budget_reservation(prepared, token_budget, container.byok_budget)
        raise
    try:
        spec = build_run_spec(
            container,
            prepared,
            lease=lease,
            permit=permit,
            cancel_registry=cancel_registry,
            token_budget=token_budget,
            mutation_journal=mutation_journal,
        )
    except BaseException:
        try:
            await permit.release()
        finally:
            if lease is not None:
                await lease.release()
        await release_budget_reservation(prepared, token_budget, container.byok_budget)
        raise

    async def _ensure_slots_released() -> None:
        # Idempotent safety net if client disconnects before the async generator starts.
        try:
            await permit.release()
        finally:
            if lease is not None:
                await lease.release()
        await release_budget_reservation(prepared, token_budget, container.byok_budget)

    return StreamingResponse(
        stream_graph_events(spec),
        media_type="text/event-stream",
        headers=_sse_headers(prepared.limit_result),
        background=BackgroundTask(_ensure_slots_released),
    )


async def _invoke_prepared_sync(
    *,
    container: RuntimeContainerPort,
    response: Response,
    prepared: PreparedRun,
    token_budget: TokenBudget,
    mutation_journal: JournalStore,
    started: float,
    raw_request: Request | None = None,
) -> ChatResponse:
    if prepared.command_reply is not None:
        _apply_headers(response, rate_limit_headers(prepared.limit_result))
        return ChatResponse(
            response=compile_response(
                content=prepared.command_reply,
                status="completed",
                route="command",
                usage=RunUsage(),
                stateless=prepared.stateless,
                trace_id=prepared.space.trace_id,
            ),
        )

    try:
        lease, permit = await acquire_run_slots(container, prepared.space, stateless=prepared.stateless)
    except BaseException:
        await release_budget_reservation(prepared, token_budget, container.byok_budget)
        raise
    _apply_headers(response, rate_limit_headers(prepared.limit_result))
    sync_resp: ChatResponse | None = None
    try:
        with (
            bind_run_context(
                delegation_token=prepared.space.delegation_token.get_secret_value(),
                llm_override=prepared.llm_override,
                tool_metrics=container.tool_metrics,
                mutation_journal=mutation_journal,
                audit_store=container.audit_store,
                space_id=prepared.space.space_id,
                trace_id=prepared.space.trace_id,
            ),
            translate_upstream_errors(
                trace_id=prepared.space.trace_id,
                is_byok=bool(prepared.llm_override is not None and prepared.llm_override.is_byok),
                log_context="sync invoke",
            ),
        ):
            try:
                timeout_seconds = container.settings.chat.timeout_seconds
                if raw_request is None:
                    result = await runtime_pipeline.invoke(
                        prepared.graph,
                        prepared.graph_input,
                        attach_budget(prepared.run_config, timeout_seconds),
                        timeout_seconds=timeout_seconds,
                        run_id=prepared.space.trace_id,
                    )
                else:
                    result = await invoke_until_disconnect(
                        runtime_pipeline, raw_request, prepared, timeout_seconds
                    )
            except TimeoutError:
                logging.getLogger(__name__).warning(
                    "Chat workflow deadline exceeded for space=%s after %.1fs",
                    prepared.space.space_id,
                    container.settings.chat.timeout_seconds,
                )
                if mutation_journal is not None:
                    await mutation_journal.aflush()
                await invalidate_corpus_on_mutations(
                    container.cache_redis_client,
                    mutation_journal,
                    space_id=prepared.space.space_id,
                    trace_id=prepared.space.trace_id,
                )
                timeout_artifacts: dict[str, Any] = {}
                revert_art = build_revert_artifact(
                    mutation_journal,
                    space_id=prepared.space.space_id,
                    trace_id=prepared.space.trace_id,
                    turn_artifacts=timeout_artifacts,
                )
                if revert_art is not None:
                    timeout_artifacts["revertible_turn"] = revert_art
                timeout_response = assemble_error_response(
                    code="tool_timeout",
                    message="Yêu cầu vượt quá thời gian xử lý; vui lòng thử lại với phạm vi ngắn hơn.",
                    trace_id=prepared.space.trace_id,
                    retryable=True,
                    action="retry",
                    route="orchestrator_timeout",
                    outcome="operational_error",
                ).model_copy(update={"artifacts": timeout_artifacts})
                return ChatResponse(
                    response=timeout_response,
                )
        sync_resp = await _build_sync_response(
            prepared=prepared,
            result=result,
            started=started,
            token_budget=token_budget,
            byok_budget=container.byok_budget,
            mutation_journal=mutation_journal,
            redis_client=container.cache_redis_client,
        )
        return sync_resp
    finally:
        try:
            await permit.release()
        finally:
            if lease is not None:
                await lease.release()
            if sync_resp is None:
                await release_budget_reservation(prepared, token_budget, container.byok_budget)
        if sync_resp is not None and sync_resp.response.status == "completed":
            schedule_post_turn_compaction(
                tasks=container.background_tasks,
                compactor=container.compactor,
                graph=prepared.graph,
                run_config=prepared.run_config,
                model_name=container.settings.llm.model,
                stateless=prepared.stateless,
                thread_leases=container.thread_leases,
                space_id=prepared.space.space_id,
                chat_id=prepared.space.chat_id,
            )


@router.post("/chat")
async def chat_stream(
    payload: ChatRequest,
    raw_request: Request,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    token_budget: Annotated[TokenBudget, Depends(get_token_budget)],
    cancel_registry: Annotated[RunCancellationRegistry, Depends(get_cancel_registry)],
    input_guards: Annotated[tuple[InputGuard, ...], Depends(get_input_guards)],
    mutation_journal: Annotated[JournalStore, Depends(get_mutation_journal)],
    x_trace_id: Annotated[str | None, Header(alias="X-Trace-Id")] = None,
) -> StreamingResponse:
    prepared = await prepare_run_input(
        payload,
        raw_request,
        container,
        limiter,
        token_budget,
        cancel_registry,
        x_trace_id,
        input_guards=input_guards,
        channel="chat",
    )
    return await _stream_prepared_run(
        container=container,
        prepared=prepared,
        cancel_registry=cancel_registry,
        token_budget=token_budget,
        mutation_journal=mutation_journal,
    )


@router.post("/chat/sync", response_model=ChatResponse)
async def chat_sync(
    payload: ChatRequest,
    raw_request: Request,
    response: Response,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    token_budget: Annotated[TokenBudget, Depends(get_token_budget)],
    cancel_registry: Annotated[RunCancellationRegistry, Depends(get_cancel_registry)],
    input_guards: Annotated[tuple[InputGuard, ...], Depends(get_input_guards)],
    mutation_journal: Annotated[JournalStore, Depends(get_mutation_journal)],
    x_trace_id: Annotated[str | None, Header(alias="X-Trace-Id")] = None,
) -> ChatResponse | Response:
    started = time.perf_counter()
    prepared = await prepare_run_input(
        payload,
        raw_request,
        container,
        limiter,
        token_budget,
        cancel_registry,
        x_trace_id,
        input_guards=input_guards,
        channel="chat_sync",
    )
    try:
        return await _invoke_prepared_sync(
            container=container,
            response=response,
            prepared=prepared,
            token_budget=token_budget,
            mutation_journal=mutation_journal,
            started=started,
            raw_request=raw_request,
        )
    except ClientDisconnected:
        # The HTTP peer has gone; the graph and lease were already stopped and released.
        return Response(status_code=204)


@router.post("/chat/resume")
async def chat_resume_stream(
    payload: ResumeRequest,
    raw_request: Request,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    token_budget: Annotated[TokenBudget, Depends(get_token_budget)],
    cancel_registry: Annotated[RunCancellationRegistry, Depends(get_cancel_registry)],
    mutation_journal: Annotated[JournalStore, Depends(get_mutation_journal)],
    x_trace_id: Annotated[str | None, Header(alias="X-Trace-Id")] = None,
) -> StreamingResponse:
    prepared = await prepare_run_input(
        payload,
        raw_request,
        container,
        limiter,
        token_budget,
        cancel_registry,
        x_trace_id,
        channel="resume",
    )
    return await _stream_prepared_run(
        container=container,
        prepared=prepared,
        cancel_registry=cancel_registry,
        token_budget=token_budget,
        mutation_journal=mutation_journal,
    )


@router.post("/chat/resume/sync", response_model=ChatResponse)
async def chat_resume_sync(
    payload: ResumeRequest,
    raw_request: Request,
    response: Response,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    token_budget: Annotated[TokenBudget, Depends(get_token_budget)],
    cancel_registry: Annotated[RunCancellationRegistry, Depends(get_cancel_registry)],
    mutation_journal: Annotated[JournalStore, Depends(get_mutation_journal)],
    x_trace_id: Annotated[str | None, Header(alias="X-Trace-Id")] = None,
) -> ChatResponse | Response:
    started = time.perf_counter()
    prepared = await prepare_run_input(
        payload,
        raw_request,
        container,
        limiter,
        token_budget,
        cancel_registry,
        x_trace_id,
        channel="resume",
    )
    try:
        return await _invoke_prepared_sync(
            container=container,
            response=response,
            prepared=prepared,
            token_budget=token_budget,
            mutation_journal=mutation_journal,
            started=started,
            raw_request=raw_request,
        )
    except ClientDisconnected:
        # The HTTP peer has gone; the graph and lease were already stopped and released.
        return Response(status_code=204)
