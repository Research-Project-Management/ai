"""Decoupled run command endpoints (`POST /runs`) and resumable SSE stream (`GET /events`)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Annotated
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ai.api.kernel.admission.dependencies import (
    get_cancel_registry,
    get_container,
    get_input_guards,
    get_mutation_journal,
    get_rate_limiter,
    get_token_budget,
)
from ai.api.kernel.admission.limits import (
    rate_limit_headers,
)
from ai.api.kernel.admission.security import (
    verify_internal_key,
)
from ai.api.kernel.container import RuntimeContainerPort
from ai.api.kernel.lifecycle.commands import build_command_events
from ai.api.kernel.lifecycle.execution import acquire_thread_lease, start_background_run
from ai.api.kernel.lifecycle.preparation import prepare_run_input
from ai.api.kernel.schemas import ChatRequest, ResumeRequest
from ai.shared.contracts.identity.space import CanonicalSpaceId
from ai.shared.contracts.input import InputGuard
from ai.shared.contracts.rate_limit import RateLimiter
from ai.shared.contracts.run_control import RunCancellationRegistry
from ai.shared.contracts.stream import StreamUnavailableError
from ai.shared.resilience.mutations import JournalStore
from ai.shared.resilience.timeout.propagation import attach_budget
from ai.shared.resilience.token_budget import TokenBudget

router = APIRouter(tags=["runs"], dependencies=[Depends(verify_internal_key)])


class RunAcceptedResponse(BaseModel):
    """Response returned immediately when a detached background run starts."""

    run_id: str
    chat_id: str
    space_id: str
    space_type: str
    trace_id: str
    status: str = "running"


def _parse_after_seq(after_seq: int, last_event_id: str | None) -> int:
    if last_event_id and last_event_id.strip().isdigit():
        return max(after_seq, int(last_event_id.strip()))
    return max(0, after_seq)


async def _dedup_or_launch(
    *,
    chat_id: str,
    payload: ChatRequest | ResumeRequest,
    raw_request: Request,
    response: Response,
    container: RuntimeContainerPort,
    limiter: RateLimiter,
    token_budget: TokenBudget,
    cancel_registry: RunCancellationRegistry,
    mutation_journal: JournalStore,
    x_trace_id: str | None,
    idempotency_key: str | None,
    input_guards: tuple[InputGuard, ...] = (),
) -> RunAcceptedResponse:
    req_key = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None
    space_id = payload.space_id.strip()
    if req_key is not None and space_id:
        existing_run_id = await container.stream_hub.get_request_run(space_id, chat_id, req_key)
        if existing_run_id is not None:
            existing_state = await container.stream_hub.status(space_id, chat_id)
            run_status = (
                existing_state.status
                if existing_state is not None and existing_state.run_id == existing_run_id
                else "running"
            )
            return RunAcceptedResponse(
                run_id=existing_run_id,
                chat_id=chat_id,
                space_id=space_id,
                space_type=payload.space_type,
                trace_id=(x_trace_id or "").strip(),
                status=run_status,
            )

    prepared = await prepare_run_input(
        payload,
        raw_request,
        container,
        limiter,
        token_budget,
        cancel_registry,
        x_trace_id,
        input_guards=input_guards,
    )
    prepared = replace(
        prepared,
        run_config=attach_budget(prepared.run_config, container.settings.chat.timeout_seconds),
    )
    for k, v in rate_limit_headers(prepared.limit_result).items():
        response.headers[k] = v

    space = prepared.space
    run_id = uuid4().hex
    if req_key is not None:
        try:
            claimed = await container.stream_hub.claim_request_run(
                space.space_id, space.chat_id, req_key, run_id
            )
        except StreamUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": "idempotency_unavailable",
                    "message": "Idempotency store is temporarily unavailable. Please retry.",
                },
            ) from exc
        if not claimed:
            existing_run_id = await container.stream_hub.get_request_run(
                space.space_id, space.chat_id, req_key
            )
            if existing_run_id is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={
                        "error": "idempotency_race",
                        "message": "Could not resolve the idempotent run claim. Please retry.",
                    },
                )
            existing_state = await container.stream_hub.status(space.space_id, space.chat_id)
            return RunAcceptedResponse(
                run_id=existing_run_id,
                chat_id=space.chat_id,
                space_id=space.space_id,
                space_type=space.space_type,
                trace_id=space.trace_id,
                status=(
                    existing_state.status
                    if existing_state is not None and existing_state.run_id == existing_run_id
                    else "running"
                ),
            )
    if prepared.command_reply is not None:
        lease = await acquire_thread_lease(container, space, stateless=prepared.stateless)
        try:
            try:
                await container.stream_hub.start_run(space.space_id, space.chat_id, run_id)
            except StreamUnavailableError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={
                        "error": "stream_unavailable",
                        "message": "Event stream store is temporarily unavailable. Please retry.",
                    },
                ) from exc
            for ev_type, data in build_command_events(space, prepared.command_reply):
                await container.stream_hub.publish(
                    space.space_id, space.chat_id, run_id, ev_type, data
                )
            await container.stream_hub.close(
                space.space_id, space.chat_id, run_id, status="completed"
            )
            return RunAcceptedResponse(
                run_id=run_id,
                chat_id=space.chat_id,
                space_id=space.space_id,
                space_type=space.space_type,
                trace_id=space.trace_id,
                status="completed",
            )
        finally:
            if lease is not None:
                await lease.release()

    run_id, _ = await start_background_run(
        container=container,
        prepared=prepared,
        cancel_registry=cancel_registry,
        token_budget=token_budget,
        mutation_journal=mutation_journal,
    )
    return RunAcceptedResponse(
        run_id=run_id,
        chat_id=space.chat_id,
        space_id=space.space_id,
        space_type=space.space_type,
        trace_id=space.trace_id,
    )


@router.post(
    "/threads/{chat_id}/runs",
    response_model=RunAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_thread_run(
    chat_id: str,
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
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> RunAcceptedResponse:
    """Accept a user turn, acquire the thread lease, and run LangGraph in the background."""
    bound_payload = payload.model_copy(update={"chat_id": chat_id, "stateless": False})
    return await _dedup_or_launch(
        chat_id=chat_id,
        payload=bound_payload,
        raw_request=raw_request,
        response=response,
        container=container,
        limiter=limiter,
        token_budget=token_budget,
        cancel_registry=cancel_registry,
        mutation_journal=mutation_journal,
        x_trace_id=x_trace_id,
        idempotency_key=idempotency_key,
        input_guards=input_guards,
    )


@router.post(
    "/threads/{chat_id}/runs/resume",
    response_model=RunAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def resume_thread_run(
    chat_id: str,
    payload: ResumeRequest,
    raw_request: Request,
    response: Response,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
    limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
    token_budget: Annotated[TokenBudget, Depends(get_token_budget)],
    cancel_registry: Annotated[RunCancellationRegistry, Depends(get_cancel_registry)],
    mutation_journal: Annotated[JournalStore, Depends(get_mutation_journal)],
    x_trace_id: Annotated[str | None, Header(alias="X-Trace-Id")] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> RunAcceptedResponse:
    """Accept a HITL resume decision and continue the graph in the background."""
    bound_payload = payload.model_copy(update={"chat_id": chat_id})
    return await _dedup_or_launch(
        chat_id=chat_id,
        payload=bound_payload,
        raw_request=raw_request,
        response=response,
        container=container,
        limiter=limiter,
        token_budget=token_budget,
        cancel_registry=cancel_registry,
        mutation_journal=mutation_journal,
        x_trace_id=x_trace_id,
        idempotency_key=idempotency_key,
    )


@router.get("/threads/{chat_id}/events")
async def stream_thread_events(
    chat_id: str,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
    space_id: Annotated[CanonicalSpaceId, Query()],
    after_seq: Annotated[int, Query(ge=0)] = 0,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
) -> Response:
    """Attach to an active or recently settled thread stream from `after_seq` / `Last-Event-ID`."""
    state = await container.stream_hub.status(space_id, chat_id)
    if state is None:
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    cursor = _parse_after_seq(after_seq, last_event_id)
    if state.oldest_seq and cursor < state.oldest_seq - 1:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "stream_cursor_expired",
                "message": "The requested stream cursor is no longer retained; resync the run state.",
                "run_id": state.run_id,
                "requested_seq": cursor,
                "oldest_seq": state.oldest_seq,
            },
        )

    async def _gen() -> AsyncIterator[str]:
        async for env in container.stream_hub.subscribe(space_id, chat_id, after_seq=cursor):
            yield env.to_sse()

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
