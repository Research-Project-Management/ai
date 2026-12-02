"""Thread inspection, cooperative cancellation, and checkpoint lifecycle endpoints."""

import asyncio
from collections.abc import Mapping
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, status
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple

from ai.api.dependencies import (
    bind_run_context,
    extract_bearer_token,
    get_cancel_registry,
    get_checkpointer,
    get_container,
    get_mutation_journal,
    verify_internal_key,
)
from ai.api.schemas import (
    SpaceThreadsDeleteResponse,
    ThreadCancelResponse,
    ThreadCheckpointsResponse,
    ThreadDeleteResponse,
    ThreadRewindRequest,
    ThreadRewindResponse,
    ThreadStateResponse,
    TurnRevertRequest,
    TurnRevertResponse,
)
from ai.bootstrap import AppContainer
from ai.orchestrator.rewind import (
    CheckpointNotFoundError,
    list_thread_checkpoints,
    rewind_thread_state,
)
from ai.shared.contracts.audit import ModelCallRecord
from ai.shared.contracts.run_control import RunCancellationRegistry, ThreadBusyError, ThreadLease
from ai.shared.gateway.transport import BackendTransport
from ai.shared.resilience.mutations import (
    JournalStore,
    MutationRevertError,
    RevertStepResult,
    revert_turn_mutations,
)

router = APIRouter(tags=["threads"], dependencies=[Depends(verify_internal_key)])


def _assert_thread_in_space(metadata: Mapping[str, Any] | None, space_id: str) -> None:
    owner_space = (metadata or {}).get("space_id")
    if owner_space != space_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found in space",
        )


async def _load_space_thread(
    checkpointer: BaseCheckpointSaver,
    *,
    chat_id: str,
    space_id: str,
) -> CheckpointTuple | None:
    saved = await checkpointer.aget_tuple({"configurable": {"thread_id": chat_id}})
    if saved is None:
        return None
    _assert_thread_in_space(saved.metadata, space_id)
    return saved


@router.get("/threads/{chat_id}/state", response_model=ThreadStateResponse)
async def get_thread_state(
    chat_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
    space_id: Annotated[str, Query(min_length=1)],
) -> ThreadStateResponse:
    """Inspect current checkpointed state and pending HITL interrupts for a thread."""
    run_config: RunnableConfig = {"configurable": {"thread_id": chat_id}}
    snapshot = await container.root_graph.aget_state(run_config)
    stream_hub = getattr(container, "stream_hub", None)
    stream_state = await stream_hub.status(space_id, chat_id) if stream_hub is not None else None
    if snapshot.metadata is None and snapshot.created_at is None:
        return ThreadStateResponse(
            chat_id=chat_id,
            space_id=space_id,
            exists=stream_state is not None,
            status="running" if stream_state and stream_state.status == "running" else "empty",
            active_run_id=stream_state.run_id if stream_state and stream_state.status == "running" else None,
            last_seq=stream_state.last_seq if stream_state else 0,
        )

    _assert_thread_in_space(snapshot.metadata, space_id)
    values = snapshot.values if isinstance(snapshot.values, dict) else {}
    messages = values.get("messages") or []
    interrupts = [item.value for item in snapshot.interrupts] if snapshot.interrupts else []
    resolved_status = (
        "running"
        if stream_state and stream_state.status == "running"
        else "interrupted"
        if interrupts
        else "idle"
    )

    return ThreadStateResponse(
        chat_id=chat_id,
        space_id=space_id,
        exists=True,
        status=resolved_status,
        active_run_id=stream_state.run_id if stream_state and stream_state.status == "running" else None,
        last_seq=stream_state.last_seq if stream_state else 0,
        message_count=len(messages) if isinstance(messages, list) else 0,
        route=str(values.get("route")) if values.get("route") else None,
        interrupts=interrupts,
    )


@router.post("/threads/{chat_id}/cancel", response_model=ThreadCancelResponse)
async def cancel_thread_run(
    chat_id: str,
    cancel_registry: Annotated[RunCancellationRegistry, Depends(get_cancel_registry)],
    space_id: Annotated[str, Query(min_length=1)],
) -> ThreadCancelResponse:
    """Signal cooperative cancellation for any active streaming run on `(space_id, chat_id)`."""
    await cancel_registry.request_cancel(space_id, chat_id)
    return ThreadCancelResponse(chat_id=chat_id, space_id=space_id, status="cancelling")


async def _acquire_thread_lease(
    container: AppContainer,
    space_id: str,
    chat_id: str,
) -> ThreadLease | None:
    """Acquire an exclusive thread lease if configured, translating busy contention to HTTP 409."""
    thread_leases: Any = getattr(container, "thread_leases", None)
    if thread_leases is None:
        return None
    try:
        lease: ThreadLease | None = await thread_leases.acquire(space_id, chat_id)
    except ThreadBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Thread is currently busy with an active run.",
        ) from exc
    if lease is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Thread is currently busy with an active run.",
        )
    return lease


@router.delete("/threads/{chat_id}", response_model=ThreadDeleteResponse)
async def delete_thread(
    chat_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
    checkpointer: Annotated[BaseCheckpointSaver, Depends(get_checkpointer)],
    space_id: Annotated[str, Query(min_length=1)],
) -> ThreadDeleteResponse:
    """Delete checkpoints belonging to `chat_id` inside `space_id`."""
    saved = await _load_space_thread(checkpointer, chat_id=chat_id, space_id=space_id)
    if saved is None:
        return ThreadDeleteResponse(chat_id=chat_id, space_id=space_id, deleted=False)

    lease = await _acquire_thread_lease(container, space_id, chat_id)
    try:
        await checkpointer.adelete_thread(chat_id)
    finally:
        if lease is not None:
            await lease.release()
    return ThreadDeleteResponse(chat_id=chat_id, space_id=space_id, deleted=True)


@router.delete("/spaces/{space_id}/threads", response_model=SpaceThreadsDeleteResponse)
async def delete_space_threads(
    space_id: str,
    checkpointer: Annotated[BaseCheckpointSaver, Depends(get_checkpointer)],
) -> SpaceThreadsDeleteResponse:
    """Purge all persisted checkpoints belonging to a Flux space."""
    thread_ids: set[str] = set()
    async for checkpoint_tuple in checkpointer.alist(None, filter={"space_id": space_id}):
        configurable = checkpoint_tuple.config.get("configurable") or {}
        tid = configurable.get("thread_id")
        if isinstance(tid, str) and tid:
            thread_ids.add(tid)

    sem = asyncio.Semaphore(10)

    async def _delete_one(tid: str) -> None:
        async with sem:
            await checkpointer.adelete_thread(tid)

    if thread_ids:
        await asyncio.gather(*(_delete_one(tid) for tid in thread_ids))

    return SpaceThreadsDeleteResponse(space_id=space_id, deleted_threads=len(thread_ids))


def _resolve_agent_backend_url(settings: Any, agent: str) -> str:
    clean_agent = agent.strip().lower().removesuffix("_agent")
    default_url = str(getattr(getattr(settings, "project", None), "backend_url", "") or "")
    if clean_agent == "editor":
        editor_cfg = getattr(settings, "editor", None)
        return str(getattr(editor_cfg, "backend_url", "") or default_url)
    if clean_agent == "library":
        library_cfg = getattr(settings, "library", None)
        return str(getattr(library_cfg, "backend_url", "") or default_url)
    return default_url


def _build_revert_transport(
    container: AppContainer,
    *,
    service: str,
    agent: str = "",
) -> BackendTransport:
    settings = container.settings
    return BackendTransport(
        base_url=_resolve_agent_backend_url(settings, agent),
        service=service,
        error_factory=MutationRevertError,
        http_client=container.shared_http_client,
        internal_api_key=settings.server.internal_api_key.get_secret_value().strip(),
    )


def _make_transport_resolver(container: AppContainer, *, service: str) -> Any:
    cache: dict[str, BackendTransport] = {}

    def _resolve(record: Any) -> BackendTransport:
        agent = str(getattr(record, "agent", "") or "").strip().lower().removesuffix("_agent")
        cached = cache.get(agent)
        if cached is not None:
            return cached
        built = _build_revert_transport(container, service=service, agent=agent)
        cache[agent] = built
        return built

    return _resolve


@router.post("/turns/{trace_id}/revert", response_model=TurnRevertResponse)
async def revert_turn(
    trace_id: str,
    raw_request: Request,
    container: Annotated[AppContainer, Depends(get_container)],
    journal: Annotated[JournalStore, Depends(get_mutation_journal)],
    space_id: Annotated[str, Query(min_length=1)],
    body: Annotated[TurnRevertRequest | None, Body()] = None,
) -> TurnRevertResponse:
    """Execute LIFO compensating HTTP actions for mutations recorded in `trace_id`."""
    resolver = _make_transport_resolver(container, service="Revert")
    with bind_run_context(delegation_token=extract_bearer_token(raw_request)):
        results = await revert_turn_mutations(
            journal,
            space_id=space_id,
            trace_id=trace_id,
            transport_resolver=resolver,
            entity_ids=body.entity_ids if body is not None else None,
        )

    return TurnRevertResponse(
        trace_id=trace_id,
        space_id=space_id,
        reverted_count=sum(1 for item in results if item.status == "reverted"),
        results=results,
    )


@router.get("/threads/{chat_id}/checkpoints", response_model=ThreadCheckpointsResponse)
async def get_thread_checkpoints(
    chat_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
    checkpointer: Annotated[BaseCheckpointSaver, Depends(get_checkpointer)],
    space_id: Annotated[str, Query(min_length=1)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ThreadCheckpointsResponse:
    """List recent LangGraph checkpoints for `chat_id` inside `space_id`."""
    saved = await _load_space_thread(checkpointer, chat_id=chat_id, space_id=space_id)
    if saved is None:
        return ThreadCheckpointsResponse(chat_id=chat_id, space_id=space_id, checkpoints=[])

    checkpoints = await list_thread_checkpoints(container.root_graph, chat_id=chat_id, limit=limit)
    return ThreadCheckpointsResponse(
        chat_id=chat_id,
        space_id=space_id,
        checkpoints=checkpoints,
    )


@router.post("/threads/{chat_id}/rewind", response_model=ThreadRewindResponse)
async def rewind_thread(
    chat_id: str,
    raw_request: Request,
    body: ThreadRewindRequest,
    container: Annotated[AppContainer, Depends(get_container)],
    checkpointer: Annotated[BaseCheckpointSaver, Depends(get_checkpointer)],
    journal: Annotated[JournalStore, Depends(get_mutation_journal)],
    space_id: Annotated[str, Query(min_length=1)],
) -> ThreadRewindResponse:
    """Rewind LangGraph conversation head to a past checkpoint and optionally undo turn mutations."""
    saved = await _load_space_thread(checkpointer, chat_id=chat_id, space_id=space_id)
    if saved is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found",
        )

    lease = await _acquire_thread_lease(container, space_id, chat_id)
    try:
        try:
            new_id, msg_count = await rewind_thread_state(
                container.root_graph,
                chat_id=chat_id,
                checkpoint_id=body.checkpoint_id,
                space_id=space_id,
            )
        except CheckpointNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

        all_results: list[RevertStepResult] = []
        trace_ids = [tid.strip() for tid in body.revert_trace_ids if tid and tid.strip()]
        if trace_ids:
            resolver = _make_transport_resolver(container, service="Rewind")
            with bind_run_context(delegation_token=extract_bearer_token(raw_request)):
                for tid in reversed(trace_ids):
                    step_results = await revert_turn_mutations(
                        journal,
                        space_id=space_id,
                        trace_id=tid,
                        transport_resolver=resolver,
                    )
                    all_results.extend(step_results)

        return ThreadRewindResponse(
            chat_id=chat_id,
            space_id=space_id,
            target_checkpoint_id=body.checkpoint_id,
            new_checkpoint_id=new_id,
            message_count=msg_count,
            reverted_count=sum(1 for item in all_results if item.status == "reverted"),
            revert_results=all_results,
        )
    finally:
        if lease is not None:
            await lease.release()


@router.get("/spaces/{space_id}/traces/{trace_id}/audit", response_model=list[ModelCallRecord])
async def get_trace_audit(
    space_id: str,
    trace_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
) -> list[ModelCallRecord]:
    """Return recorded model-visible calls for `(space_id, trace_id)`."""
    return await container.audit_store.list_by_trace(space_id, trace_id)
