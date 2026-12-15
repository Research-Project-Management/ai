"""Space memory CRUD endpoints scoped by `space_id`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from ai.api.kernel.admission.dependencies import get_container
from ai.api.kernel.admission.security import verify_internal_key
from ai.api.kernel.container import RuntimeContainerPort
from ai.shared.contracts.memory import MemoryEntry, SpaceMemory

router = APIRouter(tags=["memory"], dependencies=[Depends(verify_internal_key)])


class PutMemoryRequest(BaseModel):
    value: str = Field(..., min_length=1, max_length=500)


class MemoryListResponse(BaseModel):
    space_id: str
    entries: list[MemoryEntry]


class MemoryDeleteResponse(BaseModel):
    space_id: str
    key: str
    deleted: bool


class MemoryClearResponse(BaseModel):
    space_id: str
    deleted_count: int


def _resolve_memory(container: RuntimeContainerPort) -> SpaceMemory:
    if container.space_memory is not None:
        return container.space_memory
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Space memory store is not configured.",
    )


@router.get("/spaces/{space_id}/memory", response_model=MemoryListResponse)
async def list_space_memory(
    space_id: str,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> MemoryListResponse:
    """List durable preference entries stored for a space."""
    memory = _resolve_memory(container)
    entries = await memory.list(space_id, limit=limit)
    return MemoryListResponse(space_id=space_id, entries=entries)


@router.put("/spaces/{space_id}/memory/{key}", response_model=MemoryEntry)
async def put_space_memory(
    space_id: str,
    key: str,
    payload: PutMemoryRequest,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> MemoryEntry:
    """Create or update a space preference entry on behalf of the user."""
    memory = _resolve_memory(container)
    try:
        return await memory.put(space_id, key=key, value=payload.value, source="user")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.delete("/spaces/{space_id}/memory/{key}", response_model=MemoryDeleteResponse)
async def delete_space_memory(
    space_id: str,
    key: str,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> MemoryDeleteResponse:
    """Delete a single preference key from a space."""
    memory = _resolve_memory(container)
    deleted = await memory.delete(space_id, key=key)
    return MemoryDeleteResponse(space_id=space_id, key=key.strip().lower(), deleted=deleted)


@router.delete("/spaces/{space_id}/memory", response_model=MemoryClearResponse)
async def clear_space_memory(
    space_id: str,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> MemoryClearResponse:
    """Clear all stored preferences for a space."""
    memory = _resolve_memory(container)
    count = await memory.clear(space_id)
    return MemoryClearResponse(space_id=space_id, deleted_count=count)
