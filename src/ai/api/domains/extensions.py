"""Extension discovery endpoints backed by `RuntimeContainerPort` DI."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from ai.api.kernel.admission.dependencies import get_container
from ai.api.kernel.admission.security import verify_internal_key
from ai.api.kernel.container import RuntimeContainerPort
from ai.shared.extensions.commands import SlashCommandInfo

router = APIRouter(tags=["extensions"], dependencies=[Depends(verify_internal_key)])


class CommandListResponse(BaseModel):
    commands: list[SlashCommandInfo]


@router.get("/commands", response_model=CommandListResponse)
async def list_commands(
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> CommandListResponse:
    """List supported slash commands for Composer `/` autocomplete."""
    return CommandListResponse(commands=list(container.command_registry.list()))
