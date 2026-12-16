"""Extension discovery and space MCP endpoints backed by `RuntimeContainerPort` DI."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, ValidationError

from ai.api.kernel.admission.dependencies import get_container
from ai.api.kernel.admission.security import verify_internal_key
from ai.api.kernel.container import RuntimeContainerPort
from ai.shared.extensions.commands import SlashCommandInfo
from ai.shared.extensions.mcp import (
    McpServerConfig,
    McpServerStatus,
    StreamableHttpMcpTransport,
    scrub_mcp_secrets,
)
from ai.shared.extensions.presets import AgentPreset
from ai.shared.extensions.skills import SkillSummary

router = APIRouter(tags=["extensions"], dependencies=[Depends(verify_internal_key)])


class CommandListResponse(BaseModel):
    commands: list[SlashCommandInfo]


class PresetListResponse(BaseModel):
    presets: list[AgentPreset]


class SkillListResponse(BaseModel):
    skills: list[SkillSummary]
    digest: str


class McpUpsertRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=512)
    tool_loading: Literal["eager", "on_demand"] = "eager"
    enabled: bool = True
    headers: dict[str, str] = Field(default_factory=dict)


class McpServerListResponse(BaseModel):
    space_id: str
    servers: list[McpServerStatus]


class McpDeleteResponse(BaseModel):
    deleted: bool
    slug: str


@router.get("/commands", response_model=CommandListResponse)
async def list_commands(
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> CommandListResponse:
    """List supported slash commands for Composer `/` autocomplete."""
    return CommandListResponse(commands=list(container.command_registry.list()))


@router.get("/presets", response_model=PresetListResponse)
async def list_presets(
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> PresetListResponse:
    """List immutable version-pinned Agent Presets."""
    return PresetListResponse(presets=list(container.preset_registry.list()))


@router.get("/skills", response_model=SkillListResponse)
async def list_skills(
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> SkillListResponse:
    """List progressively disclosed skills with their catalog SHA-256 digest."""
    return SkillListResponse(
        skills=list(container.skill_registry.list_summaries()),
        digest=container.skill_registry.digest,
    )


@router.get("/spaces/{space_id}/mcp", response_model=McpServerListResponse)
async def list_space_mcp_servers(
    space_id: str,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> McpServerListResponse:
    """List registered Streamable HTTP MCP servers for a space."""
    return McpServerListResponse(
        space_id=space_id,
        servers=await container.mcp_registry.alist_servers(space_id),
    )


@router.put("/spaces/{space_id}/mcp/{slug}", response_model=McpServerStatus)
async def upsert_space_mcp_server(
    space_id: str,
    slug: str,
    payload: McpUpsertRequest,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> McpServerStatus:
    """Register or update a tenant-scoped MCP server configuration."""
    try:
        cfg = McpServerConfig(
            slug=slug,
            url=payload.url,
            tool_loading=payload.tool_loading,
            enabled=payload.enabled,
            headers=payload.headers,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=exc.errors(include_context=False),
        ) from exc
    return await container.mcp_registry.aupsert(space_id, cfg)


@router.delete("/spaces/{space_id}/mcp/{slug}", response_model=McpDeleteResponse)
async def delete_space_mcp_server(
    space_id: str,
    slug: str,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> McpDeleteResponse:
    """Remove a tenant-scoped MCP server registration."""
    return McpDeleteResponse(
        deleted=await container.mcp_registry.adelete(space_id, slug),
        slug=slug,
    )


@router.post("/spaces/{space_id}/mcp/{slug}/refresh", response_model=McpServerStatus)
async def refresh_space_mcp_server(
    space_id: str,
    slug: str,
    container: Annotated[RuntimeContainerPort, Depends(get_container)],
) -> McpServerStatus:
    """Refresh tool descriptors from a registered space MCP server."""
    cfg = await container.mcp_registry.aget_config(space_id, slug)
    if cfg is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"MCP server '{slug}' is not registered in space '{space_id}'.",
        )
    transport = StreamableHttpMcpTransport(cfg, client=container.shared_http_client)
    try:
        tools = await container.mcp_registry.refresh(space_id, cfg.slug, transport)
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        # Redact any registered MCP header secrets before surfacing upstream errors.
        detail = scrub_mcp_secrets(str(exc), tuple(cfg.headers.values()))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to refresh MCP server '{cfg.slug}': {detail}",
        ) from exc
    return McpServerStatus(
        slug=cfg.slug,
        url=cfg.url,
        tool_loading=cfg.tool_loading,
        enabled=cfg.enabled,
        tool_count=len(tools),
    )
