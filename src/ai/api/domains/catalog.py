"""Specialist agent capability and LLM model catalog discovery endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends

from ai.api.kernel.admission.dependencies import get_agent_registry
from ai.api.kernel.admission.security import verify_internal_key
from ai.api.kernel.schemas import (
    AgentInfoResponse,
    AgentListResponse,
    ModelListResponse,
)
from ai.shared.config.llm import LLMConfig
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.llm.catalog import list_model_catalog
from ai.shared.llm.pool_router import is_model_unhealthy

router = APIRouter(tags=["agents"], dependencies=[Depends(verify_internal_key)])


@router.get("/agents", response_model=AgentListResponse)
async def list_agents(
    registry: Annotated[AgentRegistry, Depends(get_agent_registry)],
) -> AgentListResponse:
    """Return metadata for all specialist agents registered in the orchestrator."""
    return AgentListResponse(
        agents=[
            AgentInfoResponse(
                name=agent_definition.name,
                description=agent_definition.description,
                capabilities=list(agent_definition.capabilities),
                timeout_seconds=agent_definition.timeout_seconds,
            )
            for agent_definition in registry.definitions
        ]
    )


@router.get("/models", response_model=ModelListResponse)
async def list_models() -> ModelListResponse:
    """Return the platform-approved LLM Model Catalog whitelist, hiding unhealthy models."""
    configured_catalog = LLMConfig().model_catalog_json.strip()
    catalog = list_model_catalog() if configured_catalog else [
        model for model in list_model_catalog() if model.id == "auto"
    ]
    healthy = [
        model
        for model in catalog
        if model.user_selectable and (model.id == "auto" or not is_model_unhealthy(model.id))
    ]
    # Never re-expose a known unhealthy provider just because every selectable
    # model is degraded. Auto is the only safe public fallback.
    auto = next((model for model in catalog if model.id == "auto"), None)
    return ModelListResponse(models=healthy or ([auto] if auto else []))
