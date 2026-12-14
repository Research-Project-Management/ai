"""Assembled `library_agent` vertical-slice module."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from ai.agents.library.adapters.gateway.contracts import LibraryGateway
from ai.agents.library.adapters.gateway.http import HttpLibraryGateway
from ai.agents.library.capabilities.tools.application import LibraryApplication
from ai.agents.library.capabilities.tools.contracts import LibraryToolRegistry
from ai.agents.library.capabilities.tools.registry import build_default_tool_registry
from ai.agents.library.entrypoint import build_library_agent_definition
from ai.shared.config.agents import LibraryConfig
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable
from ai.shared.resilience.circuit_breaker import CircuitBreaker
from ai.shared.workflow.events import ToolEventPublisher
from ai.shared.workflow.plan import ToolAgentConfig
from ai.shared.workflow.registry import ToolSpec


@dataclass(frozen=True)
class LibraryModule:
    """Assembled Flux Library dependencies exposed for Composition Root wiring."""

    gateway: LibraryGateway
    tool_registry: LibraryToolRegistry
    agent_definition: AgentDefinition


def build_library_module(
    *,
    llm: ChatRunnable,
    config: LibraryConfig | None = None,
    agent_config: ToolAgentConfig | None = None,
    gateway: LibraryGateway | None = None,
    tool_registry: LibraryToolRegistry | None = None,
    http_client: httpx.AsyncClient | None = None,
    backend_url: str = "http://127.0.0.1:18300",
    internal_api_key: str = "",
    circuit_breaker: CircuitBreaker | None = None,
    event_publisher: ToolEventPublisher | None = None,
    hooks: Sequence[ToolHook] = (),
    shared_tools: Sequence[ToolSpec] = (),
) -> LibraryModule:
    """Assemble Library gateway adapter, tool registry, and `library_agent` definition."""
    cfg = config or LibraryConfig()
    effective_max_items = (
        cfg.max_items_per_call
        if "max_items_per_call" in cfg.model_fields_set
        else max(cfg.max_items_per_call, 25)
    )
    active_gateway: LibraryGateway = gateway or HttpLibraryGateway(
        base_url=backend_url,
        timeout_seconds=cfg.timeout_seconds,
        max_items_per_call=effective_max_items,
        http_client=http_client,
        internal_api_key=internal_api_key,
        circuit_breaker=circuit_breaker,
    )
    active_tools = (tool_registry or build_default_tool_registry()).with_tools(shared_tools)
    eff_agent_cfg = agent_config or ToolAgentConfig(
        max_steps=cfg.max_steps,
        tool_timeout_seconds=cfg.timeout_seconds,
        timeout_seconds=min(300.0, max(30.0, cfg.timeout_seconds * cfg.max_steps)),
        hitl_policy=cfg.hitl_policy,
    )
    app = LibraryApplication(gateway=active_gateway, tool_registry=active_tools)
    agent_definition = build_library_agent_definition(
        llm,
        app,
        config=eff_agent_cfg,
        event_publisher=event_publisher,
        hooks=hooks,
    )
    return LibraryModule(
        gateway=active_gateway,
        tool_registry=active_tools,
        agent_definition=agent_definition,
    )


__all__ = ["LibraryModule", "build_library_module"]
