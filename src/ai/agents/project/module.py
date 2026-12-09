"""Assembled `project_agent` vertical-slice module."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from ai.agents.project.gateway.contracts import ProjectGateway
from ai.agents.project.gateway.http import HttpProjectGateway
from ai.agents.project.tools.application import ProjectApplication
from ai.agents.project.tools.contracts import ProjectToolRegistry
from ai.agents.project.tools.registry import build_default_project_tool_registry
from ai.agents.project.workflow.graph import build_project_agent_spec
from ai.shared.config.agents import ProjectConfig
from ai.shared.contracts.agent_spec import AgentSpec
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable
from ai.shared.resilience.circuit_breaker import CircuitBreaker
from ai.shared.workflow.plan import ToolAgentConfig
from ai.shared.workflow.registry import ToolSpec


@dataclass(frozen=True)
class ProjectModule:
    """Assembled Flux Project Management dependencies exposed for Composition Root wiring."""

    gateway: ProjectGateway
    tool_registry: ProjectToolRegistry
    agent_spec: AgentSpec


def build_project_module(
    *,
    llm: ChatRunnable,
    config: ProjectConfig | None = None,
    agent_config: ToolAgentConfig | None = None,
    gateway: ProjectGateway | None = None,
    tool_registry: ProjectToolRegistry | None = None,
    http_client: httpx.AsyncClient | None = None,
    backend_url: str = "http://127.0.0.1:18300",
    internal_api_key: str = "",
    circuit_breaker: CircuitBreaker | None = None,
    hooks: Sequence[ToolHook] = (),
    shared_tools: Sequence[ToolSpec] = (),
) -> ProjectModule:
    """Assemble Project gateway facade, tool registry, and `project_agent` AgentSpec."""
    cfg = config or ProjectConfig()
    active_gateway: ProjectGateway = gateway or HttpProjectGateway(
        base_url=backend_url,
        timeout_seconds=cfg.timeout_seconds,
        http_client=http_client,
        internal_api_key=internal_api_key,
        circuit_breaker=circuit_breaker,
    )
    active_tools = (tool_registry or build_default_project_tool_registry()).with_tools(shared_tools)
    eff_agent_cfg = agent_config or ToolAgentConfig(
        max_steps=cfg.max_steps,
        tool_timeout_seconds=cfg.timeout_seconds,
        timeout_seconds=min(300.0, max(45.0, cfg.timeout_seconds * cfg.max_steps)),
        hitl_policy=cfg.hitl_policy,
    )
    app = ProjectApplication(gateway=active_gateway, tool_registry=active_tools)
    spec = build_project_agent_spec(
        llm,
        app,
        config=eff_agent_cfg,
        hooks=hooks,
    )
    return ProjectModule(
        gateway=active_gateway,
        tool_registry=active_tools,
        agent_spec=spec,
    )


__all__ = ["ProjectModule", "build_project_module"]
