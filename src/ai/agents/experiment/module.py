"""Assembled `experiment_agent` vertical-slice module (Outermost Shell of Micro-Concentric Slice)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from ai.agents.experiment.adapters.http import HttpExperimentGateway
from ai.agents.experiment.capabilities.application.contracts import ExperimentToolRegistry
from ai.agents.experiment.capabilities.application.hydration import ExperimentApplication
from ai.agents.experiment.capabilities.application.registry import (
    build_default_experiment_tool_registry,
)
from ai.agents.experiment.domain.ports import ExperimentGateway
from ai.agents.experiment.entrypoint import build_experiment_agent_definition
from ai.shared.config.agents import ExperimentConfig
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable
from ai.shared.resilience.circuit_breaker import CircuitBreaker
from ai.shared.workflow.plan import ToolAgentConfig
from ai.shared.workflow.registry import ToolSpec


@dataclass(frozen=True)
class ExperimentModule:
    """Assembled Flux Scientific Experiments dependencies exposed exclusively to Composition Root."""

    gateway: ExperimentGateway
    tool_registry: ExperimentToolRegistry
    application: ExperimentApplication
    agent_definition: AgentDefinition


def build_experiment_module(
    *,
    llm: ChatRunnable,
    config: ExperimentConfig | None = None,
    agent_config: ToolAgentConfig | None = None,
    gateway: ExperimentGateway | None = None,
    tool_registry: ExperimentToolRegistry | None = None,
    http_client: httpx.AsyncClient | None = None,
    backend_url: str = "http://127.0.0.1:18300",
    internal_api_key: str = "",
    circuit_breaker: CircuitBreaker | None = None,
    hooks: Sequence[ToolHook] = (),
    shared_tools: Sequence[ToolSpec] = (),
) -> ExperimentModule:
    """Wire Driven HTTP Adapter -> Ring 1 Application -> Driving LangGraph Workflow (`0%` skip)."""
    cfg = config or ExperimentConfig()
    active_gateway: ExperimentGateway = gateway or HttpExperimentGateway(
        base_url=backend_url,
        timeout_seconds=cfg.timeout_seconds,
        http_client=http_client,
        internal_api_key=internal_api_key,
        circuit_breaker=circuit_breaker,
    )
    active_tools = (tool_registry or build_default_experiment_tool_registry()).with_tools(
        shared_tools
    )
    app = ExperimentApplication(
        gateway=active_gateway,
        tool_registry=active_tools,
    )
    eff_agent_cfg = agent_config or ToolAgentConfig(
        max_steps=cfg.max_steps,
        tool_timeout_seconds=cfg.timeout_seconds,
        timeout_seconds=min(300.0, max(45.0, cfg.timeout_seconds * cfg.max_steps)),
        hitl_policy=cfg.hitl_policy,
    )
    agent_definition = build_experiment_agent_definition(
        llm,
        app,
        config=eff_agent_cfg,
        hooks=hooks,
    )
    return ExperimentModule(
        gateway=active_gateway,
        tool_registry=active_tools,
        application=app,
        agent_definition=agent_definition,
    )


__all__ = ["ExperimentModule", "build_experiment_module"]
