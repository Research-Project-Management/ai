"""Assembled `editor_agent` vertical-slice module."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from ai.agent_runtime.workflow.registry import ToolSpec
from ai.agents.editor.adapters.gateway.contracts import EditorGateway
from ai.agents.editor.adapters.gateway.http import HttpEditorGateway
from ai.agents.editor.adapters.github.client import HttpGitHubArtifactClient
from ai.agents.editor.adapters.github.contracts import GitHubArtifactGateway
from ai.agents.editor.application.config import EditorAgentConfig
from ai.agents.editor.application.service import EditorApplication
from ai.agents.editor.capabilities.tools.contracts import EditorToolRegistry
from ai.agents.editor.capabilities.tools.registry import (
    build_default_editor_tool_registry,
)
from ai.agents.editor.entrypoint import build_editor_agent_definition
from ai.shared.config.agents import EditorConfig
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.hooks import ToolHook
from ai.shared.llm.factory import ChatRunnable
from ai.shared.resilience.circuit_breaker import CircuitBreaker


@dataclass(frozen=True)
class EditorModule:
    """Assembled Flux LaTeX Editor dependencies exposed for Composition Root wiring."""

    gateway: EditorGateway
    tool_registry: EditorToolRegistry
    agent_definition: AgentDefinition


def build_editor_module(
    *,
    llm: ChatRunnable,
    config: EditorConfig | None = None,
    agent_config: EditorAgentConfig | None = None,
    gateway: EditorGateway | None = None,
    tool_registry: EditorToolRegistry | None = None,
    http_client: httpx.AsyncClient | None = None,
    backend_url: str = "http://127.0.0.1:18300",
    internal_api_key: str = "",
    circuit_breaker: CircuitBreaker | None = None,
    artifact_client: GitHubArtifactGateway | None = None,
    hooks: Sequence[ToolHook] = (),
    shared_tools: Sequence[ToolSpec] = (),
) -> EditorModule:
    """Assemble Pages gateway adapter, tool registry, and `editor_agent` definition."""
    cfg = config or EditorConfig()
    active_gateway: EditorGateway = gateway or HttpEditorGateway(
        base_url=backend_url,
        timeout_seconds=cfg.timeout_seconds,
        http_client=http_client,
        internal_api_key=internal_api_key,
        circuit_breaker=circuit_breaker,
    )
    active_artifact_client: GitHubArtifactGateway = artifact_client or HttpGitHubArtifactClient(
        http_client=http_client,
    )
    active_tools = (
        tool_registry or build_default_editor_tool_registry(artifact_client=active_artifact_client)
    ).with_tools(shared_tools)
    eff_agent_cfg = agent_config or EditorAgentConfig(
        max_steps=cfg.max_steps,
        tool_timeout_seconds=cfg.timeout_seconds,
        timeout_seconds=min(300.0, max(45.0, cfg.timeout_seconds * cfg.max_steps)),
        max_patches_per_turn=cfg.max_patches_per_turn,
        viewport_radius_lines=cfg.viewport_radius_lines,
        max_file_chars=cfg.max_file_chars,
        hitl_policy=cfg.hitl_policy,
    )
    app = EditorApplication(gateway=active_gateway, tool_registry=active_tools)
    agent_definition = build_editor_agent_definition(
        llm,
        app,
        config=eff_agent_cfg,
        hooks=hooks,
    )
    return EditorModule(
        gateway=active_gateway,
        tool_registry=active_tools,
        agent_definition=agent_definition,
    )


__all__ = ["EditorModule", "build_editor_module"]
