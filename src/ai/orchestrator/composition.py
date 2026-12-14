"""Composition contracts for the root orchestration node suite."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx
from langgraph.store.base import BaseStore

from ai.shared.contracts.memory import SpaceMemory
from ai.shared.extensions.mcp import McpWorkspaceRegistry
from ai.shared.extensions.presets import PresetRegistry
from ai.shared.extensions.skills import SkillRegistry


@dataclass(frozen=True)
class OrchestratorExtensions:
    """Optional runtime extensions shared across root orchestrator nodes."""

    store: BaseStore | None = None
    space_memory: SpaceMemory | None = None
    skill_registry: SkillRegistry = field(default_factory=SkillRegistry)
    preset_registry: PresetRegistry = field(default_factory=PresetRegistry)
    mcp_registry: McpWorkspaceRegistry = field(default_factory=McpWorkspaceRegistry)
    http_client: httpx.AsyncClient | None = None


__all__ = ["OrchestratorExtensions"]
