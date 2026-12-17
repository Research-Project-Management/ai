"""Composition contracts for the root orchestration node suite."""

from __future__ import annotations

from dataclasses import dataclass, field

from langgraph.store.base import BaseStore

from ai.shared.contracts.memory import SpaceMemory
from ai.shared.extensions.skills import SkillRegistry


@dataclass(frozen=True)
class OrchestratorExtensions:
    """Optional runtime extensions shared across root orchestrator nodes."""

    store: BaseStore | None = None
    space_memory: SpaceMemory | None = None
    skill_registry: SkillRegistry = field(default_factory=SkillRegistry)


__all__ = ["OrchestratorExtensions"]
