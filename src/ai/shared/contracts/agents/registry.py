"""Registry contract for specialists available to the root orchestrator."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from ai.shared.contracts.agents.definition import RESERVED_NODE_NAMES, AgentDefinition


class AgentName(StrEnum):
    """Canonical registered specialist identifiers."""

    EDITOR = "editor_agent"
    PROJECT = "project_agent"
    EXPERIMENT = "experiment_agent"
    RAG = "rag_agent"
    LIBRARY = "library_agent"
    WEB_SEARCH = "web_search_agent"


_INTENT_HINT_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "editor": AgentName.EDITOR.value,
        "edit": AgentName.EDITOR.value,
        "writing": AgentName.EDITOR.value,
        "project": AgentName.PROJECT.value,
        "experiment": AgentName.EXPERIMENT.value,
        "experiments": AgentName.EXPERIMENT.value,
        "rag": AgentName.RAG.value,
        "library": AgentName.LIBRARY.value,
        "web": AgentName.WEB_SEARCH.value,
        "web_search": AgentName.WEB_SEARCH.value,
    }
)


def normalize_intent_hint(value: object) -> str | None:
    """Normalize UI-friendly specialist aliases to one routing contract."""
    if not isinstance(value, str):
        return None
    clean = value.strip().lower()
    if not clean:
        return None
    return _INTENT_HINT_ALIASES.get(clean, clean)


@dataclass(frozen=True, slots=True, init=False)
class AgentRegistry:
    """Immutable, validated catalog of specialists available to the root graph."""

    _by_name: Mapping[str, AgentDefinition]
    _definitions: tuple[AgentDefinition, ...]

    def __init__(self, definitions: Iterable[AgentDefinition] = ()) -> None:
        by_name: dict[str, AgentDefinition] = {}
        ordered: list[AgentDefinition] = []
        for agent_definition in definitions:
            if agent_definition.name in RESERVED_NODE_NAMES:
                raise ValueError(
                    f"Agent name '{agent_definition.name}' collides with reserved root node"
                )
            if agent_definition.name in by_name:
                raise ValueError(f"Duplicate agent name: {agent_definition.name}")
            by_name[agent_definition.name] = agent_definition
            ordered.append(agent_definition)
        object.__setattr__(self, "_by_name", MappingProxyType(by_name))
        object.__setattr__(self, "_definitions", tuple(ordered))

    @property
    def definitions(self) -> tuple[AgentDefinition, ...]:
        return self._definitions

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._by_name.keys())

    @property
    def is_empty(self) -> bool:
        return len(self._definitions) == 0

    def get(self, name: str) -> AgentDefinition | None:
        return self._by_name.get(name)

    def without(self, excluded_names: frozenset[str]) -> AgentRegistry:
        """Return a filtered registry omitting ``excluded_names``."""
        if not excluded_names or self._by_name.keys().isdisjoint(excluded_names):
            return self
        return AgentRegistry(
            agent_definition
            for agent_definition in self._definitions
            if agent_definition.name not in excluded_names
        )

    def format_catalog(self) -> str:
        return "\n".join(
            f"- **{agent_definition.name}**: {agent_definition.description}"
            for agent_definition in self._definitions
        )


__all__ = ["AgentName", "AgentRegistry", "normalize_intent_hint"]
