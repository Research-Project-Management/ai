"""Registry contract for specialists available to the root orchestrator."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum

from ai.shared.contracts.agents.definition import RESERVED_NODE_NAMES, AgentDefinition


class AgentName(StrEnum):
    """Canonical registered specialist identifiers."""

    EDITOR = "editor_agent"
    PROJECT = "project_agent"
    EXPERIMENT = "experiment_agent"
    RAG = "rag_agent"
    LIBRARY = "library_agent"
    WEB_SEARCH = "web_search_agent"


class AgentRegistry:
    """Immutable, validated catalog of specialists available to the root graph."""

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
        self._by_name = by_name
        self._definitions = tuple(ordered)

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
        if not excluded_names or not (excluded_names & self.names):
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


__all__ = ["AgentName", "AgentRegistry"]
