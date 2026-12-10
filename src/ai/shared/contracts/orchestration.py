"""Shared orchestration ports, registry, and guard contracts."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import StrEnum
from typing import Any, Protocol

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.agent_spec import (
    RESERVED_NODE_NAMES,
    AgentOutput,
    AgentSpec,
    RoutingDecision,
)
from ai.shared.contracts.citations import CitationItem
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.session import ContextBudget, SessionSummary


class AgentName(StrEnum):
    """Canonical registered specialist identifiers."""

    EDITOR = "editor_agent"
    PROJECT = "project_agent"
    EXPERIMENT = "experiment_agent"
    RAG = "rag_agent"
    LIBRARY = "library_agent"
    WEB_SEARCH = "web_search_agent"


class AgentRegistry:
    """Immutable, validated catalog of specialist agents available to the root graph."""

    def __init__(self, specs: Iterable[AgentSpec] = ()) -> None:
        by_name: dict[str, AgentSpec] = {}
        ordered: list[AgentSpec] = []
        for spec in specs:
            if spec.name in RESERVED_NODE_NAMES:
                raise ValueError(f"Agent name '{spec.name}' collides with reserved root node")
            if spec.name in by_name:
                raise ValueError(f"Duplicate agent name: {spec.name}")
            by_name[spec.name] = spec
            ordered.append(spec)
        self._by_name = by_name
        self._specs = tuple(ordered)

    @property
    def specs(self) -> tuple[AgentSpec, ...]:
        return self._specs

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._by_name.keys())

    @property
    def is_empty(self) -> bool:
        return len(self._specs) == 0

    def get(self, name: str) -> AgentSpec | None:
        return self._by_name.get(name)

    def without(self, excluded_names: frozenset[str]) -> AgentRegistry:
        """Return a filtered `AgentRegistry` omitting `excluded_names`."""
        if not excluded_names or not (excluded_names & self.names):
            return self
        return AgentRegistry(spec for spec in self._specs if spec.name not in excluded_names)

    def format_catalog(self) -> str:
        return "\n".join(f"- **{s.name}**: {s.description}" for s in self._specs)


class RoutePlanner(Protocol):
    """Protocol for routing and multi-agent task planning."""

    async def plan(
        self,
        state: Any,
        registry: AgentRegistry,
        config: RunnableConfig,
    ) -> tuple[RoutingDecision, RunUsage]: ...


class ContextWindowPolicy(Protocol):
    """Protocol for bounding conversation history sent to LLMs."""

    def select_messages(
        self,
        messages: Sequence[BaseMessage],
        *,
        summary: SessionSummary | None = None,
        budget: ContextBudget | None = None,
    ) -> list[BaseMessage]: ...


class DraftOutput(BaseModel):
    """Immutable pre-delivery output passed through the OutputGuard chain."""

    model_config = ConfigDict(frozen=True)

    content: str
    citations: tuple[CitationItem, ...] = ()
    artifacts: dict[str, Any] = Field(default_factory=dict)
    agent_outputs: tuple[AgentOutput, ...] = ()


class OutputGuard(Protocol):
    """Post-generation verification or transformation step in the output pipeline."""

    async def validate(
        self,
        draft: DraftOutput,
        state: Any,
        config: RunnableConfig,
    ) -> DraftOutput: ...


class InputGuardViolation(ValueError):
    """Raised when inbound messages violate an InputGuard policy."""


class InputGuard(Protocol):
    """Pre-execution validation or sanitization policy for inbound messages."""

    async def validate_messages(
        self,
        messages: Sequence[BaseMessage],
        config: RunnableConfig,
    ) -> list[BaseMessage]: ...


__all__ = [
    "AgentName",
    "AgentRegistry",
    "ContextWindowPolicy",
    "DraftOutput",
    "InputGuard",
    "InputGuardViolation",
    "OutputGuard",
    "RoutePlanner",
]
