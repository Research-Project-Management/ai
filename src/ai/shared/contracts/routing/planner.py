"""Planner port used by the orchestrator routing layer."""

from __future__ import annotations

from typing import Any, Protocol

from langchain_core.runnables import RunnableConfig

from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.run_control import RunUsage


class RoutePlanner(Protocol):
    """Plan direct or specialist execution for one validated turn."""

    async def plan(
        self,
        state: Any,
        registry: AgentRegistry,
        config: RunnableConfig,
    ) -> tuple[RouteDecision, RunUsage]: ...


__all__ = ["RoutePlanner"]
