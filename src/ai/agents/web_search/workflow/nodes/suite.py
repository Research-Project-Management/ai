"""Standardized 5-stage node container (`plan`, `retrieve`, `grade`, `synthesize`, `ground`)."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from ai.agents.web_search.capabilities.fetch.ladder import UrlFetchLadder
from ai.agents.web_search.capabilities.search.registry import SearchProviderRegistry
from ai.agents.web_search.workflow.contracts import WebSearchAgentConfig
from ai.agents.web_search.workflow.grader import CoverageGrader, build_coverage_grader
from ai.agents.web_search.workflow.grounding import WebGrounding
from ai.agents.web_search.workflow.nodes.grade import run_grade
from ai.agents.web_search.workflow.nodes.ground import run_ground
from ai.agents.web_search.workflow.nodes.plan import run_plan
from ai.agents.web_search.workflow.nodes.retrieve import run_retrieve
from ai.agents.web_search.workflow.nodes.synthesize import run_synthesize
from ai.agents.web_search.workflow.state import WebSearchState
from ai.shared.llm.factory import ChatRunnable


class WebSearchNodes:
    """Testable DI node suite wired for the `web_search_agent` subgraph."""

    def __init__(
        self,
        *,
        llm: ChatRunnable,
        search_registry: SearchProviderRegistry,
        fetch_ladder: UrlFetchLadder,
        agent_config: WebSearchAgentConfig,
        grader: CoverageGrader | None = None,
    ) -> None:
        self._llm = llm
        self._search_registry = search_registry
        self._fetch_ladder = fetch_ladder
        self._cfg = agent_config
        self._grader: CoverageGrader = grader or build_coverage_grader(llm, agent_config)
        self._grounding = WebGrounding(llm)

    async def plan(self, state: WebSearchState, config: RunnableConfig) -> dict[str, Any]:
        return await run_plan(state, config, llm=self._llm, agent_config=self._cfg)

    async def retrieve(self, state: WebSearchState, config: RunnableConfig) -> dict[str, Any]:
        return await run_retrieve(
            state,
            config,
            search_registry=self._search_registry,
            fetch_ladder=self._fetch_ladder,
            agent_config=self._cfg,
        )

    async def grade(self, state: WebSearchState, config: RunnableConfig) -> dict[str, Any]:
        return await run_grade(state, config, grader=self._grader, agent_config=self._cfg)

    async def synthesize(self, state: WebSearchState, config: RunnableConfig) -> dict[str, Any]:
        return await run_synthesize(state, config, llm=self._llm)

    async def ground(self, state: WebSearchState, config: RunnableConfig) -> dict[str, Any]:
        return await run_ground(state, config, grounding=self._grounding)


__all__ = [
    "WebSearchNodes",
    "run_grade",
    "run_ground",
    "run_plan",
    "run_retrieve",
    "run_synthesize",
]
