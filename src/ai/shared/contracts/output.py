"""Post-generation output validation port and draft value."""

from __future__ import annotations

from typing import Any, Protocol

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field

from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem


class DraftOutput(BaseModel):
    """Immutable output draft passed through output guards before delivery."""

    model_config = ConfigDict(frozen=True)

    content: str
    citations: tuple[CitationItem, ...] = ()
    artifacts: dict[str, Any] = Field(default_factory=dict)
    agent_outputs: tuple[AgentResult, ...] = ()


class OutputGuard(Protocol):
    """Verify or transform a draft before it is delivered to the caller."""

    async def validate(
        self,
        draft: DraftOutput,
        state: Any,
        config: RunnableConfig,
    ) -> DraftOutput: ...


__all__ = ["DraftOutput", "OutputGuard"]
