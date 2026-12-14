"""Cache boundary used by the RAG agent composition root."""

from collections.abc import Sequence
from typing import Protocol

from ai.shared.contracts.agents.result import AgentResult


class ResponseCache(Protocol):
    """Read/write boundary for cacheable standalone RAG responses."""

    async def get(
        self,
        *,
        space_id: str,
        query: str,
        source_ids: Sequence[str] = (),
        source_types: Sequence[str] = (),
    ) -> AgentResult | None: ...

    async def set(
        self,
        *,
        space_id: str,
        query: str,
        source_ids: Sequence[str] = (),
        source_types: Sequence[str] = (),
        output: AgentResult,
    ) -> None: ...
