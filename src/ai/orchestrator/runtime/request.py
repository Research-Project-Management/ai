"""Transport-neutral request contract prepared for runtime execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from ai.shared.contracts.identity.space import SpaceContext
from ai.shared.contracts.model_binding import ResolvedModelBinding
from ai.shared.contracts.rate_limit import RateLimitResult
from ai.shared.contracts.reception import InputEnvelope
from ai.shared.contracts.run_control import RunUsage
from ai.shared.llm.override import LLMOverride
from ai.shared.resilience.token_budget import TokenBudget, TokenReservation


@dataclass(frozen=True, slots=True)
class PreparedRun:
    """Validated, rate-limited, and graph-ready execution context."""

    space: SpaceContext
    limit_result: RateLimitResult
    run_config: RunnableConfig
    llm_override: LLMOverride | None
    model_binding: ResolvedModelBinding
    budget_scope: str
    graph: CompiledStateGraph
    graph_input: Any
    stateless: bool
    input_envelope: InputEnvelope | None = None
    command_reply: str | None = None
    budget_reservation: TokenReservation | None = None


def effective_token_budget(
    budget: TokenBudget,
    override: LLMOverride | None,
    byok_budget: TokenBudget | None = None,
) -> TokenBudget | None:
    """Select the budget ledger for a platform or BYOK model call."""
    if override is not None and override.is_byok:
        return byok_budget
    return budget


def budget_scope(space_id: str, override: LLMOverride | None) -> str:
    """Return the stable budget ledger key for this run."""
    if override is not None and override.is_byok:
        return f"byok:{override.key_fingerprint()}"
    return space_id


async def release_budget_reservation(
    prepared: PreparedRun,
    token_budget: TokenBudget,
    byok_budget: TokenBudget | None,
) -> None:
    """Release admission reservation when graph execution never starts."""
    if prepared.budget_reservation is None:
        return
    budget = effective_token_budget(token_budget, prepared.llm_override, byok_budget)
    if budget is not None:
        await budget.settle(prepared.budget_scope, prepared.budget_reservation, RunUsage())


__all__ = [
    "PreparedRun",
    "budget_scope",
    "effective_token_budget",
    "release_budget_reservation",
]
