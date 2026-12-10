"""Deterministic per-agent and per-run token and USD cost accounting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenUsage:
    """Immutable token and USD cost record for a single agent or model call."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("Token counts must be non-negative.")
        if self.cost_usd < 0.0:
            raise ValueError("cost_usd must be non-negative.")

    @property
    def total_tokens(self) -> int:
        """Return combined input and output token count."""
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )


class RunCostTracker:
    """Accumulate token consumption and USD spend across orchestrator and specialist agents."""

    def __init__(self) -> None:
        self._by_agent: dict[str, TokenUsage] = {}

    def record(self, agent: str, usage: TokenUsage) -> None:
        """Add `usage` to the running total for `agent`."""
        name = agent.strip() or "unknown"
        current = self._by_agent.get(name, TokenUsage())
        self._by_agent[name] = current + usage

    def for_agent(self, agent: str) -> TokenUsage:
        """Return cumulative `TokenUsage` recorded for `agent`."""
        return self._by_agent.get(agent.strip() or "unknown", TokenUsage())

    def usage_by_agent(self) -> dict[str, TokenUsage]:
        """Return a shallow snapshot mapping each agent name to its cumulative `TokenUsage`."""
        return dict(self._by_agent)

    @property
    def total_input_tokens(self) -> int:
        """Total input tokens recorded across all agents."""
        return sum(usage.input_tokens for usage in self._by_agent.values())

    @property
    def total_output_tokens(self) -> int:
        """Total output tokens recorded across all agents."""
        return sum(usage.output_tokens for usage in self._by_agent.values())

    @property
    def total_tokens(self) -> int:
        """Total input + output tokens recorded across all agents."""
        return sum(usage.total_tokens for usage in self._by_agent.values())

    @property
    def total_cost_usd(self) -> float:
        """Total USD cost recorded across all agents."""
        return sum(usage.cost_usd for usage in self._by_agent.values())


__all__ = ["RunCostTracker", "TokenUsage"]
