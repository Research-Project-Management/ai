"""Token budget configuration scoped per Flux space."""

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from ai.shared.config.base import EnvConfigBase


class TokenBudgetConfig(EnvConfigBase):
    """Sliding-window token budget configuration (`TOKEN_BUDGET_*`)."""

    model_config = SettingsConfigDict(env_prefix="TOKEN_BUDGET_")

    enabled: bool = True
    max_tokens_per_window: int = Field(default=500_000, ge=1)
    window_seconds: int = Field(default=86_400, ge=1, le=2_592_000)
    max_cost_usd: float | None = Field(default=None, ge=0.0)


__all__ = ["TokenBudgetConfig"]
