"""BYOK-specific quota configuration."""

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from ai.shared.config.base import EnvConfigBase


class ByokBudgetConfig(EnvConfigBase):
    """Sliding-window quota applied per BYOK credential fingerprint."""

    model_config = SettingsConfigDict(env_prefix="BYOK_BUDGET_")

    enabled: bool = True
    max_tokens_per_window: int = Field(default=250_000, ge=1)
    window_seconds: int = Field(default=86_400, ge=1, le=2_592_000)
    max_cost_usd: float | None = Field(default=None, ge=0.0)


__all__ = ["ByokBudgetConfig"]
