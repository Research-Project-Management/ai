"""Root orchestrator execution policy loaded from the environment."""

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from ai.shared.config.base import EnvConfigBase


class OrchestratorConfig(EnvConfigBase):
    """Bounded orchestration policy (`ORCHESTRATOR_*`)."""

    model_config = SettingsConfigDict(env_prefix="ORCHESTRATOR_")

    max_rounds: int = Field(default=3, ge=1, le=12)


__all__ = ["OrchestratorConfig"]
