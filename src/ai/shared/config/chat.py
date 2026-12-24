"""Conversation execution configuration."""

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from ai.shared.config.base import EnvConfigBase


class ChatConfig(EnvConfigBase):
    """End-to-end deadline for one conversation request (`CHAT_*`)."""

    model_config = SettingsConfigDict(env_prefix="CHAT_")

    timeout_seconds: float = Field(default=90.0, gt=0.0, le=300.0)


__all__ = ["ChatConfig"]
