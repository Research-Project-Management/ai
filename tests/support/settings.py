"""Test Data Builder for the immutable `Settings` aggregate.

Single source of truth for hermetic test configuration: no Postgres, Redis, or Qdrant
endpoints, a fixed internal API key, and a dummy LLM key. Tests override only what the
scenario under test cares about.
"""

from __future__ import annotations

from typing import Any

from pydantic import SecretStr

from ai.shared.config.database import (
    DatabaseConfig,
    PostgresConfig,
    QdrantConfig,
    RedisConfig,
)
from ai.shared.config.llm import LLMConfig
from ai.shared.config.server import AppEnvironment, ServerConfig
from ai.shared.config.settings import Settings

DEFAULT_INTERNAL_KEY = "test-key"
DEFAULT_LLM_KEY = "test-llm-key"


def build_hermetic_database() -> DatabaseConfig:
    """Database section with every external endpoint disabled."""
    return DatabaseConfig(
        postgres=PostgresConfig(database_url=SecretStr("")),
        redis=RedisConfig(redis_url=SecretStr(""), redis_cache_url=SecretStr("")),
        qdrant=QdrantConfig(qdrant_url=""),
    )


def build_settings(*, internal_api_key: str = DEFAULT_INTERNAL_KEY, **sections: Any) -> Settings:
    """Build hermetic `Settings`; keyword `sections` replace whole config sections.

    Example: `build_settings(internal_api_key="k", rate_limit=RateLimitConfig(enabled=True))`.
    """
    base: dict[str, Any] = {
        "server": ServerConfig(
            app_env=AppEnvironment.TEST,
            internal_api_key=SecretStr(internal_api_key),
        ),
        "llm": LLMConfig(_env_file=None, api_keys=SecretStr(DEFAULT_LLM_KEY)),
        "database": build_hermetic_database(),
    }
    base.update(sections)
    return Settings(**base)
