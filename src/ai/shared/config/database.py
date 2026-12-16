"""Database and persistence configuration segregated per storage engine."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from ai.shared.config.base import EnvConfigBase, validate_http_url


class PostgresConfig(EnvConfigBase):
    """PostgreSQL configuration for LangGraph checkpointer and persistence."""

    database_url: SecretStr = Field(default=SecretStr(""))
    # Stateful LangGraph runs share this pool with durable memory. The previous
    # 10-connection default serialized checkpoint I/O under the 64-run bulkhead.
    pg_pool_min_size: int = Field(default=4, ge=1, le=50)
    pg_pool_max_size: int = Field(default=64, ge=1, le=100)
    pg_pool_timeout_seconds: float = Field(default=10.0, gt=0.0)
    pg_setup_on_startup: bool = Field(default=True)
    pg_checkpoint_retention_days: int = Field(default=30, ge=1, le=365)

    @property
    def is_configured(self) -> bool:
        return bool(self.database_url.get_secret_value().strip())

    @field_validator("database_url")
    @classmethod
    def _validate_postgres_url(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if raw and not raw.startswith(("postgresql://", "postgres://")):
            raise ValueError("DATABASE_URL must start with postgresql:// or postgres://")
        return SecretStr(raw)

    @model_validator(mode="after")
    def _validate_pool_bounds(self) -> Self:
        if self.pg_pool_max_size < self.pg_pool_min_size:
            raise ValueError("pg_pool_max_size must be greater than or equal to pg_pool_min_size")
        return self


class RedisConfig(EnvConfigBase):
    """Redis configuration split across control-plane state and ephemeral cache tiers."""

    redis_url: SecretStr = Field(default=SecretStr("redis://localhost:6379"))
    redis_cache_url: SecretStr = Field(default=SecretStr(""))
    redis_socket_connect_timeout: float = Field(default=1.5, gt=0.0, le=30.0)
    redis_socket_timeout: float = Field(default=2.0, gt=0.0, le=30.0)
    redis_max_connections: int = Field(default=100, ge=10, le=2000)
    redis_stream_max_connections: int = Field(default=200, ge=10, le=5000)

    @property
    def is_configured(self) -> bool:
        return bool(self.redis_url.get_secret_value().strip())

    @property
    def effective_cache_url(self) -> str:
        """Return dedicated cache Redis URL when configured, else fall back to `redis_url`."""
        return (
            self.redis_cache_url.get_secret_value().strip()
            or self.redis_url.get_secret_value().strip()
        )

    @field_validator("redis_url", "redis_cache_url")
    @classmethod
    def _validate_redis_url(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if raw and not raw.startswith(("redis://", "rediss://")):
            raise ValueError("Redis URL must start with redis:// or rediss://")
        return SecretStr(raw)


class QdrantConfig(EnvConfigBase):
    """Qdrant vector store configuration."""

    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: SecretStr = Field(default=SecretStr(""))
    qdrant_timeout_seconds: int = Field(default=10, ge=1, le=120)
    qdrant_prefer_grpc: bool = Field(default=False)
    qdrant_grpc_port: int = Field(default=6334, ge=1, le=65535)

    @property
    def is_configured(self) -> bool:
        return bool(self.qdrant_url.strip())

    @field_validator("qdrant_url")
    @classmethod
    def _validate_qdrant_url(cls, value: str) -> str:
        return validate_http_url(value, label="QDRANT_URL")


class DatabaseConfig(BaseModel):
    """Aggregate persistence settings grouped by engine."""

    model_config = ConfigDict(frozen=True)

    postgres: PostgresConfig = Field(default_factory=PostgresConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)


__all__ = ["DatabaseConfig", "PostgresConfig", "QdrantConfig", "RedisConfig"]
