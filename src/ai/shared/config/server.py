"""Server and API gateway configuration."""

from enum import StrEnum
from typing import Any, Self

from pydantic import Field, SecretStr, field_validator, model_validator

from ai.shared.config.base import EnvConfigBase, validate_http_url


class AppEnvironment(StrEnum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TEST = "test"


class ServerConfig(EnvConfigBase):
    """Runtime server, environment mode, and internal gateway auth settings."""

    app_env: AppEnvironment = AppEnvironment.DEVELOPMENT
    host: str = Field(default="0.0.0.0", min_length=1)
    port: int = Field(default=18420, ge=1024, le=65535)
    internal_api_key: SecretStr = Field(default=SecretStr(""))
    backend_url: str = Field(default="http://127.0.0.1:18300")
    log_format: str = ""
    uvicorn_workers: int = Field(default=0, ge=0, le=512)
    uvicorn_graceful_shutdown_seconds: int = Field(default=30, ge=1, le=600)
    uvicorn_forwarded_allow_ips: str = Field(default="127.0.0.1", min_length=1)
    http_max_connections: int = Field(default=200, ge=10, le=2000)
    http_max_keepalive_connections: int = Field(default=50, ge=5, le=500)
    http_keepalive_expiry_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    http_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    health_timeout_seconds: float = Field(default=2.0, gt=0.0, le=30.0)
    max_concurrent_runs: int = Field(default=64, ge=1, le=2000)
    max_concurrent_runs_per_space: int = Field(default=16, ge=1, le=500)

    @field_validator("backend_url")
    @classmethod
    def _validate_backend_url(cls, value: str) -> str:
        return validate_http_url(
            value,
            allow_empty=False,
            strip_trailing_slash=True,
            label="BACKEND_URL",
        )

    @field_validator("uvicorn_workers", mode="before")
    @classmethod
    def _coerce_optional_workers(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return 0
        return value

    @field_validator("uvicorn_forwarded_allow_ips", mode="before")
    @classmethod
    def _coerce_forwarded_ips(cls, value: Any) -> str:
        if isinstance(value, str):
            return value.strip() or "127.0.0.1"
        return "127.0.0.1"

    @property
    def is_production(self) -> bool:
        return self.app_env == AppEnvironment.PRODUCTION

    @property
    def requires_strict_security(self) -> bool:
        return self.app_env in (AppEnvironment.PRODUCTION, AppEnvironment.STAGING)

    @model_validator(mode="after")
    def _validate_production_security(self) -> Self:
        if self.requires_strict_security:
            raw_key = self.internal_api_key.get_secret_value().strip()
            if not raw_key:
                raise ValueError(f"INTERNAL_API_KEY must be set when APP_ENV={self.app_env.value}")
            lowered = raw_key.lower()
            if lowered.startswith(("change-me", "changeme", "replace-me", "placeholder")) or (
                lowered in {"secret", "password", "your-api-key", "your-internal-api-key"}
            ):
                raise ValueError(
                    f"INTERNAL_API_KEY must not be a placeholder value when APP_ENV={self.app_env.value}"
                )
        return self


__all__ = ["AppEnvironment", "ServerConfig"]
