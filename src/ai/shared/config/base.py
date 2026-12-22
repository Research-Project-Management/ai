"""Base configuration class for immutable, environment-backed settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_AI_REPO_ROOT = Path(__file__).resolve().parents[4]
_ENV_FILE = _AI_REPO_ROOT / ".env"


class EnvConfigBase(BaseSettings):
    """Canonical base class shared by all domain config models."""

    model_config = SettingsConfigDict(
        # Startup must not depend on the process current working directory.
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )


def validate_http_url(
    value: str,
    *,
    allow_empty: bool = True,
    strip_trailing_slash: bool = False,
    label: str = "URL setting",
) -> str:
    """Validate and normalize an HTTP/HTTPS URL configuration value."""
    stripped = value.strip()
    if strip_trailing_slash:
        stripped = stripped.rstrip("/")
    if not stripped:
        if not allow_empty:
            raise ValueError(f"{label} must not be empty")
        return ""
    if not stripped.startswith(("http://", "https://")):
        raise ValueError(f"{label} must start with http:// or https://")
    return stripped


__all__ = ["EnvConfigBase", "validate_http_url"]
