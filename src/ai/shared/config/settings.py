"""Root configuration aggregate and settings loader."""

import ipaddress
from typing import Self
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.shared.config.agents import (
    EditorConfig,
    ExperimentConfig,
    LibraryConfig,
    ProjectConfig,
)
from ai.shared.config.byok_budget import ByokBudgetConfig
from ai.shared.config.chat import ChatConfig
from ai.shared.config.database import DatabaseConfig
from ai.shared.config.embedding import EmbeddingConfig
from ai.shared.config.llm import LLMConfig
from ai.shared.config.orchestrator import OrchestratorConfig
from ai.shared.config.rag import IngestionConfig, RagConfig, RerankConfig
from ai.shared.config.rate_limit import RateLimitConfig
from ai.shared.config.server import ServerConfig
from ai.shared.config.token_budget import TokenBudgetConfig
from ai.shared.config.web_search import WebSearchConfig


def _is_loopback_url(raw_url: str) -> bool:
    host = (urlparse(raw_url.strip()).hostname or "").strip().lower()
    if host in {"localhost", "localhost.localdomain"}:
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        # Hostname is a DNS name rather than a literal IP address.
        return False
    return addr.is_loopback or addr.is_unspecified


class Settings(BaseModel):
    """Root immutable configuration aggregate validated at startup."""

    model_config = ConfigDict(frozen=True)

    server: ServerConfig = Field(default_factory=ServerConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    token_budget: TokenBudgetConfig = Field(default_factory=TokenBudgetConfig)
    byok_budget: ByokBudgetConfig = Field(default_factory=ByokBudgetConfig)
    chat: ChatConfig = Field(default_factory=ChatConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)
    rag: RagConfig = Field(default_factory=RagConfig)
    web_search: WebSearchConfig = Field(default_factory=WebSearchConfig)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    library: LibraryConfig = Field(default_factory=LibraryConfig)
    editor: EditorConfig = Field(default_factory=EditorConfig)
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)

    @model_validator(mode="after")
    def _validate_production_readiness(self) -> Self:
        if self.server.is_production:
            missing_roles = tuple(
                role
                for role, key in (
                    ("default", self.llm.default_api_key),
                    ("orchestrator", self.llm.orchestrator_api_key),
                    ("execution", self.llm.execution_api_key),
                )
                if not key.get_secret_value().strip()
            )
            if missing_roles:
                raise ValueError(
                    "LLM_DEFAULT_API_KEY, LLM_ORCHESTRATOR_API_KEY and "
                    "LLM_EXECUTION_API_KEY are required; missing: "
                    f"{', '.join(missing_roles)}"
                )
            if not self.database.postgres.is_configured:
                raise ValueError("DATABASE_URL must be set when APP_ENV=production")
            if not self.database.redis.is_configured or _is_loopback_url(
                self.database.redis.redis_url.get_secret_value()
            ):
                raise ValueError(
                    "REDIS_URL must be set to a non-loopback host when APP_ENV=production"
                )
            if not self.database.qdrant.is_configured or _is_loopback_url(
                self.database.qdrant.qdrant_url
            ):
                raise ValueError(
                    "QDRANT_URL must be set to a non-loopback host when APP_ENV=production"
                )
        return self


def load_settings() -> Settings:
    """Load and validate application settings from environment variables."""
    return Settings()


__all__ = ["Settings", "load_settings"]
