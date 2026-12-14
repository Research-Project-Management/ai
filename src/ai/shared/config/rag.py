"""RAG ingestion and reranking configuration."""

import tempfile
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import SettingsConfigDict

from ai.shared.config.base import EnvConfigBase, validate_http_url


class IngestionConfig(EnvConfigBase):
    """Document parsing and structure-aware chunking settings (`INGESTION_*`)."""

    model_config = SettingsConfigDict(env_prefix="INGESTION_")

    chunk_size_tokens: int = Field(default=384, ge=64, le=2048)
    chunk_overlap_tokens: int = Field(default=48, ge=0, le=512)
    max_file_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    max_pages: int = Field(default=300, ge=1, le=2000)
    max_concurrency: int = Field(default=2, ge=1, le=16)
    max_queue_size: int = Field(default=50, ge=1, le=1000)
    job_ttl_seconds: int = Field(default=86400, ge=60, le=604800)
    lazy_max_per_turn: int = Field(default=5, ge=1, le=32)
    lazy_per_file_timeout_seconds: float = Field(default=45.0, gt=0.0, le=300.0)
    lazy_write_behind: bool = Field(default=True)
    worker_mode: Literal["inline", "worker"] = Field(default="inline")
    queue_stream_key: str = Field(default="ai:ingest:queue", min_length=1)
    queue_group_name: str = Field(default="ai-ingest-workers", min_length=1)
    queue_dead_letter_stream_key: str = Field(default="ai:ingest:queue:dlq", min_length=1)
    spool_dir: str = Field(
        default_factory=lambda: str(Path(tempfile.gettempdir()) / "ai-ingest-spool"),
        min_length=1,
    )

    @model_validator(mode="after")
    def _validate_overlap_window(self) -> Self:
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                "INGESTION_CHUNK_OVERLAP_TOKENS must be smaller than chunk_size_tokens"
            )
        return self


class RerankConfig(EnvConfigBase):
    """Cross-encoder reranking, neighbor window expansion, and repacking settings (`RERANK_*`)."""

    model_config = SettingsConfigDict(env_prefix="RERANK_")

    provider: Literal["auto", "remote", "local"] = "auto"
    base_url: str = ""
    api_key: SecretStr = Field(default=SecretStr(""))
    model: str = Field(default="bge-reranker-v2-m3", min_length=1)
    timeout_seconds: float = Field(default=8.0, gt=0.0, le=60.0)
    failure_threshold: int = Field(default=3, ge=1, le=20)
    cooldown_seconds: float = Field(default=30.0, ge=0.0, le=3600.0)
    candidate_pool_size: int = Field(default=48, ge=5, le=100)
    top_k: int = Field(default=6, ge=1, le=30)
    min_score: float = Field(default=0.05, ge=0.0, le=1.0)
    min_chunks_per_scoped_doc: int = Field(default=2, ge=1, le=10)
    max_multi_doc_top_k: int = Field(default=16, ge=2, le=64)
    full_context_max_tokens: int = Field(default=12_000, ge=500, le=32_000)
    neighbor_window: int = Field(default=1, ge=0, le=3)
    neighbor_max_anchors: int = Field(default=4, ge=0, le=12)
    neighbor_max_tokens: int = Field(default=900, ge=256, le=4096)
    self_route_max_tokens: int = Field(default=12_000, ge=1_000, le=64_000)

    @field_validator("base_url")
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        return validate_http_url(value, label="RERANK_BASE_URL")


class RagConfig(EnvConfigBase):
    """Adaptive & Corrective RAG workflow settings (`RAG_*`)."""

    model_config = SettingsConfigDict(env_prefix="RAG_")

    max_attempts: int = Field(default=2, ge=1, le=3)
    max_queries: int = Field(default=3, ge=1, le=4)
    min_passages: int = Field(default=1, ge=1)
    timeout_seconds: float = Field(default=45.0, gt=0.0, le=300.0)
    enable_adaptive_routing: bool = Field(default=True)
    enable_semantic_grading: bool = Field(default=False)
    enable_faithfulness_check: bool = Field(default=False)
    enable_adaptive_faithfulness: bool = Field(default=True)
    response_cache_enabled: bool = Field(default=True)
    response_cache_ttl_seconds: int = Field(default=300, ge=10, le=86400)
    response_cache_key_prefix: str = Field(default="ai:rag:resp", min_length=1)
    crag_correct_score: float = Field(default=0.45, ge=0.0, le=1.0)
    crag_incorrect_score: float = Field(default=0.18, ge=0.0, le=1.0)
    max_grade_passages: int = Field(default=5, ge=1, le=10)
    max_merged_passages: int = Field(default=10, ge=1, le=20)

    @model_validator(mode="after")
    def _validate_crag_thresholds(self) -> Self:
        if self.crag_incorrect_score > self.crag_correct_score:
            raise ValueError("RAG_CRAG_INCORRECT_SCORE must be <= RAG_CRAG_CORRECT_SCORE")
        return self


__all__ = ["IngestionConfig", "RagConfig", "RerankConfig"]
