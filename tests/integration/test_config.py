"""Tests for SOLID config design: immutability, secret masking, validation, fail-fast."""

import ast
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from ai.shared.config.agents import (
    EditorConfig,
    ExperimentConfig,
    LibraryConfig,
    ProjectConfig,
)
from ai.shared.config.base import EnvConfigBase
from ai.shared.config.database import (
    DatabaseConfig,
    PostgresConfig,
    QdrantConfig,
    RedisConfig,
)
from ai.shared.config.embedding import EmbeddingConfig
from ai.shared.config.llm import LLMConfig
from ai.shared.config.rate_limit import RateLimitConfig
from ai.shared.config.server import AppEnvironment, ServerConfig
from ai.shared.config.settings import Settings
from ai.shared.llm.embeddings import (
    DeterministicHashEmbedder,
    FallbackEmbedder,
    OpenAICompatibleEmbedder,
    build_embedder,
)


def test_config_is_immutable() -> None:
    settings = Settings(
        server=ServerConfig(),
        default_llm=LLMConfig(),
        database=DatabaseConfig(),
    )
    with pytest.raises(ValidationError):
        cast(Any, settings.server).port = 9999
    with pytest.raises(ValidationError):
        cast(Any, settings.llm).model = "other"


def test_secrets_are_masked_in_repr_and_str() -> None:
    settings = Settings(
        server=ServerConfig(internal_api_key=SecretStr("super-secret-internal")),
        default_llm=LLMConfig(
            api_key=SecretStr("sk-secret-primary"),
            fallback_api_key=SecretStr("sk-secret-fallback"),
        ),
        database=DatabaseConfig(
            postgres=PostgresConfig(
                database_url=SecretStr("postgresql://user:db-secret-pass@localhost:5432/ai_db")
            ),
            redis=RedisConfig(redis_url=SecretStr("redis://:redis-secret@localhost:6379")),
            qdrant=QdrantConfig(qdrant_api_key=SecretStr("qdrant-secret-key")),
        ),
    )
    rendered = f"{settings!r} {settings!s}"
    for secret in (
        "super-secret-internal",
        "sk-secret-primary",
        "sk-secret-fallback",
        "db-secret-pass",
        "redis-secret",
        "qdrant-secret-key",
    ):
        assert secret not in rendered


def test_domain_validators_reject_invalid_values() -> None:
    with pytest.raises(ValidationError):
        ServerConfig(port=80)

    with pytest.raises(ValidationError):
        LLMConfig(base_url="ftp://invalid-scheme")

    with pytest.raises(ValidationError):
        PostgresConfig(database_url=SecretStr("mysql://user:pass@localhost:3306/db"))

    with pytest.raises(ValidationError):
        RedisConfig(redis_url=SecretStr("http://localhost:6379"))

    with pytest.raises(ValidationError):
        QdrantConfig(qdrant_url="tcp://localhost:6333")


def test_production_mode_fails_fast_when_critical_settings_missing() -> None:
    with pytest.raises(ValidationError):
        ServerConfig(app_env=AppEnvironment.PRODUCTION, internal_api_key=SecretStr(""))

    with pytest.raises(ValidationError):
        Settings(
            server=ServerConfig(
                app_env=AppEnvironment.PRODUCTION,
                internal_api_key=SecretStr("prod-key"),
            ),
            default_llm=LLMConfig(api_keys=SecretStr("")),
            database=DatabaseConfig(
                postgres=PostgresConfig(
                    database_url=SecretStr("postgresql://u:p@ai-postgres:5432/ai_db")
                )
            ),
        )

    with pytest.raises(ValidationError):
        Settings(
            server=ServerConfig(
                app_env=AppEnvironment.PRODUCTION,
                internal_api_key=SecretStr("prod-key"),
            ),
            default_llm=LLMConfig(api_keys=SecretStr("sk-prod")),
            database=DatabaseConfig(postgres=PostgresConfig(database_url=SecretStr(""))),
        )

    assert RedisConfig(redis_url=SecretStr("")).is_configured is False
    assert QdrantConfig(qdrant_url="").is_configured is False

    valid_prod = Settings(
        server=ServerConfig(
            app_env=AppEnvironment.PRODUCTION,
            internal_api_key=SecretStr("prod-key"),
        ),
        default_llm=LLMConfig(
            default_api_key=SecretStr("sk-prod"),
            orchestrator_api_key=SecretStr("sk-prod"),
            agent_api_key=SecretStr("sk-prod"),
        ),
        database=DatabaseConfig(
            postgres=PostgresConfig(
                database_url=SecretStr("postgresql://u:p@ai-postgres:5432/ai_db")
            ),
            redis=RedisConfig(redis_url=SecretStr("redis://ai-redis:18679")),
            qdrant=QdrantConfig(qdrant_url="http://ai-qdrant:6333"),
        ),
    )
    assert valid_prod.server.is_production is True
    assert valid_prod.database.postgres.is_configured is True
    assert valid_prod.database.redis.is_configured is True

    with pytest.raises(ValidationError):
        Settings(
            server=ServerConfig(
                app_env=AppEnvironment.PRODUCTION,
                internal_api_key=SecretStr("prod-key"),
            ),
            default_llm=LLMConfig(api_keys=SecretStr("sk-prod")),
            database=DatabaseConfig(
                postgres=PostgresConfig(
                    database_url=SecretStr("postgresql://u:p@ai-postgres:5432/ai_db")
                ),
                redis=RedisConfig(redis_url=SecretStr("")),
            ),
            rate_limit=RateLimitConfig(enabled=True),
        )

    with pytest.raises(ValidationError):
        Settings(
            server=ServerConfig(
                app_env=AppEnvironment.PRODUCTION,
                internal_api_key=SecretStr("prod-key"),
            ),
            default_llm=LLMConfig(api_keys=SecretStr("sk-prod")),
            database=DatabaseConfig(
                postgres=PostgresConfig(
                    database_url=SecretStr("postgresql://u:p@ai-postgres:5432/ai_db")
                ),
                redis=RedisConfig(redis_url=SecretStr("")),
            ),
            rate_limit=RateLimitConfig(enabled=False),
        )

    with pytest.raises(ValidationError):
        Settings(
            server=ServerConfig(
                app_env=AppEnvironment.PRODUCTION,
                internal_api_key=SecretStr("prod-key"),
            ),
            default_llm=LLMConfig(api_keys=SecretStr("sk-prod")),
            database=DatabaseConfig(
                postgres=PostgresConfig(
                    database_url=SecretStr("postgresql://u:p@ai-postgres:5432/ai_db")
                ),
                redis=RedisConfig(redis_url=SecretStr("redis://ai-redis:18679")),
                qdrant=QdrantConfig(qdrant_url=""),
            ),
        )


def test_llm_role_model_resolution() -> None:
    default_cfg = LLMConfig(
        model="tozpie-1.0-flash",
        agent_model="",
    )
    assert default_cfg.effective_default_model == "tozpie-1.0-flash"
    assert default_cfg.effective_agent_model == "tozpie-1.0-flash"

    tiered_cfg = LLMConfig(
        model="tozpie-1.0-flash",
        agent_model="tozpie-1.0-pro",
    )
    assert tiered_cfg.effective_default_model == "tozpie-1.0-flash"
    assert tiered_cfg.effective_agent_model == "tozpie-1.0-pro"

    # Explicit role credentials must not cross-contaminate each other.
    fallback_role_cfg = LLMConfig(
        base_url="https://primary.example/v1",
        default_api_key=SecretStr("sk-default"),
        orchestrator_api_key=SecretStr("sk-orchestrator"),
        agent_api_key=SecretStr("sk-agent"),
    )
    assert fallback_role_cfg.effective_base_url("default") == "https://primary.example/v1"
    assert fallback_role_cfg.effective_base_url("orchestrator") == "https://primary.example/v1"
    assert fallback_role_cfg.effective_base_url("agent") == "https://primary.example/v1"
    assert [k.get_secret_value() for k in fallback_role_cfg.role_api_key_pool("orchestrator")] == [
        "sk-orchestrator",
    ]
    assert [k.get_secret_value() for k in fallback_role_cfg.role_api_key_pool("agent")] == [
        "sk-agent",
    ]

    shared_cfg = LLMConfig(
        base_url="https://primary.example/v1",
        default_api_key=SecretStr(""),
        orchestrator_api_key=SecretStr(""),
        agent_api_key=SecretStr(""),
        api_keys=SecretStr("sk-primary,sk-extra"),
    )
    assert shared_cfg.effective_base_url("default") == "https://primary.example/v1"
    assert shared_cfg.effective_base_url("orchestrator") == "https://primary.example/v1"
    assert shared_cfg.effective_base_url("agent") == "https://primary.example/v1"
    assert [k.get_secret_value() for k in shared_cfg.role_api_key_pool("orchestrator")] == [
        "sk-primary",
        "sk-extra",
    ]
    assert [k.get_secret_value() for k in shared_cfg.role_api_key_pool("agent")] == [
        "sk-primary",
        "sk-extra",
    ]

    with pytest.raises(ValidationError):
        LLMConfig(base_url="ftp://invalid-primary")

    local_emb = build_embedder(
        EmbeddingConfig(provider="local_hash", dimensions=32),
        LLMConfig(api_keys=SecretStr("sk-test")),
        allow_remote=True,
    )
    assert isinstance(local_emb, DeterministicHashEmbedder)
    assert local_emb.dimensions == 32


def test_embedding_config_fallback_and_alias_security() -> None:
    cfg = EmbeddingConfig(
        provider="auto",
        base_url="http://127.0.0.1:11434/v1",
        api_key=SecretStr(""),
        model="bge-m3",
        dimensions=1024,
        collection_name="kb_bge_m3",
        collection_alias="kb_active",
        fallback_base_url="https://api.example.com/v1",
        fallback_api_key=SecretStr("sk-emb-fallback-secret"),
    )
    assert "sk-emb-fallback-secret" not in f"{cfg!r} {cfg!s}"
    assert cfg.effective_fallback_model == "bge-m3"
    assert cfg.should_send_dimensions() is False
    assert cfg.should_send_dimensions("text-embedding-3-small") is True
    assert cfg.effective_api_key(LLMConfig(api_keys=SecretStr("sk-llm-only"))) == ""

    with pytest.raises(ValidationError):
        EmbeddingConfig(fallback_base_url="ftp://invalid-emb")

    emb = build_embedder(cfg, LLMConfig(api_keys=SecretStr("sk-llm-only")), allow_remote=True)
    assert isinstance(emb, FallbackEmbedder)
    assert emb.dimensions == 1024


async def test_fallback_embedder_failover_and_dimension_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingEmbedder:
        dimensions = 16

        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            raise RuntimeError("local TEI overloaded")

        async def embed_query(self, text: str) -> list[float]:
            raise RuntimeError("local TEI overloaded")

    class _MismatchEmbedder:
        dimensions = 32

        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return []

        async def embed_query(self, text: str) -> list[float]:
            return []

    backup = DeterministicHashEmbedder(dimensions=16)
    with pytest.raises(ValueError, match="dimensions"):
        FallbackEmbedder(_FailingEmbedder(), _MismatchEmbedder())

    chained = FallbackEmbedder(_FailingEmbedder(), backup)
    vecs = await chained.embed_documents(["hello vector"])
    qvec = await chained.embed_query("hello vector")
    assert len(vecs) == 1
    assert len(vecs[0]) == 16
    assert len(qvec) == 16

    remote_primary = OpenAICompatibleEmbedder(
        api_key="",
        model="bge-m3",
        dimensions=1024,
        base_url="http://127.0.0.1:11434/v1",
        batch_size=8,
        max_input_chars=10,
    )
    assert remote_primary.dimensions == 1024
    assert remote_primary._client.chunk_size == 8

    captured_docs: list[list[str]] = []
    captured_queries: list[str] = []

    class _StubEmbeddingsClient:
        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            captured_docs.append(texts)
            return [[0.1] * 1024 for _ in texts]

        async def aembed_query(self, text: str) -> list[float]:
            captured_queries.append(text)
            return [0.1] * 1024

    monkeypatch.setattr(remote_primary, "_client", _StubEmbeddingsClient())
    await remote_primary.embed_documents(["0123456789ABCDEF", "short"])
    await remote_primary.embed_query("query-0123456789")
    assert captured_docs == [["0123456789", "short"]]
    assert captured_queries == ["query-0123"]


async def test_fallback_embedder_does_not_fail_over_on_authentication_error() -> None:
    class _UnauthorizedEmbedder:
        dimensions = 16

        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            del texts
            raise httpx.HTTPStatusError(
                "unauthorized",
                request=httpx.Request("POST", "https://embedder.example/v1/embeddings"),
                response=httpx.Response(401),
            )

        async def embed_query(self, text: str) -> list[float]:
            del text
            raise httpx.HTTPStatusError(
                "unauthorized",
                request=httpx.Request("POST", "https://embedder.example/v1/embeddings"),
                response=httpx.Response(401),
            )

    with pytest.raises(httpx.HTTPStatusError):
        await FallbackEmbedder(
            _UnauthorizedEmbedder(), DeterministicHashEmbedder(dimensions=16)
        ).embed_query("query")

    assert EmbeddingConfig.model_fields["timeout_seconds"].default == 60.0
    assert EmbeddingConfig.model_fields["batch_size"].default == 16
    assert EmbeddingConfig.model_fields["max_input_chars"].default == 0
    with pytest.raises(ValidationError):
        EmbeddingConfig(batch_size=0)
    with pytest.raises(ValidationError):
        EmbeddingConfig(max_input_chars=-1)


def _collect_settings_env_names() -> set[str]:
    names: set[str] = set()

    def _walk(cls: type) -> None:
        if issubclass(cls, EnvConfigBase):
            prefix = str(cls.model_config.get("env_prefix", ""))
            for fname, finfo in cls.model_fields.items():
                names.add((prefix + fname).upper())
                val_alias = finfo.validation_alias
                choices = getattr(val_alias, "choices", None)
                if isinstance(choices, list | tuple):
                    for c in choices:
                        if isinstance(c, str):
                            names.add(c.upper())
            return
        for finfo in getattr(cls, "model_fields", {}).values():
            ann = finfo.annotation
            if isinstance(ann, type) and hasattr(ann, "model_fields"):
                _walk(ann)

    _walk(Settings)
    return names


def test_single_source_backend_url_on_server_config_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`BACKEND_URL` lives solely on `ServerConfig` with zero `<AGENT>_BACKEND_URL` fields."""
    monkeypatch.setenv("BACKEND_URL", "http://unified-backend.internal:18300/")
    assert ServerConfig().backend_url == "http://unified-backend.internal:18300"

    with pytest.raises(ValidationError):
        ServerConfig(backend_url="ftp://invalid-backend-host")

    for agent_cfg_cls in (LibraryConfig, EditorConfig, ProjectConfig, ExperimentConfig):
        assert "backend_url" not in agent_cfg_cls.model_fields


def test_zero_raw_os_getenv_in_src_and_env_example_parity() -> None:
    """Forbid raw `os.getenv`/`os.environ` in `src/ai` and lock `.env.example` against dead/duplicate keys."""
    raw_env_usages: list[str] = []
    for py_file in sorted(Path("src/ai").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=py_file.as_posix())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and node.attr in {"getenv", "environ"}
            ):
                raw_env_usages.append(f"{py_file.as_posix()}:{node.lineno} -> os.{node.attr}")
    assert raw_env_usages == []

    compose_only_bootstrap_keys = {"POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD"}
    valid_env_names = _collect_settings_env_names() | compose_only_bootstrap_keys

    ex_keys: list[str] = []
    for line in Path(".env.example").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            continue
        key = line.split("=", 1)[0].strip()
        ex_keys.append(key)

    duplicates = [k for idx, k in enumerate(ex_keys) if k in ex_keys[:idx]]
    unknown = [k for k in ex_keys if k.upper() not in valid_env_names]
    assert duplicates == []
    assert unknown == []
