"""Tests for the secret-free request model binding contract."""

from pydantic import SecretStr

from ai.shared.config.llm import LLMConfig
from ai.shared.llm.override import LLMOverride
from ai.shared.llm.selection import resolve_model_binding


def test_platform_binding_contains_catalog_metadata_without_secrets() -> None:
    config = LLMConfig(
        api_key=SecretStr("platform-secret"),
        model="gemini-2.5-flash",
    )
    binding = resolve_model_binding(
        config,
            role="default",
        override=LLMOverride(
            api_key=SecretStr("platform-secret"),
            model="deepseek-v4-pro",
            base_url="https://api.platform.example/v1",
            is_byok=False,
        ),
        user_selected=True,
    )

    assert binding.source == "platform"
    assert binding.catalog_id == "deepseek-v4-pro"
    assert binding.provider == "DeepSeek"
    assert "secret" not in binding.model_dump_json()


def test_byok_binding_exposes_provider_metadata_but_never_the_key() -> None:
    config = LLMConfig(model="gemini-2.5-flash")
    binding = resolve_model_binding(
        config,
            role="default",
        override=LLMOverride(
            api_key=SecretStr("user-secret"),
            model="custom-model",
            base_url="https://provider.example/v1",
        ),
        user_selected=True,
    )

    assert binding.source == "byok"
    assert binding.provider == "provider.example"
    assert binding.credential_id is None
    assert "user-secret" not in binding.model_dump_json()
