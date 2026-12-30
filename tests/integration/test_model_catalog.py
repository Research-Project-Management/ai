"""Tests for platform LLM Model Catalog whitelist, `/models` endpoint, and `model_id` routing."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr
from tests.support.settings import build_settings

from ai.main import create_app
from ai.shared.config.llm import LLMConfig
from ai.shared.llm.catalog import (
    DEFAULT_CATALOG,
    estimate_model_cost,
    list_model_catalog,
    resolve_catalog_override,
    resolve_user_model,
)
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.override import parse_llm_override
from ai.shared.llm.pool_router import clear_unhealthy_models, mark_model_unhealthy


def _stub_llm() -> ChatRunnable:
    return RunnableLambda(lambda _messages: AIMessage(content="ok"))


def test_models_endpoint_requires_key_and_returns_catalog() -> None:
    settings = build_settings(
        internal_api_key="catalog-test-key",
        llm=LLMConfig(
            base_url="https://api.platform.example/v1",
            api_keys=SecretStr("sk-platform-secret"),
            model="gemini-2.5-flash",
            execution_model="deepseek-v4-pro",
        ),
    )
    app = create_app(settings=settings, default_llm=_stub_llm())
    with TestClient(app) as client:
        unauth = client.get("/models")
        assert unauth.status_code == 401

        res = client.get("/models", headers={"X-Internal-Key": "catalog-test-key"})
        assert res.status_code == 200
        models = res.json()["models"]
        assert [m["id"] for m in models] == ["auto"]
        assert models[0]["id"] == "auto"
        assert models[0]["is_default"] is True
        assert all("description" not in m for m in models)
        assert all("api_key" not in m for m in models)


def test_resolve_catalog_override_enforces_whitelist_and_byok_precedence() -> None:
    cfg = build_settings(
        internal_api_key="catalog-test-key",
        llm=LLMConfig(
            base_url="https://api.platform.example/v1",
            api_keys=SecretStr("sk-platform-secret"),
            model="gemini-2.5-flash",
            execution_model="deepseek-v4-pro",
        ),
    ).llm
    catalog_ids = {m.id for m in list_model_catalog()}
    assert {
        "auto",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
        "claude-haiku-4-5",
        "claude-sonnet-4-6",
    } == catalog_ids

    assert resolve_catalog_override(None, cfg) is None
    assert resolve_catalog_override("", cfg) is None
    assert resolve_catalog_override("auto", cfg) is None
    assert resolve_catalog_override("gpt-4-unlisted-hack", cfg) is None
    assert resolve_catalog_override("deepseek-chat", cfg) is None
    assert resolve_catalog_override("deepseek-reasoner", cfg) is None
    assert resolve_user_model("deepseek-v4-flash") is not None
    assert resolve_user_model("auto") is None
    with pytest.raises(ValueError, match="Unknown or unavailable model"):
        resolve_user_model("deepseek-chat")

    selected = resolve_catalog_override("deepseek-v4-flash", cfg)
    assert selected is not None
    assert selected.model == "deepseek-v4-flash"
    assert selected.api_key.get_secret_value() == "sk-platform-secret"
    assert selected.base_url == "https://api.platform.example/v1"

    # BYOK `llm_override` takes precedence over catalog `model_id` when both present
    ctx = {
        "llm_override": {
            "api_key": "sk-user-byok",
            "credential_id": "openrouter",
            "model": "custom-model",
            "base_url": "https://byok.example/v1",
        },
    }
    chosen = parse_llm_override(ctx) or resolve_catalog_override("deepseek-v4-flash", cfg)
    assert chosen is not None
    assert chosen.api_key.get_secret_value() == "sk-user-byok"
    assert chosen.credential_id == "openrouter"
    assert chosen.model == "custom-model"


def test_catalog_override_uses_default_role_key_when_shared_pool_is_empty() -> None:
    cfg = LLMConfig(
        base_url="https://api.platform.example/v1",
        default_api_key=SecretStr("sk-default-role"),
        model="gemini-2.5-flash",
        model_catalog_json=json.dumps(
            [
                {
                    "id": "gemini-2.5-pro",
                    "label": "Gemini Pro",
                    "provider": "Google",
                    "tier": "pro",
                }
            ]
        ),
    )

    selected = resolve_catalog_override("gemini-2.5-pro", cfg)
    assert selected is not None
    assert selected.api_key.get_secret_value() == "sk-default-role"


def test_catalog_env_override_caches_per_raw_value_and_fails_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = [
        {
            "id": "custom-fast",
            "label": "Custom Fast",
            "provider": "Custom",
            "tier": "fast",
            "context_window": 64000,
        }
    ]
    monkeypatch.setenv("LLM_MODEL_CATALOG_JSON", json.dumps(custom))
    assert [m.id for m in list_model_catalog()] == ["custom-fast"]

    monkeypatch.setenv("LLM_MODEL_CATALOG_JSON", "{invalid json")
    assert [m.id for m in list_model_catalog()] == [entry.id for entry in DEFAULT_CATALOG]


def test_models_endpoint_keeps_only_auto_when_all_selectable_models_are_unhealthy() -> None:
    app = create_app(
        settings=build_settings(
            internal_api_key="catalog-test-key",
            llm=LLMConfig(
                base_url="https://api.platform.example/v1",
                api_keys=SecretStr("sk-platform-secret"),
                model="gemini-2.5-flash",
                execution_model="deepseek-v4-pro",
            ),
        ),
        default_llm=_stub_llm(),
    )
    try:
        for entry in DEFAULT_CATALOG:
            if entry.id != "auto":
                mark_model_unhealthy(entry.id, ttl_seconds=60.0)
        with TestClient(app) as client:
            res = client.get("/models", headers={"X-Internal-Key": "catalog-test-key"})
        assert res.status_code == 200
        assert [model["id"] for model in res.json()["models"]] == ["auto"]
    finally:
        clear_unhealthy_models()


def test_catalog_pricing_estimate_requires_explicit_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    priced = [
        {
            "id": "priced-model",
            "label": "Priced Model",
            "provider": "Test",
            "tier": "fast",
            "input_cost_per_1k_usd": 0.001,
            "cached_input_cost_per_1k_usd": 0.0002,
            "output_cost_per_1k_usd": 0.002,
        }
    ]
    monkeypatch.setenv("LLM_MODEL_CATALOG_JSON", json.dumps(priced))
    assert estimate_model_cost(
        "priced-model", input_tokens=1000, output_tokens=500
    ) == pytest.approx(0.002)
    assert estimate_model_cost(
        "priced-model", input_tokens=1000, cached_input_tokens=500, output_tokens=500
    ) == pytest.approx(0.0016)
    assert estimate_model_cost("missing-model", input_tokens=1000) is None

    monkeypatch.delenv("LLM_MODEL_CATALOG_JSON", raising=False)
    assert [m.id for m in list_model_catalog()] == [entry.id for entry in DEFAULT_CATALOG]
