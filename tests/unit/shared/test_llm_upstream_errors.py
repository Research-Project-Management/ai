"""Regression tests for provider failure policy at the LLM gateway seam."""

from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from ai.shared.config.base import EnvConfigBase
from ai.shared.config.llm import LLMConfig
from ai.shared.llm.errors import classify_upstream_failure
from ai.shared.llm.factory import with_provider_fallbacks
from ai.shared.llm.pool_router import ContextAwareChatRunnable


def test_connection_error_is_retryable_and_failover_eligible() -> None:
    failure = classify_upstream_failure(httpx.ConnectError("DNS lookup failed"))

    assert failure.kind == "connection"
    assert failure.retryable is True
    assert failure.rate_limited is False


@pytest.mark.real_dotenv
def test_env_file_is_absolute_and_independent_of_current_directory() -> None:
    env_file = Path(str(EnvConfigBase.model_config["env_file"]))

    assert env_file.is_absolute()
    assert env_file.name == ".env"
    assert env_file.parent.name == "ai"


def test_dns_os_error_in_exception_chain_is_retryable() -> None:
    error = ConnectionError("provider unavailable")
    error.__cause__ = OSError("getaddrinfo failed")

    failure = classify_upstream_failure(error)

    assert failure.kind == "connection"
    assert failure.retryable is True


def test_authentication_error_is_not_retryable() -> None:
    failure = classify_upstream_failure(
        httpx.HTTPStatusError(
            "unauthorized",
            request=httpx.Request("POST", "https://provider.example/v1/chat/completions"),
            response=httpx.Response(401),
        )
    )

    assert failure.kind == "authentication"
    assert failure.retryable is False


def test_fallback_requires_complete_explicit_target() -> None:
    assert not LLMConfig(_env_file=None, fallback_api_key=SecretStr("key")).has_fallback
    assert not LLMConfig(
        _env_file=None,
        fallback_base_url="https://fallback.example/v1",
    ).has_fallback


def test_fallback_requires_explicit_enable_flag() -> None:
    cfg = LLMConfig(
        _env_file=None,
        fallback_base_url="https://fallback.example/v1",
        fallback_api_key=SecretStr("key"),
        fallback_model="fallback-model",
        enable_fallback=False,
    )

    assert not cfg.has_fallback


async def test_connection_error_reaches_configured_fallback() -> None:
    calls: list[str] = []

    async def primary(_: Any) -> AIMessage:
        calls.append("primary")
        raise httpx.ConnectError("DNS lookup failed")

    async def fallback(_: Any) -> AIMessage:
        calls.append("fallback")
        return AIMessage(content="recovered")

    chain = with_provider_fallbacks(
        RunnableLambda(primary),
        [RunnableLambda(fallback)],
    )
    proxy = ContextAwareChatRunnable(
        chain,
        config=LLMConfig(_env_file=None, api_keys=SecretStr("key")),
        role="default",
        platform_pool=(chain,),
    )

    result = await proxy.ainvoke([])

    assert result.content == "recovered"
    assert calls == ["primary", "fallback"]
    assert LLMConfig(
        _env_file=None,
        fallback_base_url="https://fallback.example/v1",
        fallback_api_key=SecretStr("key"),
        fallback_model="fallback-model",
        enable_fallback=True,
    ).has_fallback


async def test_authentication_error_does_not_reach_configured_fallback() -> None:
    calls: list[str] = []
    auth_error = httpx.HTTPStatusError(
        "unauthorized",
        request=httpx.Request("POST", "https://provider.example/v1/chat/completions"),
        response=httpx.Response(401),
    )

    async def primary(_: Any) -> AIMessage:
        calls.append("primary")
        raise auth_error

    async def fallback(_: Any) -> AIMessage:
        calls.append("fallback")
        return AIMessage(content="must not be used")

    chain = with_provider_fallbacks(
        RunnableLambda(primary),
        [RunnableLambda(fallback)],
    )

    with pytest.raises(httpx.HTTPStatusError) as raised:
        await chain.ainvoke([])

    assert raised.value is auth_error
    assert calls == ["primary"]


def test_sync_stream_does_not_add_cross_role_fallback() -> None:
    calls: list[str] = []

    def primary(_: Any) -> AIMessage:
        calls.append("primary")
        raise httpx.ConnectError("provider unavailable")

    proxy = ContextAwareChatRunnable(
        RunnableLambda(primary),
        config=LLMConfig(_env_file=None, api_keys=SecretStr("key")),
        role="execution",
        platform_pool=(RunnableLambda(primary),),
    )

    with pytest.raises(httpx.ConnectError):
        list(proxy.stream("question"))

    assert calls == ["primary"]
