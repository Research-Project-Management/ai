"""Pure LLM Gateway factory with role tiering, Round-Robin Key Pool, BYOK override, and Fallback."""

from __future__ import annotations

from typing import Literal

import httpx
import openai
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from ai.shared.config.llm import LLMConfig, supports_reasoning_effort
from ai.shared.llm.override import LLMOverride
from ai.shared.llm.proxy import ChatRunnable

ModelRole = Literal["default", "orchestrator", "execution", "fallback"]

_DEFAULT_HEADERS = {"User-Agent": "AI-Service/0.1"}
_CATALOG_OVERRIDE_ROLES: frozenset[ModelRole] = frozenset({"default", "execution"})
_RETRYABLE_PROVIDER_ERRORS: tuple[type[BaseException], ...] = (
    TimeoutError,
    httpx.TimeoutException,
    httpx.NetworkError,
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)


def with_provider_fallbacks(
    primary: ChatRunnable,
    fallbacks: list[ChatRunnable],
) -> ChatRunnable:
    """Fail over only for transient provider failures, never auth or bad requests."""
    return primary.with_fallbacks(fallbacks, exceptions_to_handle=_RETRYABLE_PROVIDER_ERRORS)


def _provider_timeout(config: LLMConfig, total_timeout: float) -> float:
    """Bound one provider attempt without consuming the whole gateway deadline."""
    return min(config.attempt_timeout_seconds, max(0.1, total_timeout))


def _provider_retries(config: LLMConfig, *, has_fallback: bool, fallback: bool = False) -> int:
    """Keep retry ownership in the fallback chain when another candidate exists.

    Nested provider retries can consume the complete request deadline before
    `RunnableWithFallbacks` receives control. Candidate rotation is the retry
    mechanism whenever a fallback chain is present.
    """
    if has_fallback or fallback:
        return 0
    return config.max_retries


def resolve_role_model(config: LLMConfig, role: ModelRole, model: str | None) -> str:
    """Resolve effective model identifier for `role` when `model` is not explicitly set."""
    if model is not None and model.strip():
        return model.strip()
    if role == "execution":
        return config.effective_execution_model
    if role == "orchestrator":
        return config.effective_orchestrator_model
    if role == "fallback":
        return config.effective_fallback_model
    return config.effective_default_model


def _resolve_temperature(config: LLMConfig, role: ModelRole, temperature: float | None) -> float:
    if temperature is not None:
        return temperature
    if role == "orchestrator":
        return 0.0
    return config.temperature


def _resolve_max_tokens(config: LLMConfig, role: ModelRole, model_name: str) -> int | None:
    """Resolve `max_completion_tokens`, capping reasoning-role models below strict OTPM tiers."""
    if config.max_tokens > 0:
        return min(config.max_tokens, 600) if role == "orchestrator" else config.max_tokens
    if (
        role in {"orchestrator", "execution"}
        and config.reasoning_max_tokens > 0
        and supports_reasoning_effort(model_name)
    ):
        return config.reasoning_max_tokens
    return None


def _rotate_key_pool(
    pool: tuple[SecretStr, ...],
    start_index: int,
) -> tuple[SecretStr, tuple[SecretStr, ...]]:
    """Select the primary key at `start_index % len(pool)` and return remaining keys as backups."""
    if not pool:
        return SecretStr("not-set"), ()
    if len(pool) == 1:
        return pool[0], ()
    offset = start_index % len(pool)
    rotated = pool[offset:] + pool[:offset]
    return rotated[0], rotated[1:]


def _make_chat_openai(
    *,
    model: str,
    api_key: SecretStr,
    base_url: str | None,
    temperature: float,
    timeout: float,
    max_retries: int,
    max_completion_tokens: int | None,
    reasoning_effort: str | None = None,
) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        max_completion_tokens=max_completion_tokens,
        reasoning_effort=reasoning_effort,
        default_headers=_DEFAULT_HEADERS,
        stream_usage=True,
    )


def _build_fallback_model(
    config: LLMConfig,
    *,
    role: ModelRole,
    default_model: str,
    temperature: float,
    timeout: float,
) -> ChatOpenAI:
    fb_model = config.fallback_model or default_model
    return _make_chat_openai(
        model=fb_model,
        api_key=config.fallback_api_key,
        base_url=config.fallback_base_url or config.base_url or None,
        temperature=temperature,
        timeout=_provider_timeout(config, timeout),
        max_retries=_provider_retries(config, has_fallback=True, fallback=True),
        max_completion_tokens=_resolve_max_tokens(config, role, fb_model),
        reasoning_effort=config.effective_reasoning_effort(role, fb_model),
    )


def build_primary_platform_fallback(
    config: LLMConfig,
    *,
    role: ModelRole,
    temperature: float | None = None,
    timeout: float | None = None,
) -> ChatRunnable | None:
    """Build cross-provider fallback to the default model when a role endpoint is distinct."""
    if role == "default":
        return None
    if not config.api_key_pool:
        return None
    role_model = resolve_role_model(config, role, None)
    role_base = config.effective_base_url(role)
    response_base = config.base_url.strip()
    if (role_model, role_base) == (config.model, response_base):
        return None
    active_temp = _resolve_temperature(config, role, temperature)
    active_timeout = config.timeout_seconds if timeout is None else timeout
    return _make_chat_openai(
        model=config.model,
        api_key=config.api_key_pool[0],
        base_url=response_base or None,
        temperature=active_temp,
        timeout=_provider_timeout(config, active_timeout),
        max_retries=_provider_retries(config, has_fallback=True, fallback=True),
        max_completion_tokens=_resolve_max_tokens(config, role, config.model),
        reasoning_effort=config.effective_reasoning_effort(role, config.model),
    )


def build_chat_model(
    config: LLMConfig,
    *,
    role: ModelRole = "default",
    model: str | None = None,
    temperature: float | None = None,
    timeout: float | None = None,
    key_index: int | None = None,
    override: LLMOverride | None = None,
) -> ChatRunnable:
    """Build an OpenAI-compatible chat model with Key Pool rotation, BYOK override, and fallbacks."""
    active_temp = _resolve_temperature(config, role, temperature)
    active_timeout = config.timeout_seconds if timeout is None else timeout

    if role == "fallback":
        fallback_key = config.fallback_api_key
        fallback_model = config.effective_fallback_model
        fallback_base = config.fallback_base_url.strip() or config.base_url or None
        return _make_chat_openai(
            model=fallback_model,
            api_key=fallback_key,
            base_url=fallback_base,
            temperature=active_temp,
            timeout=_provider_timeout(config, active_timeout),
            max_retries=_provider_retries(config, has_fallback=True, fallback=True),
            max_completion_tokens=_resolve_max_tokens(config, role, fallback_model),
            reasoning_effort=config.effective_reasoning_effort(role, fallback_model),
        )

    if override is not None and override.is_byok and override.api_key.get_secret_value().strip():
        byok_model = resolve_role_model(config, role, override.model or model)
        byok_base_url = override.base_url.strip() or config.base_url or None
        return _make_chat_openai(
            model=byok_model,
            api_key=override.api_key,
            base_url=byok_base_url,
            temperature=active_temp,
            timeout=_provider_timeout(config, active_timeout),
            max_retries=config.max_retries,
            max_completion_tokens=_resolve_max_tokens(config, role, byok_model),
        )

    effective_model_arg = (
        (override.model.strip() or model)
        if (override is not None and not override.is_byok and role in {"default", "execution"})
        else model
    )
    active_model = resolve_role_model(config, role, effective_model_arg)
    active_max_tokens = _resolve_max_tokens(config, role, active_model)
    active_base_url = config.effective_base_url(role) or None
    active_reasoning_effort = config.effective_reasoning_effort(role, active_model)
    rotation_idx = 0 if key_index is None else key_index
    primary_key, backup_keys = _rotate_key_pool(config.role_api_key_pool(role), rotation_idx)
    has_fallback = bool(backup_keys) or config.has_fallback

    primary = _make_chat_openai(
        model=active_model,
        api_key=primary_key,
        base_url=active_base_url,
        temperature=active_temp,
        timeout=_provider_timeout(config, active_timeout),
        max_retries=_provider_retries(config, has_fallback=has_fallback),
        max_completion_tokens=active_max_tokens,
        reasoning_effort=active_reasoning_effort,
    )

    fallbacks: list[ChatRunnable] = [
        _make_chat_openai(
            model=active_model,
            api_key=extra_key,
            base_url=active_base_url,
            temperature=active_temp,
            timeout=_provider_timeout(config, active_timeout),
            max_retries=_provider_retries(config, has_fallback=True, fallback=True),
            max_completion_tokens=active_max_tokens,
            reasoning_effort=active_reasoning_effort,
        )
        for extra_key in backup_keys
    ]

    if config.has_fallback:
        fallbacks.append(
            _build_fallback_model(
                config,
                role=role,
                default_model=active_model,
                temperature=active_temp,
                timeout=active_timeout,
            )
        )

    if fallbacks:
        return with_provider_fallbacks(primary, fallbacks)

    return primary


__all__ = [
    "ChatRunnable",
    "ModelRole",
    "build_chat_model",
    "build_primary_platform_fallback",
    "resolve_role_model",
    "with_provider_fallbacks",
]
