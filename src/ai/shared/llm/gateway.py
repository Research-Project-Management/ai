"""Canonical construction seam for chat-model calls."""

from __future__ import annotations

from ai.shared.config.llm import LLMConfig
from ai.shared.llm.factory import ChatRunnable, ModelRole, build_chat_model
from ai.shared.llm.pool_router import ContextAwareChatRunnable
from ai.shared.resilience.metrics import LLMCallMetrics


def build_llm_gateway(
    config: LLMConfig,
    *,
    role: ModelRole = "default",
    model: str | None = None,
    temperature: float | None = None,
    timeout: float | None = None,
    metrics: LLMCallMetrics | None = None,
) -> ChatRunnable:
    """Build the one production seam for routed, metered LLM calls.

    ``build_chat_model`` remains the low-level provider adapter. Application
    code should use this function so timeout enforcement, key/BYOK routing,
    fallback policy, usage accounting, and metrics are applied consistently.
    """
    provider = build_chat_model(
        config,
        role=role,
        model=model,
        temperature=temperature,
        timeout=timeout,
    )
    return ContextAwareChatRunnable(
        provider,
        config=config,
        role=role,
        model=model,
        temperature=temperature,
        timeout=timeout,
        metrics=metrics,
    )


__all__ = ["build_llm_gateway"]
