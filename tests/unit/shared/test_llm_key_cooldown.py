"""Unit tests for health-aware LLM key-pool cooldown on 429 rate limits."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from ai.shared.config.llm import LLMConfig
from ai.shared.llm.pool_router import ContextAwareChatRunnable


class _FakeRateLimitError(RuntimeError):
    status_code = 429


async def test_key_pool_skips_rate_limited_slot_during_cooldown() -> None:
    calls: list[str] = []

    def _slot0(_inp: object) -> AIMessage:
        calls.append("slot0")
        raise _FakeRateLimitError("429 Too Many Requests")

    def _slot1(_inp: object) -> AIMessage:
        calls.append("slot1")
        return AIMessage(content="ok-from-slot1")

    proxy = ContextAwareChatRunnable(
        RunnableLambda(_slot0),
        config=LLMConfig(max_concurrent_requests=4),
        role="execution",
        platform_pool=(RunnableLambda(_slot0), RunnableLambda(_slot1)),
    )

    with pytest.raises(_FakeRateLimitError):
        await proxy.ainvoke("ping-1")

    res2 = await proxy.ainvoke("ping-2")
    res3 = await proxy.ainvoke("ping-3")
    assert res2.content == "ok-from-slot1"
    assert res3.content == "ok-from-slot1"
    assert calls == ["slot0", "slot1", "slot1"]


def test_catalog_pool_cooldown_does_not_poison_platform_slot() -> None:
    platform = (RunnableLambda(lambda value: value), RunnableLambda(lambda value: value))
    catalog = (RunnableLambda(lambda value: value), RunnableLambda(lambda value: value))
    proxy = ContextAwareChatRunnable(
        platform[0],
        config=LLMConfig(),
        role="execution",
        platform_pool=platform,
    )
    proxy._catalog_pools["model-x"] = catalog

    proxy._on_rate_limit(catalog[0], cooldown_seconds=60)

    _, selected = proxy._select_from_pool(platform, pool_tag="pool")
    assert selected is platform[0]
