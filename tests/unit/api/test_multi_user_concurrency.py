"""Multi-user concurrency tests: bulkhead limits, 2-tier fair rate limit, lease heartbeat, fan-out."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr
from tests.support.wire import chat_view

from ai.main import create_app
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
from ai.shared.contracts.run_control import ThreadBusyError
from ai.shared.persistence.lease import MemoryLeaseStore

_HEADERS = {"X-Internal-Key": "test-key"}


def _concurrency_settings(
    *,
    max_global: int = 64,
    max_per_space: int = 16,
    space_rpm: int = 120,
    user_rpm: int = 30,
) -> Settings:
    return Settings(
        server=ServerConfig(
            app_env=AppEnvironment.TEST,
            internal_api_key=SecretStr("test-key"),
            max_concurrent_runs=max_global,
            max_concurrent_runs_per_space=max_per_space,
        ),
        rate_limit=RateLimitConfig(
            enabled=True,
            requests_per_window=space_rpm,
            user_requests_per_window=user_rpm,
            window_seconds=60,
        ),
        llm=LLMConfig(
            base_url="https://api.platform.example/v1",
            api_key=SecretStr("sk-platform"),
            model="gemini-2.5-flash",
        ),
        embedding=EmbeddingConfig(dimensions=64, collection_name="test_conc_kb"),
        database=DatabaseConfig(
            postgres=PostgresConfig(database_url=SecretStr("")),
            redis=RedisConfig(redis_url=SecretStr("")),
            qdrant=QdrantConfig(qdrant_url=""),
        ),
    )


def _echo_last_user_llm(inp: LanguageModelInput) -> AIMessage:
    assert isinstance(inp, list)
    for msg in reversed(inp):
        if isinstance(msg, BaseMessage) and msg.type == "human":
            return AIMessage(content=f"echo:{msg.content}")
    return AIMessage(content="echo:empty")


def test_two_tier_rate_limit_isolates_noisy_neighbor_in_same_space() -> None:
    app = create_app(
        settings=_concurrency_settings(space_rpm=10, user_rpm=2),
        default_llm=RunnableLambda(_echo_last_user_llm),
    )
    with TestClient(app) as client:
        # User A sends 2 allowed requests, 3rd hits per-user 429
        for i in range(2):
            r = client.post(
                "/chat/sync",
                headers={**_HEADERS, "X-User-Id": "user-a"},
                json={
                    "space_id": "shared-proj",
                    "space_type": "project",
                    "chat_id": f"chat-a-{i}",
                    "messages": [{"role": "user", "content": f"a-{i}"}],
                },
            )
            assert r.status_code == 200

        r_blocked = client.post(
            "/chat/sync",
            headers={**_HEADERS, "X-User-Id": "user-a"},
            json={
                "space_id": "shared-proj",
                "space_type": "project",
                "chat_id": "chat-a-3",
                "messages": [{"role": "user", "content": "a-3"}],
            },
        )
        assert r_blocked.status_code == 429
        detail = chat_view(r_blocked.json())["detail"]
        assert detail["scope"] == "user"
        assert detail["reason"] == "user_rate_limit_exceeded"

        # User B in the EXACT SAME space must NOT be starved by User A
        r_b = client.post(
            "/chat/sync",
            headers={**_HEADERS, "X-User-Id": "user-b"},
            json={
                "space_id": "shared-proj",
                "space_type": "project",
                "chat_id": "chat-b-1",
                "messages": [{"role": "user", "content": "hello-b"}],
            },
        )
        assert r_b.status_code == 200
        assert chat_view(r_b.json())["content"] == "echo:hello-b"


@pytest.mark.asyncio
async def test_bulkhead_enforces_per_space_and_global_limits_with_clean_release() -> None:
    gate_event = asyncio.Event()
    started_count = 0

    async def _slow_llm(inp: LanguageModelInput) -> AIMessage:
        nonlocal started_count
        started_count += 1
        await gate_event.wait()
        return _echo_last_user_llm(inp)

    app = create_app(
        settings=_concurrency_settings(max_global=3, max_per_space=2),
        default_llm=RunnableLambda(func=_echo_last_user_llm, afunc=_slow_llm),
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

            async def _call(space: str, chat: str) -> httpx.Response:
                return await client.post(
                    "/chat/sync",
                    headers=_HEADERS,
                    json={
                        "space_id": space,
                        "space_type": "project",
                        "chat_id": chat,
                        "messages": [{"role": "user", "content": f"{space}:{chat}"}],
                    },
                )

            # Launch 2 in space-1 (fills space-1=2/2, global=2/3)
            t1 = asyncio.create_task(_call("space-1", "c1"))
            t2 = asyncio.create_task(_call("space-1", "c2"))
            while started_count < 2:
                await asyncio.sleep(0.01)

            # 3rd in space-1 must fail fast with 503 space_concurrency_limit
            r_space_full = await _call("space-1", "c3")
            assert r_space_full.status_code == 503
            assert r_space_full.json()["detail"]["error"] == "space_concurrency_limit"
            assert r_space_full.headers.get("retry-after") == "2"

            # Meanwhile space-2 still gets its slot (fills global=3/3)
            t3 = asyncio.create_task(_call("space-2", "c1"))
            while started_count < 3:
                await asyncio.sleep(0.01)

            # 4th overall in space-3 must fail fast with 503 server_overloaded
            r_global_full = await _call("space-3", "c1")
            assert r_global_full.status_code == 503
            assert r_global_full.json()["detail"]["error"] == "server_overloaded"

            # Release all slow runs and verify all 3 succeed and permits drain to 0
            gate_event.set()
            res1, res2, res3 = await asyncio.gather(t1, t2, t3)
            assert (res1.status_code, res2.status_code, res3.status_code) == (200, 200, 200)
            assert app.state.container.concurrency_gate.active_global == 0


@pytest.mark.asyncio
async def test_lease_heartbeat_extends_ttl_for_long_runs_and_stops_on_release() -> None:
    store = MemoryLeaseStore(ttl_seconds=0.15, renew_interval_seconds=0.04)
    lease = await store.acquire("space-hb", "chat-hb")
    try:
        # Sleep longer than initial TTL; heartbeat must keep lease owned.
        await asyncio.sleep(0.24)
        with pytest.raises(ThreadBusyError):
            await store.acquire("space-hb", "chat-hb")
    finally:
        await lease.release()

    # Immediately after release, a new run can acquire the lease.
    lease2 = await store.acquire("space-hb", "chat-hb")
    await lease2.release()


@pytest.mark.asyncio
async def test_thirty_concurrent_users_across_five_spaces_zero_contamination() -> None:
    async def _fast_async_llm(inp: LanguageModelInput) -> AIMessage:
        await asyncio.sleep(0.01)
        return _echo_last_user_llm(inp)

    app = create_app(
        settings=_concurrency_settings(max_global=64, max_per_space=16, space_rpm=200, user_rpm=50),
        default_llm=RunnableLambda(func=_echo_last_user_llm, afunc=_fast_async_llm),
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

            async def _user_turn(idx: int) -> tuple[int, str, str]:
                space = f"proj-{idx % 5}"
                user = f"user-{idx}"
                token = f"payload-{space}-{user}"
                resp = await client.post(
                    "/chat/sync",
                    headers={**_HEADERS, "X-User-Id": user},
                    json={
                        "space_id": space,
                        "space_type": "project",
                        "chat_id": f"thread-{idx}",
                        "messages": [{"role": "user", "content": token}],
                    },
                )
                return resp.status_code, token, chat_view(resp.json()).get("content", "")

            results = await asyncio.gather(*(_user_turn(i) for i in range(30)))
            for code, token, content in results:
                assert code == 200
                assert content == f"echo:{token}"
            assert app.state.container.concurrency_gate.active_global == 0
