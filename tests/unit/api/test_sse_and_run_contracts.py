"""Unit tests for API rate-limit responses, stream unavailability, lease lifecycle, and journal flush."""

from __future__ import annotations

import asyncio
import contextvars
from typing import Any, cast

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr
from qdrant_client.http.exceptions import ResponseHandlingException
from redis.exceptions import RedisError

from ai.api.kernel.admission.context import (
    bind_run_context,
)
from ai.api.kernel.admission.dependencies import (
    get_knowledge_store,
)
from ai.api.kernel.admission.limits import (
    enforce_space_rate_limit,
    enforce_space_token_budget,
)
from ai.api.kernel.lifecycle.runner import BackgroundRunRunner
from ai.api.kernel.streaming.sse import RunSpec
from ai.main import create_app
from ai.shared.config.database import (
    DatabaseConfig,
    PostgresConfig,
    QdrantConfig,
    RedisConfig,
)
from ai.shared.config.embedding import EmbeddingConfig
from ai.shared.config.llm import LLMConfig
from ai.shared.config.server import AppEnvironment, ServerConfig
from ai.shared.config.settings import Settings
from ai.shared.config.token_budget import TokenBudgetConfig
from ai.shared.contracts.run_control import LeaseUnavailableError, RunUsage
from ai.shared.persistence.lease import MemoryLeaseStore
from ai.shared.persistence.rate_limiter import InMemorySlidingWindowRateLimiter
from ai.shared.persistence.stream_redis import RedisStreamHub
from ai.shared.resilience.concurrency import RunConcurrencyGate
from ai.shared.resilience.journal_store import MutationRecord, RedisJournal
from ai.shared.resilience.mutations import build_revert_artifact
from ai.shared.resilience.token_budget import InMemoryTokenBudget, create_token_budget


def _test_settings(*, token_budget_enabled: bool = True, max_tokens: int = 500_000) -> Settings:
    return Settings(
        server=ServerConfig(
            app_env=AppEnvironment.TEST,
            internal_api_key=SecretStr("test-key"),
        ),
        default_llm=LLMConfig(api_keys=SecretStr("sk-platform"), model="gemini-2.5-flash"),
        token_budget=TokenBudgetConfig(
            enabled=token_budget_enabled,
            max_tokens_per_window=max_tokens,
            window_seconds=3600,
        ),
        embedding=EmbeddingConfig(dimensions=64, collection_name="test_ws_a"),
        database=DatabaseConfig(
            postgres=PostgresConfig(database_url=SecretStr("")),
            redis=RedisConfig(redis_url=SecretStr("")),
            qdrant=QdrantConfig(qdrant_url=""),
        ),
    )


@pytest.mark.asyncio
async def test_429_rate_limit_and_token_budget_include_clean_message_and_retry_after() -> None:
    limiter = InMemorySlidingWindowRateLimiter(limit=1, window_seconds=30)
    await enforce_space_rate_limit("sp-rl", limiter)
    with pytest.raises(HTTPException) as rl_exc:
        await enforce_space_rate_limit("sp-rl", limiter)
    assert rl_exc.value.status_code == 429
    assert rl_exc.value.headers is not None
    assert int(rl_exc.value.headers["Retry-After"]) >= 1
    rl_detail = cast(dict[str, Any], rl_exc.value.detail)
    msg_rl = str(rl_detail["message"])
    assert 10 < len(msg_rl) < 140
    assert "{" not in msg_rl and "<" not in msg_rl

    budget = InMemoryTokenBudget(max_tokens_per_window=100, window_seconds=120)
    await budget.record("sp-tb", RunUsage(input_tokens=80, output_tokens=40, total_tokens=120))
    with pytest.raises(HTTPException) as tb_exc:
        await enforce_space_token_budget("sp-tb", budget)
    assert tb_exc.value.status_code == 429
    assert tb_exc.value.headers is not None
    assert int(tb_exc.value.headers["Retry-After"]) >= 1
    tb_detail = cast(dict[str, Any], tb_exc.value.detail)
    msg_tb = str(tb_detail["message"])
    assert 10 < len(msg_tb) < 140
    assert "{" not in msg_tb and "<" not in msg_tb

    disabled = create_token_budget(
        None,
        config=TokenBudgetConfig(enabled=False, max_tokens_per_window=10, window_seconds=60),
    )
    await disabled.record("sp-off", RunUsage(input_tokens=50, output_tokens=50, total_tokens=100))
    quota = await enforce_space_token_budget("sp-off", disabled)
    assert quota.allowed is True


@pytest.mark.asyncio
async def test_redis_stream_start_run_failure_returns_503_and_releases_slots() -> None:
    class _DownRedis:
        async def delete(self, *_keys: str) -> int:
            raise RedisError("redis unreachable")

    hub = RedisStreamHub(_DownRedis(), ttl_seconds=60)
    gate = RunConcurrencyGate(max_global=2, max_per_space=2)
    leases = MemoryLeaseStore(ttl_seconds=30.0)
    permit = await gate.acquire("sp-503")
    lease = await leases.acquire("sp-503", "ch-503")

    spec = RunSpec(
        graph=cast(Any, object()),
        graph_input={},
        run_config={},
        specialist_names=frozenset(),
        trace_id="tr-503",
        space_id="sp-503",
        chat_id="ch-503",
        lease=lease,
        concurrency_permit=permit,
    )
    runner = BackgroundRunRunner()
    with pytest.raises(HTTPException) as exc_info:
        await runner.start(hub=hub, spec=spec)
    assert exc_info.value.status_code == 503
    assert gate.active_global == 0
    reacquired = await leases.acquire("sp-503", "ch-503")
    await reacquired.release()


def test_runs_slash_command_acquires_thread_lease_and_threads_503_on_lease_outage() -> None:
    leases = MemoryLeaseStore(ttl_seconds=30.0)
    app = create_app(
        settings=_test_settings(),
        default_llm=RunnableLambda(lambda _: AIMessage(content="ok")),
        thread_leases=leases,
    )
    headers = {"X-Internal-Key": "test-key"}
    with TestClient(app) as client:
        held = asyncio.run(leases.acquire("sp-1", "chat-busy"))
        try:
            res = client.post(
                "/threads/chat-busy/runs",
                headers=headers,
                json={
                    "space_id": "sp-1",
                    "chat_id": "chat-busy",
                    "messages": [{"role": "user", "content": "/remember"}],
                },
            )
            assert res.status_code == 409
        finally:
            asyncio.run(held.release())

        ok = client.post(
            "/threads/chat-busy/runs",
            headers=headers,
            json={
                "space_id": "sp-1",
                "chat_id": "chat-busy",
                "messages": [{"role": "user", "content": "/remember"}],
            },
        )
        assert ok.status_code == 202
        assert ok.json()["status"] in {"running", "completed"}

    class _UnavailableLeases:
        async def acquire(self, space_id: str, thread_id: str) -> Any:
            del space_id, thread_id
            raise LeaseUnavailableError("redis lease store down")

    app_503 = create_app(
        settings=_test_settings(),
        default_llm=RunnableLambda(lambda _: AIMessage(content="ok")),
        thread_leases=cast(Any, _UnavailableLeases()),
    )
    with TestClient(app_503) as client:
        # Seed a checkpoint via stateless=False? Seed checkpointer directly first
        saver = app_503.state.container.checkpointer
        asyncio.run(
            app_503.state.container.root_graph.ainvoke(
                {"messages": [{"role": "user", "content": "hi"}]},
                config={
                    "configurable": {"thread_id": "chat-u"},
                    "metadata": {"space_id": "sp-1"},
                },
            )
        )
        assert saver is not None
        del_503 = client.delete("/threads/chat-u?space_id=sp-1", headers=headers)
        assert del_503.status_code == 503


def test_knowledge_endpoints_translate_qdrant_errors_to_503() -> None:
    class _DownKnowledgeStore:
        async def upsert(self, _doc: Any) -> int:
            raise ResponseHandlingException(OSError("qdrant down"))

        async def search(self, **_kw: Any) -> list[Any]:
            raise ResponseHandlingException(OSError("qdrant down"))

        async def has_source(self, **_kw: Any) -> bool:
            raise ResponseHandlingException(OSError("qdrant down"))

        async def delete_source(self, **_kw: Any) -> bool:
            raise ResponseHandlingException(OSError("qdrant down"))

        async def delete_space(self, **_kw: Any) -> bool:
            raise ResponseHandlingException(OSError("qdrant down"))

    app = create_app(
        settings=_test_settings(),
        default_llm=RunnableLambda(lambda _: AIMessage(content="ok")),
    )
    app.dependency_overrides[get_knowledge_store] = _DownKnowledgeStore
    headers = {"X-Internal-Key": "test-key"}
    with TestClient(app) as client:
        del_res = client.delete("/spaces/sp-1/knowledge", headers=headers)
        assert del_res.status_code == 503
        assert del_res.json()["detail"]["error"] == "knowledge_store_unavailable"


@pytest.mark.asyncio
async def test_redis_journal_aflush_and_cross_context_reset_safety() -> None:
    pushed: list[tuple[str, str]] = []

    class _SlowRedis:
        async def rpush(self, key: str, value: str) -> int:
            await asyncio.sleep(0.02)
            pushed.append((key, value))
            return 1

        async def expire(self, _key: str, _ttl: int) -> bool:
            return True

    journal = RedisJournal(cast(Any, _SlowRedis()))
    journal.record(
        "sp-j",
        "tr-j",
        MutationRecord(
            tool="create_page",
            entity_type="page",
            entity_id="p-1",
            undo_method="DELETE",
            undo_path="/api/v1/pages/p-1",
        ),
    )
    assert pushed == []
    await journal.aflush()
    assert len(pushed) == 1
    art = build_revert_artifact(journal, space_id="sp-j", trace_id="tr-j")
    assert art is not None and art["count"] == 1

    # Cross-context async generator teardown must NOT raise ValueError on ContextVar.reset
    async def _gen() -> Any:
        with bind_run_context(delegation_token="tok", space_id="s1", trace_id="t1"):
            yield "chunk-1"

    gen = _gen()
    assert await anext(gen) == "chunk-1"
    other_ctx = contextvars.Context()
    coro = other_ctx.run(gen.aclose)
    await coro
