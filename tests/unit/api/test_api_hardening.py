"""Unit tests for API/SSE hardening: stateful history dedupe, HITL BYOK resume, SSE usage/error, revert routing."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.types import interrupt
from pydantic import SecretStr

from ai.api.dependencies import get_mutation_journal, verify_internal_key
from ai.api.routers import threads
from ai.api.sse import stream_graph_events
from ai.main import create_app
from ai.shared.config.agents import EditorConfig, LibraryConfig, ProjectConfig
from ai.shared.config.database import DatabaseConfig, PostgresConfig, QdrantConfig, RedisConfig
from ai.shared.config.embedding import EmbeddingConfig
from ai.shared.config.llm import LLMConfig
from ai.shared.config.server import AppEnvironment, ServerConfig
from ai.shared.config.settings import Settings
from ai.shared.contracts.agent_spec import AgentOutput, AgentSpec, RootState
from ai.shared.contracts.orchestration import AgentRegistry
from ai.shared.llm.override import get_llm_override
from ai.shared.resilience.journal_store import MemoryJournal, MutationRecord
from ai.shared.resilience.token_budget import InMemoryTokenBudget


def _test_settings(*, internal_api_key: str = "test-key") -> Settings:
    return Settings(
        server=ServerConfig(
            app_env=AppEnvironment.TEST,
            internal_api_key=SecretStr(internal_api_key),
        ),
        llm=LLMConfig(
            base_url="https://api.platform.example/v1",
            api_key=SecretStr("sk-platform"),
            model="gemini-2.5-flash",
        ),
        embedding=EmbeddingConfig(dimensions=64, collection_name="test_api_kb"),
        database=DatabaseConfig(
            postgres=PostgresConfig(database_url=SecretStr("")),
            redis=RedisConfig(redis_url=SecretStr("")),
            qdrant=QdrantConfig(qdrant_url=""),
        ),
    )


def test_verify_internal_key_strips_whitespace_in_secret() -> None:
    app = create_app(
        settings=_test_settings(internal_api_key="  padded-secret-key\n"),
        llm=RunnableLambda(lambda _: AIMessage(content="ok")),
    )
    with TestClient(app) as client:
        ok = client.get("/agents", headers={"X-Internal-Key": "padded-secret-key"})
        assert ok.status_code == 200
        bad = client.get("/agents", headers={"X-Internal-Key": "wrong"})
        assert bad.status_code == 401


def test_stateful_multi_turn_deduplicates_history_and_stateless_keeps_all() -> None:
    seen_turn_histories: list[list[tuple[str, str]]] = []

    def _recording_llm(inp: LanguageModelInput) -> AIMessage:
        assert isinstance(inp, list)
        non_sys = [
            (m.type, str(m.content))
            for m in inp
            if isinstance(m, BaseMessage) and m.type != "system"
        ]
        seen_turn_histories.append(non_sys)
        return AIMessage(content=f"a{len(seen_turn_histories)}")

    app = create_app(
        settings=_test_settings(),
        llm=RunnableLambda(_recording_llm),
    )
    headers = {"X-Internal-Key": "test-key"}
    with TestClient(app) as client:
        r1 = client.post(
            "/chat/sync",
            headers=headers,
            json={
                "space_id": "sp-1",
                "chat_id": "th-linear",
                "intent_hint": "direct",
                "messages": [{"role": "user", "content": "u1"}],
            },
        )
        assert r1.status_code == 200
        assert r1.json()["content"] == "a1"

        # Turn 2 sends full history [u1, a1, u2] (matching NestJS frontend payload)
        r2 = client.post(
            "/chat/sync",
            headers=headers,
            json={
                "space_id": "sp-1",
                "chat_id": "th-linear",
                "intent_hint": "direct",
                "messages": [
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "u2"},
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.json()["content"] == "a2"

        state_res = client.get("/threads/th-linear/state?space_id=sp-1", headers=headers)
        assert state_res.json()["message_count"] == 4
        assert seen_turn_histories[1] == [("human", "u1"), ("ai", "a1"), ("human", "u2")]

        # Stateless call passes full caller-supplied history verbatim
        r_stateless = client.post(
            "/chat/sync",
            headers=headers,
            json={
                "space_id": "sp-1",
                "stateless": True,
                "intent_hint": "direct",
                "messages": [
                    {"role": "user", "content": "su1"},
                    {"role": "assistant", "content": "sa1"},
                    {"role": "user", "content": "su2"},
                ],
            },
        )
        assert r_stateless.status_code == 200
        assert seen_turn_histories[2] == [("human", "su1"), ("ai", "sa1"), ("human", "su2")]


def test_resume_request_preserves_byok_and_catalog_model_override() -> None:
    seen_overrides: list[tuple[str, bool] | None] = []

    async def _hitl_agent(_state: RootState, _config: RunnableConfig) -> AgentOutput:
        ov = get_llm_override()
        seen_overrides.append((ov.model, ov.is_byok) if ov is not None else None)
        decision = interrupt({"action": "confirm_op"})
        ov_after = get_llm_override()
        seen_overrides.append((ov_after.model, ov_after.is_byok) if ov_after is not None else None)
        return AgentOutput(agent="ops_agent", content=f"resumed:{decision}", is_final=True)

    registry = AgentRegistry([AgentSpec(name="ops_agent", description="Ops", handler=_hitl_agent)])
    app = create_app(
        settings=_test_settings(),
        llm=RunnableLambda(lambda _: AIMessage(content="ok")),
        registry=registry,
    )
    headers = {"X-Internal-Key": "test-key"}
    byok_ctx = {
        "llm_override": {
            "api_key": "sk-user-byok",
            "model": "gpt-4.1-custom",
            "base_url": "https://api.openai.com/v1",
        }
    }
    with TestClient(app) as client:
        app.state.container = replace(
            app.state.container,
            token_budget=InMemoryTokenBudget(max_tokens_per_window=1),
        )
        # Exhaust platform budget first so resume must honor BYOK bypass too
        asyncio.run(
            app.state.container.token_budget.record(
                "sp-byok",
                app.state.container.root_graph.get_state(
                    {"configurable": {"thread_id": "none"}}
                ).values.get("usage")
                if False
                else __import__("ai.shared.contracts.run_control", fromlist=["RunUsage"]).RunUsage(
                    input_tokens=10, output_tokens=10, total_tokens=20
                ),
            )
        )

        p1 = client.post(
            "/chat/sync",
            headers=headers,
            json={
                "space_id": "sp-byok",
                "chat_id": "ch-byok-resume",
                "intent_hint": "ops_agent",
                "messages": [{"role": "user", "content": "run op"}],
                "context": byok_ctx,
            },
        )
        assert p1.status_code == 200
        assert p1.json()["status"] == "interrupted"

        p2 = client.post(
            "/chat/resume/sync",
            headers=headers,
            json={
                "decision": "approved",
                "space_id": "sp-byok",
                "chat_id": "ch-byok-resume",
                "context": byok_ctx,
            },
        )
        assert p2.status_code == 200
        assert p2.json()["status"] == "completed"
        # First run: [before interrupt], Second run (re-executes node from top): [before, after]
        assert seen_overrides[-1] == ("gpt-4.1-custom", True)


@pytest.mark.asyncio
async def test_sse_stream_finalizes_usage_on_error_and_disconnect_and_sanitizes_errors() -> None:
    class _FailingGraph:
        checkpointer = None

        async def astream_events(
            self, *_args: Any, **_kwargs: Any
        ) -> AsyncIterator[dict[str, Any]]:
            yield {
                "event": "on_chat_model_end",
                "metadata": {"langgraph_node": "direct_respond"},
                "data": {
                    "output": AIMessageChunk(
                        content="partial",
                        usage_metadata={
                            "input_tokens": 30,
                            "output_tokens": 15,
                            "total_tokens": 45,
                        },
                    )
                },
            }
            raise RuntimeError(
                "Failed calling http://ai-qdrant:6333/collections with Bearer secret-tok "
                "at /app/src/ai/internal.py"
            )

    budget = InMemoryTokenBudget(max_tokens_per_window=10_000)
    frames = [
        f
        async for f in stream_graph_events(
            graph=_FailingGraph(),  # type: ignore[arg-type]
            graph_input={},
            run_config={},
            specialist_names=frozenset(),
            trace_id="tr-err",
            chat_id="ch-err",
            token_budget=budget,
            space_id="sp-sse",
        )
    ]
    quota = await budget.check("sp-sse")
    assert quota.used_tokens == 45

    err_frame = frames[-1]
    assert err_frame.startswith("event: run.error\n")
    err_payload = json.loads(err_frame.splitlines()[1].removeprefix("data: "))
    assert "ai-qdrant" not in err_payload["message"]
    assert "secret-tok" not in err_payload["message"]
    assert "/app/src" not in err_payload["message"]

    # Disconnect / CancelledError mid-stream still records partial usage
    class _SlowGraph:
        checkpointer = None

        async def astream_events(
            self, *_args: Any, **_kwargs: Any
        ) -> AsyncIterator[dict[str, Any]]:
            yield {
                "event": "on_chat_model_end",
                "metadata": {"langgraph_node": "direct_respond"},
                "data": {
                    "output": AIMessageChunk(
                        content="chunk",
                        usage_metadata={
                            "input_tokens": 20,
                            "output_tokens": 10,
                            "total_tokens": 30,
                        },
                    )
                },
            }
            await asyncio.sleep(10.0)

    cancel_budget = InMemoryTokenBudget(max_tokens_per_window=10_000)
    gen = stream_graph_events(
        graph=_SlowGraph(),  # type: ignore[arg-type]
        graph_input={},
        run_config={},
        specialist_names=frozenset(),
        trace_id="tr-cancel",
        chat_id="ch-cancel",
        token_budget=cancel_budget,
        space_id="sp-cancel",
    )

    async def _consume() -> None:
        async for _ in gen:
            pass

    task = asyncio.create_task(_consume())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert (await cancel_budget.check("sp-cancel")).used_tokens == 30


def test_threads_revert_routes_to_agent_specific_backend_urls() -> None:
    journal = MemoryJournal()
    journal.record(
        "s1",
        "tr-multi",
        MutationRecord(
            tool="create_work_item",
            entity_type="work_item",
            entity_id="wi-1",
            label="Task",
            agent="project",
            undo_method="DELETE",
            undo_path="/api/v1/work-items/wi-1",
        ),
    )
    journal.record(
        "s1",
        "tr-multi",
        MutationRecord(
            tool="save_note",
            entity_type="note",
            entity_id="nt-1",
            label="Note",
            agent="library",
            undo_method="DELETE",
            undo_path="/api/v1/library/notes/nt-1",
        ),
    )
    journal.record(
        "s1",
        "tr-multi",
        MutationRecord(
            tool="create_page",
            entity_type="page",
            entity_id="pg-1",
            label="Page",
            agent="editor",
            undo_method="DELETE",
            undo_path="/api/v1/pages/pages/pg-1",
        ),
    )

    seen_hosts: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append((str(request.url.host), request.url.path))
        return httpx.Response(200, json={"ok": True})

    app = FastAPI()
    app.include_router(threads.router)
    app.dependency_overrides[verify_internal_key] = lambda: None
    app.dependency_overrides[get_mutation_journal] = lambda: journal
    stub_settings = SimpleNamespace(
        editor=EditorConfig(backend_url="http://editor-svc.local"),
        library=LibraryConfig(backend_url="http://library-svc.local"),
        project=ProjectConfig(backend_url="http://project-svc.local"),
        server=SimpleNamespace(internal_api_key=SecretStr("test-key")),
    )

    with TestClient(app) as client:

        async def _attach_and_call() -> Any:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
                app.state.container = SimpleNamespace(
                    settings=stub_settings,
                    shared_http_client=mock_http,
                )
                return client.post(
                    "/turns/tr-multi/revert?space_id=s1",
                    headers={"Authorization": "Bearer u-jwt"},
                )

        res = asyncio.run(_attach_and_call())

    assert res.status_code == 200
    assert res.json()["reverted_count"] == 3
    assert seen_hosts == [
        ("editor-svc.local", "/api/v1/pages/pages/pg-1"),
        ("library-svc.local", "/api/v1/library/notes/nt-1"),
        ("project-svc.local", "/api/v1/work-items/wi-1"),
    ]
