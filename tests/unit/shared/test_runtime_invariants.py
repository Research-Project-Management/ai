"""Unit tests for SSRF validation, cache bounds, configuration, resilience, and workflow invariants."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any, Literal, cast

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel, SecretStr, ValidationError
from qdrant_client import AsyncQdrantClient

from ai.agent_runtime.workflow.batch import BatchTracker
from ai.agent_runtime.workflow.graph import compile_tool_agent_graph
from ai.agent_runtime.workflow.registry import format_args_hint
from ai.agent_runtime.workflow.synthesize import format_peer_findings
from ai.agent_runtime.workflow.turn import recent_tail
from ai.shared.config.database import (
    DatabaseConfig,
    PostgresConfig,
    QdrantConfig,
    RedisConfig,
)
from ai.shared.config.llm import LLMConfig
from ai.shared.config.server import AppEnvironment, ServerConfig
from ai.shared.config.settings import Settings
from ai.shared.contracts.knowledge import KnowledgeDocumentInput
from ai.shared.llm.embeddings import DeterministicHashEmbedder
from ai.shared.llm.factory import build_chat_model
from ai.shared.llm.output import extract_text, parse_json_object, strip_reasoning
from ai.shared.llm.override import LLMOverride, bind_llm_override, parse_llm_override
from ai.shared.llm.pool_router import ContextAwareChatRunnable
from ai.shared.persistence.health import PostgresCheckpointerProbe
from ai.shared.persistence.knowledge import QdrantKnowledgeStore
from ai.shared.resilience.circuit_breaker import CircuitBreaker
from ai.shared.resilience.contracts import CircuitBreakerConfig, CircuitState
from ai.shared.resilience.journal_store import MemoryJournal, MutationRecord
from ai.shared.resilience.mutations import build_revert_artifact
from ai.shared.resilience.tool_runner import execute_tool_safely


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "ftp://api.openai.com/v1",
        "file:///etc/passwd",
        "http://localhost:11434/v1",
        "http://127.0.0.1:8000/v1",
        "http://127.0.5.9/v1",
        "http://[::1]:8000/v1",
        "http://[::ffff:127.0.0.1]/v1",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5:8080/v1",
        "http://172.16.4.2/v1",
        "http://192.168.1.10/v1",
        "http://100.64.0.1/v1",
        "http://100.127.255.254/v1",
        "http://host.docker.internal:11434/v1",
        "http://ai-qdrant:6333",
        "http://ai-redis:18679",
        "https://user:pass@api.openai.com/v1",
    ],
)
def test_parse_llm_override_rejects_unsafe_ssrf_base_urls(unsafe_url: str) -> None:
    ctx = {"llm_override": {"api_key": "sk-user", "model": "gpt-4o", "base_url": unsafe_url}}
    with pytest.raises(ValueError, match="safe public HTTP"):
        parse_llm_override(ctx)


def test_parse_llm_override_accepts_public_url_and_stream_usage_enabled() -> None:
    valid = parse_llm_override(
        {
            "llm_override": {
                "api_key": "sk-user",
                "model": "gpt-4o",
                "base_url": "https://api.openai.com/v1",
            }
        }
    )
    assert valid is not None
    assert valid.base_url == "https://api.openai.com/v1"

    model = build_chat_model(LLMConfig(api_keys=SecretStr("sk-test")))
    assert getattr(model, "stream_usage", False) is True


def test_bound_context_aware_runnable_caps_bound_cache_size() -> None:
    class _StubToolModel(Runnable[LanguageModelInput, AIMessage]):
        def invoke(
            self, input: LanguageModelInput, config: RunnableConfig | None = None, **kwargs: Any
        ) -> AIMessage:
            del input, config, kwargs
            return AIMessage(content="ok")

        def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
            del tools, kwargs
            return self

    cfg = LLMConfig(api_keys=SecretStr("sk-plat"))
    wrapper = ContextAwareChatRunnable(_StubToolModel(), config=cfg, role="execution")
    bound: Any = wrapper.bind_tools([{"type": "function", "function": {"name": "t"}}])

    for i in range(90):
        with bind_llm_override(LLMOverride(api_key=SecretStr(f"sk-byok-{i}"), model="m")):
            bound._resolve_target()

    assert len(bound._bound_cache) <= 64


def test_staging_and_production_config_hardening() -> None:
    for env in (AppEnvironment.STAGING, AppEnvironment.PRODUCTION):
        with pytest.raises(ValidationError):
            ServerConfig(app_env=env, internal_api_key=SecretStr(""))
        with pytest.raises(ValidationError):
            ServerConfig(
                app_env=env,
                internal_api_key=SecretStr("change-me-strong-random-key"),
            )

    base_server = ServerConfig(
        app_env=AppEnvironment.PRODUCTION,
        internal_api_key=SecretStr("strong-random-prod-secret"),
    )
    base_llm = LLMConfig(
        default_api_key=SecretStr("sk-prod"),
        orchestrator_api_key=SecretStr("sk-prod"),
        execution_api_key=SecretStr("sk-prod"),
    )
    pg_ok = PostgresConfig(database_url=SecretStr("postgresql://u:p@ai-postgres:5432/db"))
    redis_ok = RedisConfig(redis_url=SecretStr("redis://ai-redis:18679"))

    with pytest.raises(ValidationError, match="REDIS_URL"):
        Settings(
            server=base_server,
            llm=base_llm,
            database=DatabaseConfig(
                postgres=pg_ok,
                redis=RedisConfig(redis_url=SecretStr("")),
                qdrant=QdrantConfig(qdrant_url="http://ai-qdrant:6333"),
            ),
        )

    with pytest.raises(ValidationError, match="QDRANT_URL"):
        Settings(
            server=base_server,
            llm=base_llm,
            database=DatabaseConfig(
                postgres=pg_ok,
                redis=redis_ok,
                qdrant=QdrantConfig(qdrant_url=""),
            ),
        )


def test_build_revert_artifact_includes_space_id_strips_internals_and_unique_mutation_ids() -> None:
    journal = MemoryJournal()
    m1 = MutationRecord(
        tool="update_work_item",
        entity_type="work_item",
        entity_id="wi-1",
        label="Rename step 1",
        undo_method="PUT",
        undo_path="/api/v1/work-items/wi-1",
        undo_body={"title": "Old 1"},
    )
    m2 = MutationRecord(
        tool="update_work_item",
        entity_type="work_item",
        entity_id="wi-1",
        label="Rename step 2",
        undo_method="PUT",
        undo_path="/api/v1/work-items/wi-1",
        undo_body={"title": "Old 2"},
    )
    assert m1.mutation_id != m2.mutation_id
    journal.record("sp-42", "tr-1", m1)
    journal.record("sp-42", "tr-1", m2)

    artifact = build_revert_artifact(journal, space_id="sp-42", trace_id="tr-1")
    assert artifact is not None
    assert artifact["space_id"] == "sp-42"
    for item in artifact["items"]:
        assert {
            "mutation_id",
            "tool",
            "entity_type",
            "entity_id",
            "label",
            "summary",
            "agent",
        } <= set(item.keys())
        assert item["tool"] == "update_work_item"
        assert item["label"] in {"Rename step 1", "Rename step 2"}
        assert "undo_body" not in item
        assert "undo_path" not in item
        assert "undo_method" not in item

    # Removing by m2.mutation_id preserves m1 even though both share entity_id="wi-1"
    journal.remove("sp-42", "tr-1", [m2.mutation_id])
    remaining = journal.list_mutations("sp-42", "tr-1")
    assert [m.mutation_id for m in remaining] == [m1.mutation_id]


@pytest.mark.asyncio
async def test_circuit_breaker_never_wedges_on_cancelled_half_open_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = {"t": 10.0}
    monkeypatch.setattr("ai.shared.resilience.circuit_breaker.time.monotonic", lambda: now["t"])

    breaker = CircuitBreaker(
        "svc",
        CircuitBreakerConfig(
            failure_threshold=1, recovery_timeout_seconds=5.0, half_open_max_calls=1
        ),
    )
    await breaker.record_failure()
    assert breaker.state == CircuitState.OPEN

    now["t"] = 16.0
    assert breaker.state == CircuitState.HALF_OPEN

    async def _cancelled_probe() -> str:
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await execute_tool_safely(_cancelled_probe, circuit_breaker=breaker, max_retries=0)

    # Probe slot was released immediately, so the next caller can probe and close the breaker
    res = await execute_tool_safely(
        lambda: asyncio.sleep(0, result="recovered"),
        circuit_breaker=breaker,
        max_retries=0,
    )
    assert res == "recovered"
    assert breaker.state == CircuitState.CLOSED


@pytest.mark.asyncio
async def test_postgres_probe_executes_select_1_with_timeout() -> None:
    queries: list[str] = []

    class _DbConn:
        async def execute(self, sql: str) -> None:
            queries.append(sql)

    class _Pool:
        closed = False

        @asynccontextmanager
        async def connection(self) -> AsyncIterator[_DbConn]:
            yield _DbConn()

    class _SlowConn:
        closed = False

        async def execute(self, _sql: str) -> None:
            await asyncio.sleep(0.5)

    class _Saver:
        def __init__(self, conn: Any) -> None:
            self.conn = conn

    ok_probe = PostgresCheckpointerProbe(
        cast(Any, _Saver(_Pool())), configured=True, query_timeout_seconds=0.2
    )
    ok_status = await ok_probe.check()
    assert ok_status.status == "ok"
    assert queries == ["SELECT 1"]

    slow_probe = PostgresCheckpointerProbe(
        cast(Any, _Saver(_SlowConn())),
        configured=True,
        query_timeout_seconds=0.03,
    )
    slow_status = await slow_probe.check()
    assert slow_status.status == "degraded"
    assert "timed out" in slow_status.detail


@pytest.mark.asyncio
async def test_qdrant_upsert_embeds_before_deleting_existing_vectors() -> None:
    qdrant = AsyncQdrantClient(location=":memory:")
    try:
        good_embedder = DeterministicHashEmbedder(dimensions=32)
        store = QdrantKnowledgeStore(qdrant, good_embedder, collection_name="kb_safe_upsert")
        await store.upsert(
            KnowledgeDocumentInput(
                space_id="s1",
                source_type="file",
                source_id="doc-keep",
                title="Original",
                content="Preserved baseline vector content",
            )
        )
        assert await store.has_source(space_id="s1", source_id="doc-keep") is True

        class _FailingEmbedder:
            dimensions = 32

            async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
                del texts
                raise RuntimeError("embedding provider 503")

            async def embed_query(self, text: str) -> list[float]:
                return await good_embedder.embed_query(text)

        failing_store = QdrantKnowledgeStore(
            qdrant, _FailingEmbedder(), collection_name="kb_safe_upsert"
        )
        with pytest.raises(RuntimeError, match="503"):
            await failing_store.upsert(
                KnowledgeDocumentInput(
                    space_id="s1",
                    source_type="file",
                    source_id="doc-keep",
                    title="Updated",
                    content="New content whose embedding fails",
                )
            )

        # Existing vectors were NOT wiped when embed_documents failed
        hits = await store.search(space_id="s1", query="Preserved baseline", limit=5)
        assert len(hits) == 1
        assert hits[0].content == "Preserved baseline vector content"
    finally:
        await qdrant.close()


@pytest.mark.asyncio
async def test_workflow_gate_retry_batch_tracker_registry_turn_and_output_helpers() -> None:
    from typing_extensions import TypedDict

    # 1. route_after_gate loops back to plan_and_act on validation error when step < max_steps
    class _State(TypedDict, total=False):
        step: int
        done: bool
        pending_calls: list[dict[str, Any]]
        approved_calls: list[dict[str, Any]]
        observations: list[dict[str, Any]]
        final_answer: str

    async def plan(state: _State) -> dict[str, Any]:
        nxt = int(state.get("step", 0)) + 1
        if nxt == 1:
            return {"step": 1, "pending_calls": [{"tool": "bad", "args": {}}], "done": False}
        return {"step": 2, "pending_calls": [], "done": True}

    async def gate(state: _State) -> dict[str, Any]:
        obs = list(state.get("observations") or [])
        obs.append({"tool": "bad", "status": "error", "error": "Invalid arguments"})
        return {"pending_calls": [], "approved_calls": [], "observations": obs, "done": False}

    async def execute(_state: _State) -> dict[str, Any]:
        return {}

    async def synth(state: _State) -> dict[str, Any]:
        return {"final_answer": f"recovered_at_step_{state.get('step')}"}

    graph = compile_tool_agent_graph(
        _State,
        {
            "plan_and_act": plan,
            "policy_gate": gate,
            "execute_and_verify": execute,
            "synthesize_response": synth,
        },
        max_steps=3,
    )
    out = await graph.ainvoke({})
    assert out["final_answer"] == "recovered_at_step_2"

    # 2. BatchTracker only marks all-ok `propose` batches terminal
    write_batch = BatchTracker(expected_calls=1)
    write_batch.observe(risk_tier="write", status="ok")
    assert write_batch.is_terminal is False

    propose_batch = BatchTracker(expected_calls=1)
    propose_batch.observe(risk_tier="propose", status="ok")
    assert propose_batch.is_terminal is True

    # 3. format_args_hint renders Literal, Optional/Union, and generic containers
    class _RichArgs(BaseModel):
        mode: Literal["a", "b"]
        note: str | None = None
        tags: list[str] = []

    hint = format_args_hint(_RichArgs)
    assert "mode*: Literal['a', 'b']" in hint
    assert "note: str | None" in hint
    assert "tags: list[str]" in hint

    # 4. recent_tail 2400-char limit with [...truncated], query dedupe, and peer citations
    long_msg = HumanMessage(content="x" * 2600)
    tail = recent_tail([long_msg, HumanMessage(content="current q")], exclude_query="current q")
    assert len(tail) == 1
    assert tail[0].endswith("[...truncated]")
    assert len(tail[0]) > 2400

    peer_md = format_peer_findings(
        [
            {
                "agent": "rag_agent",
                "content": "Key result",
                "citations": [{"source_id": "doc-9", "title": "Paper Nine", "page": 4}],
            }
        ]
    )
    assert "(id=doc-9)" in peer_md
    assert "(p. 4)" in peer_md

    # 5. output.py: prose-wrapped ```json```, unclosed <think>, and single dict content block
    assert parse_json_object(
        'Sure, here is the plan:\n```json\n{"action": "respond"}\n```\nDone!'
    ) == {"action": "respond"}
    assert strip_reasoning("Visible answer <think>unclosed reasoning tail") == "Visible answer"
    assert extract_text({"type": "text", "text": "single block"}) == "single block"
    assert extract_text({"type": "thinking", "thinking": "hidden"}) == ""
