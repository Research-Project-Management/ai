"""Black-box HTTP E2E tests for real user journeys across live FastAPI routes."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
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
from ai.shared.config.server import AppEnvironment, ServerConfig
from ai.shared.config.settings import Settings
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.interaction import ClarificationQuestion, QuestionOption
from ai.shared.workflow.interaction import _parse_clarification_answers

HEADERS = {"X-Internal-Key": "test-key"}


def _test_settings() -> Settings:
    return Settings(
        server=ServerConfig(
            app_env=AppEnvironment.TEST,
            internal_api_key=SecretStr("test-key"),
        ),
        default_llm=LLMConfig(
            base_url="https://api.platform.example/v1",
            api_key=SecretStr("sk-platform"),
            model="gemini-2.5-flash",
        ),
        embedding=EmbeddingConfig(dimensions=64, collection_name="test_blackbox_kb"),
        database=DatabaseConfig(
            postgres=PostgresConfig(database_url=SecretStr("")),
            redis=RedisConfig(redis_url=SecretStr("")),
            qdrant=QdrantConfig(qdrant_url=""),
        ),
    )


class _RecordingToolLLM:
    """Minimal fake ChatRunnable that records system prompts, user messages & bound tool names."""

    def __init__(self, script: list[AIMessage] | None = None) -> None:
        self.system_prompts: list[str] = []
        self.user_texts: list[str] = []
        self.bound_tool_names: list[list[str]] = []
        self._script = list(script or [])
        self._current_tools: list[str] = []

    def bind_tools(self, tools: list[Any]) -> _RecordingToolLLM:
        clone = _RecordingToolLLM(self._script)
        clone.system_prompts = self.system_prompts
        clone.user_texts = self.user_texts
        clone.bound_tool_names = self.bound_tool_names
        clone._script = self._script
        clone._current_tools = [getattr(t, "name", str(t)) for t in tools]
        self.bound_tool_names.append(list(clone._current_tools))
        return clone

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        config: RunnableConfig | None = None,
    ) -> AIMessage:
        del config
        for msg in messages:
            msg_type = getattr(msg, "type", "")
            if msg_type == "system":
                self.system_prompts.append(str(msg.content))
            elif msg_type == "human":
                self.user_texts.append(str(msg.content))
        if self._script:
            return self._script.pop(0)
        return AIMessage(content="ok")


class _RoutingLLM:
    """Deterministic orchestrator model for API journey tests."""

    async def ainvoke(
        self,
        _messages: list[BaseMessage],
        config: RunnableConfig | None = None,
    ) -> AIMessage:
        del config
        return AIMessage(
            content=(
                '{"task":{"intent":"answer","domains":[],"capabilities":[],'
                '"ambiguity":"low","oos_status":"in_scope","missing_slots":[],'
                '"classification_evidence":["test_router"],"confidence":1.0},'
                '"execution":{"execution_mode":"direct","disposition":"direct",'
                '"topology":"single","complexity":"simple","risk_level":"read",'
                '"requires_evidence":false,"requires_approval":false}}'
            )
        )


def test_slash_remember_persists_memory_and_injects_into_next_chat() -> None:
    llm = _RecordingToolLLM()
    app = create_app(
        settings=_test_settings(),
        default_llm=llm,
        orchestrator_llm=_RoutingLLM(),
        registry=AgentRegistry(),
    )

    with TestClient(app) as client:
        r1 = client.post(
            "/chat/sync",
            headers=HEADERS,
            json={
                "space_id": "space-e2e",
                "chat_id": "chat-mem-1",
                "messages": [{"role": "user", "content": "/remember citation_style=IEEE"}],
            },
        )
        assert r1.status_code == 200
        assert "citation_style" in chat_view(r1.json())["content"]
        assert llm.system_prompts == []  # Pre-graph command did not invoke LLM

        r2 = client.post(
            "/chat/sync",
            headers=HEADERS,
            json={
                "space_id": "space-e2e",
                "chat_id": "chat-mem-2",
                "messages": [{"role": "user", "content": "Draft my abstract"}],
            },
        )
        assert r2.status_code == 200
        assert any("citation_style=IEEE" in p for p in llm.system_prompts)
        assert any("<available_skills>" in p for p in llm.system_prompts)
        assert any(
            "todo_write" in names and "load_skill" in names for names in llm.bound_tool_names
        )


def test_slash_review_steers_prompt_and_slash_compact_runs_pre_graph() -> None:
    llm = _RecordingToolLLM()
    app = create_app(
        settings=_test_settings(),
        default_llm=llm,
        orchestrator_llm=_RoutingLLM(),
        registry=AgentRegistry(),
    )

    with TestClient(app) as client:
        review_res = client.post(
            "/chat/sync",
            headers=HEADERS,
            json={
                "space_id": "space-rev",
                "chat_id": "chat-rev-1",
                "messages": [{"role": "user", "content": "/review Check my methodology claims"}],
            },
        )
        assert review_res.status_code == 200
        assert any(
            "Check my methodology claims" in text and not text.startswith("/review")
            for text in llm.user_texts
        )

        compact_res = client.post(
            "/chat/sync",
            headers=HEADERS,
            json={
                "space_id": "space-rev",
                "chat_id": "chat-rev-1",
                "messages": [{"role": "user", "content": "/compact"}],
            },
        )
        assert compact_res.status_code == 200
        assert "compact" in chat_view(compact_res.json())["content"].lower()


def test_direct_tool_loop_executes_load_skill_end_to_end() -> None:
    llm = _RecordingToolLLM(
        script=[
            AIMessage(
                content="",
                tool_calls=[{"id": "call-1", "name": "load_skill", "args": {"name": "lit-review"}}],
            ),
            AIMessage(content="Loaded literature review workflow and ready."),
        ]
    )
    app = create_app(
        settings=_test_settings(),
        default_llm=llm,
        orchestrator_llm=_RoutingLLM(),
        registry=AgentRegistry(),
    )

    with TestClient(app) as client:
        res = client.post(
            "/chat/sync",
            headers=HEADERS,
            json={
                "space_id": "space-skill",
                "chat_id": "chat-skill-1",
                "messages": [{"role": "user", "content": "Help me do a systematic lit review"}],
            },
        )
        assert res.status_code == 200
        assert "Loaded literature review workflow" in chat_view(res.json())["content"]


def test_extensions_endpoints_expose_commands() -> None:
    llm = _RecordingToolLLM()
    app = create_app(
        settings=_test_settings(),
        default_llm=llm,
        orchestrator_llm=_RoutingLLM(),
        registry=AgentRegistry(),
    )

    with TestClient(app) as client:
        assert client.get("/commands", headers=HEADERS).status_code == 200
        assert client.get("/presets", headers=HEADERS).status_code == 404
        assert client.get("/skills", headers=HEADERS).status_code == 404
        assert client.get("/spaces/s1/mcp", headers=HEADERS).status_code == 404


def test_flux_engine_hitl_resume_envelopes_decode_for_clarification() -> None:
    # ClarificationCard -> flux-engine.ts envelope
    clarification_envelope = {
        "decisions": [
            {
                "type": "approve",
                "edited_action": {
                    "name": "ask_user_question",
                    "args": {"answers": [{"id": "fmt", "selected": ["IEEE"]}]},
                },
            }
        ]
    }
    questions = [
        ClarificationQuestion(
            id="fmt",
            question="Citation format?",
            options=(
                QuestionOption(label="IEEE"),
                QuestionOption(label="APA"),
            ),
        )
    ]
    parsed = _parse_clarification_answers(clarification_envelope, questions)
    assert len(parsed) == 1
    assert parsed[0].id == "fmt"
    assert parsed[0].selected == ("IEEE",)


def test_specialist_shared_todo_write_and_load_skill_work_with_read_tier() -> None:
    from ai.shared.extensions.skills import SkillRegistry
    from ai.shared.workflow.tools import load_skill_tool, todo_write_tool

    todo_spec = todo_write_tool()
    registry = SkillRegistry()
    skill_spec = load_skill_tool(registry)
    assert todo_spec.risk_tier == "read"
    assert skill_spec.risk_tier == "read"

    todo_args = todo_spec.args_schema.model_validate(
        {"todos": [{"content": "Read paper", "status": "in_progress"}]}
    )
    todo_res = asyncio.run(todo_spec.handler(todo_args, {}))
    assert todo_res.status == "ok"
    assert todo_res.data["total"] == 1

    first_skill = registry.list_summaries()[0].name
    skill_args = skill_spec.args_schema.model_validate({"name": first_skill})
    skill_res = asyncio.run(skill_spec.handler(skill_args, {}))
    assert skill_res.status == "ok"
    assert skill_res.data.get("instructions")


def test_detached_runs_endpoint_handles_slash_commands_and_rate_limit_headers() -> None:
    llm = _RecordingToolLLM()
    app = create_app(
        settings=_test_settings(),
        default_llm=llm,
        orchestrator_llm=_RoutingLLM(),
        registry=AgentRegistry(),
    )

    with TestClient(app) as client:
        res = client.post(
            "/threads/chat-run-slash/runs",
            headers=HEADERS,
            json={
                "space_id": "space-run-slash",
                "chat_id": "chat-run-slash",
                "messages": [{"role": "user", "content": "/remember style=ACM"}],
            },
        )
        assert res.status_code == 202
        assert res.json()["status"] == "completed"
        assert "X-RateLimit-Limit" in res.headers
        assert llm.system_prompts == []


def test_proactive_ask_user_question_interrupt_and_resume_no_replay() -> None:
    llm = _RecordingToolLLM(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-ask",
                        "name": "ask_user_question",
                        "args": {
                            "questions": [
                                {
                                    "id": "citation_fmt",
                                    "question": "Which citation style do you prefer?",
                                    "header": "Citation Style",
                                    "options": [
                                        {
                                            "label": "IEEE (Recommended)",
                                            "description": "Compact numbered citations.",
                                        },
                                        {
                                            "label": "APA 7th",
                                            "description": "Author-year citations.",
                                        },
                                    ],
                                }
                            ]
                        },
                    }
                ],
            ),
            AIMessage(content="Got it — formatting your literature review in IEEE style."),
        ]
    )
    app = create_app(
        settings=_test_settings(),
        default_llm=llm,
        orchestrator_llm=_RoutingLLM(),
        registry=AgentRegistry(),
    )

    with TestClient(app) as client:
        paused = client.post(
            "/chat/sync",
            headers=HEADERS,
            json={
                "space_id": "space-clarify",
                "chat_id": "chat-clarify-1",
                "messages": [{"role": "user", "content": "Format my paper citations"}],
            },
        )
        assert paused.status_code == 200
        body = chat_view(paused.json())
        assert body["status"] == "interrupted"
        assert len(llm.system_prompts) == 1
        assert "ask_user_question" in llm.system_prompts[0]

        resumed = client.post(
            "/chat/resume/sync",
            headers=HEADERS,
            json={
                "space_id": "space-clarify",
                "chat_id": "chat-clarify-1",
                "decision": {
                    "decisions": [
                        {
                            "type": "approve",
                            "edited_action": {
                                "name": "ask_user_question",
                                "args": {
                                    "answers": [
                                        {"id": "citation_fmt", "selected": ["IEEE (Recommended)"]}
                                    ]
                                },
                            },
                        }
                    ]
                },
            },
        )
        assert resumed.status_code == 200
        assert "IEEE" in chat_view(resumed.json())["content"]
        # Zero replay of pre-interrupt LLM call (1 before + 1 after = 2 total)
        assert len(llm.system_prompts) == 2
