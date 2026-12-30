"""Smoke and wiring tests using pure Dependency Injection (no monkeypatching)."""

from fastapi.testclient import TestClient
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from tests.support.settings import build_settings
from tests.support.wire import chat_view

from ai.main import create_app
from ai.orchestrator.graph import build_root_graph
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.llm.factory import ChatRunnable


def _stub_llm() -> ChatRunnable:
    def _respond(_messages: LanguageModelInput) -> AIMessage:
        return AIMessage(content="stub-ok")

    return RunnableLambda(_respond)


def test_health_endpoint() -> None:
    app = create_app(settings=build_settings(internal_api_key="test-internal-key"), default_llm=_stub_llm())
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app_env"] == "test"
    assert [comp["name"] for comp in body["components"]] == [
        "postgres",
        "redis",
        "qdrant",
        "llm_provider",
    ]
    assert all(comp["status"] == "disabled" for comp in body["components"])


def test_chat_sync_enforces_internal_key_and_runs_graph() -> None:
    app = create_app(
        settings=build_settings(internal_api_key="secret-key"), default_llm=_stub_llm()
    )
    payload = {
        "messages": [{"role": "user", "content": "Hello"}],
        "space_id": "s1",
        "space_type": "personal",
        "chat_id": "c1",
    }
    with TestClient(app) as client:
        unauthorized = client.post("/chat/sync", json=payload)
        assert unauthorized.status_code == 401

        authorized = client.post(
            "/chat/sync",
            json=payload,
            headers={"X-Internal-Key": "secret-key"},
        )
    assert authorized.status_code == 200
    body = chat_view(authorized.json())
    assert body["content"] == "stub-ok"
    assert body["route"] == "answer"
    assert body["status"] == "completed"


async def test_root_graph_compiles_and_invokes() -> None:
    graph = build_root_graph(
        registry=AgentRegistry(), default_llm=_stub_llm(), orchestrator_llm=_stub_llm()
    )
    result = await graph.ainvoke({"messages": [HumanMessage(content="ping")]})
    assert result["final_response"] == "stub-ok"
