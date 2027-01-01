"""Unit tests for API edge cases: resume precondition guard (409) & upstream error translation."""

from __future__ import annotations

import httpx
import openai
from fastapi.testclient import TestClient
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr
from tests.support.settings import build_settings
from tests.support.wire import chat_view

from ai.api.kernel.admission.errors import translate_upstream_error
from ai.main import create_app
from ai.shared.config.embedding import EmbeddingConfig
from ai.shared.config.llm import LLMConfig
from ai.shared.resilience.contracts import CircuitOpenError

TEST_SETTINGS = build_settings(
    internal_api_key="test-key",
    llm=LLMConfig(
        base_url="https://api.platform.example/v1",
        api_key=SecretStr("sk-platform"),
        model="gemini-2.5-flash",
    ),
    embedding=EmbeddingConfig(dimensions=64, collection_name="test_edge_kb"),
)

_HEADERS = {"X-Internal-Key": "test-key"}


def _openai_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.platform.example/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


def test_resume_without_pending_interrupt_returns_409_across_all_endpoints() -> None:
    llm_calls = 0

    def _counting_llm(_inp: LanguageModelInput) -> AIMessage:
        nonlocal llm_calls
        llm_calls += 1
        return AIMessage(content="should not be called")

    app = create_app(settings=TEST_SETTINGS, default_llm=RunnableLambda(_counting_llm))
    resume_body = {
        "space_id": "space-edge",
        "space_type": "personal",
        "chat_id": "chat-never-interrupted",
        "decision": {},
    }

    with TestClient(app) as client:
        r_sync = client.post("/chat/resume/sync", json=resume_body, headers=_HEADERS)
        assert r_sync.status_code == 409
        assert r_sync.json()["detail"]["error"] == "no_pending_interrupt"

        r_stream = client.post("/chat/resume", json=resume_body, headers=_HEADERS)
        assert r_stream.status_code == 409
        assert r_stream.json()["detail"]["error"] == "no_pending_interrupt"

        r_runs = client.post(
            "/threads/chat-never-interrupted/runs/resume",
            json=resume_body,
            headers=_HEADERS,
        )
        assert r_runs.status_code == 409
        assert r_runs.json()["detail"]["error"] == "no_pending_interrupt"

    assert llm_calls == 0


def test_chat_sync_translates_upstream_503_and_releases_thread_lease() -> None:
    attempts = 0

    def _flaky_llm(_inp: LanguageModelInput) -> AIMessage:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise openai.InternalServerError(
                message="All upstream provider routes failed",
                response=_openai_response(503),
                body={"error": {"message": "circuit breaker cool-down"}},
            )
        return AIMessage(content="Recovered after retry.")

    app = create_app(settings=TEST_SETTINGS, default_llm=RunnableLambda(_flaky_llm))
    payload = {
        "space_id": "space-503",
        "space_type": "personal",
        "chat_id": "chat-503-recovery",
        "messages": [{"role": "user", "content": "hello"}],
    }

    with TestClient(app) as client:
        r1 = client.post(
            "/chat/sync",
            json=payload,
            headers={**_HEADERS, "X-Trace-Id": "trace-503"},
        )
        assert r1.status_code == 503
        assert r1.headers.get("retry-after") == "5"
        detail = r1.json()["detail"]
        assert detail["error"] == "upstream_unavailable"
        assert detail["trace_id"] == "trace-503"
        assert detail["response"]["kind"] == "error"
        assert detail["response"]["status"] == "error"
        assert detail["response"]["error"]["code"] == "upstream_unavailable"
        assert detail["response"]["provenance"]["trace_id"] == "trace-503"

        # Lease must be released so the immediate retry does not get 409 thread_busy.
        r2 = client.post("/chat/sync", json=payload, headers=_HEADERS)
        assert r2.status_code == 200
        assert chat_view(r2.json())["content"] == "Recovered after retry."


def test_business_chat_without_user_token_is_rejected_before_llm() -> None:
    calls = 0

    def _llm(_inp: LanguageModelInput) -> AIMessage:
        nonlocal calls
        calls += 1
        return AIMessage(content="unreachable")

    app = create_app(settings=TEST_SETTINGS, default_llm=RunnableLambda(_llm))
    payload = {
        "space_id": "space-private",
        "space_type": "personal",
        "chat_id": "chat-private",
        "messages": [{"role": "user", "content": "Kiểm tra thư viện của tôi"}],
        "context": {"active_module": "library"},
    }
    with TestClient(app) as client:
        response = client.post("/chat/sync", json=payload, headers=_HEADERS)
    assert response.status_code == 401
    assert response.json()["detail"]["error"] == "delegation_required"
    assert calls == 0


def test_chat_sync_translates_rate_limit_and_timeout() -> None:
    def _rate_limited_llm(_inp: LanguageModelInput) -> AIMessage:
        raise openai.RateLimitError(
            message="Too many requests",
            response=_openai_response(429),
            body=None,
        )

    app_429 = create_app(settings=TEST_SETTINGS, default_llm=RunnableLambda(_rate_limited_llm))
    payload = {
        "space_id": "space-rl",
        "space_type": "personal",
        "chat_id": "chat-rl",
        "messages": [{"role": "user", "content": "ping"}],
    }
    with TestClient(app_429) as client:
        r_rl = client.post("/chat/sync", json=payload, headers=_HEADERS)
        assert r_rl.status_code == 429
        assert r_rl.json()["detail"]["error"] == "upstream_rate_limited"
        assert r_rl.headers.get("retry-after") == "5"

    def _timeout_llm(_inp: LanguageModelInput) -> AIMessage:
        raise openai.APITimeoutError(
            request=httpx.Request("POST", "https://api.platform.example/v1/chat/completions")
        )

    app_504 = create_app(settings=TEST_SETTINGS, default_llm=RunnableLambda(_timeout_llm))
    with TestClient(app_504) as client:
        r_to = client.post("/chat/sync", json=payload, headers=_HEADERS)
        assert r_to.status_code == 504
        assert r_to.json()["detail"]["error"] == "upstream_timeout"
        assert r_to.headers.get("retry-after") == "5"


def test_translate_upstream_error_auth_circuit_and_non_upstream_passthrough() -> None:
    auth_exc = openai.AuthenticationError(
        message="Invalid API key sk-secret123",
        response=_openai_response(401),
        body=None,
    )
    byok_err = translate_upstream_error(auth_exc, trace_id="t1", is_byok=True)
    assert byok_err is not None
    assert byok_err.status_code == 401

    sys_err = translate_upstream_error(auth_exc, trace_id="t2", is_byok=False)
    assert sys_err is not None
    assert sys_err.status_code == 502

    connection_err = translate_upstream_error(
        httpx.ConnectError("DNS lookup failed"), trace_id="t-connection"
    )
    assert connection_err is not None
    assert connection_err.detail["error"] == "upstream_connection_error"
    assert connection_err.detail["retryable"] is True

    cb_err = translate_upstream_error(CircuitOpenError("llm", 12.2), trace_id="t3")
    assert cb_err is not None
    assert cb_err.status_code == 503
    assert cb_err.headers == {"Retry-After": "13"}

    # Genuine programming bugs must NOT be masked as upstream errors.
    assert translate_upstream_error(KeyError("missing_key"), trace_id="t4") is None
