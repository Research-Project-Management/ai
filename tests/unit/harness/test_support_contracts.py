"""Contract tests for the shared HTTP payload builders."""

from __future__ import annotations

from tests.support.contracts import chat_payload, resume_payload


def test_chat_payload_always_contains_required_space_contract() -> None:
    assert chat_payload("hello") == {
        "messages": [{"role": "user", "content": "hello"}],
        "space_id": "test-space",
        "space_type": "personal",
    }


def test_chat_payload_allows_scenario_overrides_without_dropping_defaults() -> None:
    payload = chat_payload(
        "run",
        space_id="project-1",
        space_type="project",
        chat_id="chat-1",
        grounding_required=True,
    )
    assert payload["space_type"] == "project"
    assert payload["chat_id"] == "chat-1"
    assert payload["grounding_required"] is True


def test_resume_payload_always_contains_required_space_contract() -> None:
    payload = resume_payload({"approved": True}, chat_id="chat-1")
    assert payload["space_type"] == "personal"
    assert payload["chat_id"] == "chat-1"
