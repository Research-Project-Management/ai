from __future__ import annotations

from langchain_core.messages import HumanMessage

from ai.api.kernel.lifecycle.preparation import build_chat_graph_input
from ai.api.kernel.lifecycle.reception import build_input_envelope
from ai.api.kernel.schemas import ChatRequest
from ai.shared.contracts.identity.space import SpaceContext


def test_reception_envelope_preserves_raw_and_normalized_request_context() -> None:
    payload = ChatRequest(
        messages=[{"role": "user", "content": "  Find papers  "}],
        space_id="space-1",
        space_type="personal",
        chat_id="chat-1",
        page_id="page-1",
        document_ids=["doc-1"],
        intent_hint="research",
        context={"locale": "vi-VN"},
    )
    envelope = build_input_envelope(
        payload,
        SpaceContext(space_id="space-1", space_type="personal", chat_id="chat-1", page_id="page-1"),
        [HumanMessage(content="Find papers")],
        channel="chat_sync",
    )

    assert envelope.raw_messages[0].content == "  Find papers  "
    assert envelope.messages[0].content == "Find papers"
    assert envelope.space.space_id == "space-1"
    assert envelope.request_context["intent_hint"] == "research"
    assert envelope.channel == "chat_sync"


def test_reception_envelope_marks_chat_without_id_as_stateless() -> None:
    payload = ChatRequest(
        messages=[{"role": "user", "content": "Hello"}],
        space_id="space-1",
        space_type="personal",
        stateless=True,
    )
    envelope = build_input_envelope(
        payload,
        SpaceContext(space_id="space-1", space_type="personal", chat_id="stateless-1"),
        [HumanMessage(content="Hello")],
        channel="chat",
    )

    assert envelope.stateless is True
    assert envelope.conversation_id == "stateless-1"


def test_graph_input_carries_reception_envelope() -> None:
    payload = ChatRequest(
        messages=[{"role": "user", "content": "Plan an experiment"}],
        space_id="space-1",
        space_type="project",
        chat_id="chat-1",
    )
    space = SpaceContext(
        space_id="space-1", space_type="project", chat_id="chat-1", trace_id="trace-1"
    )
    envelope = build_input_envelope(
        payload,
        space,
        [HumanMessage(content="Plan an experiment")],
        channel="chat",
    )

    graph_input = build_chat_graph_input(
        payload,
        space,
        [HumanMessage(content="Plan an experiment")],
        input_envelope=envelope,
    )

    assert graph_input["input_envelope"] == envelope


def test_reception_normalizes_specialist_intent_aliases() -> None:
    payload = ChatRequest(
        messages=[{"role": "user", "content": "Read my library"}],
        space_id="space-1",
        space_type="personal",
        intent_hint="library",
    )
    envelope = build_input_envelope(
        payload,
        SpaceContext(space_id="space-1", space_type="personal", chat_id="chat-1"),
        [HumanMessage(content="Read my library")],
        channel="chat_sync",
    )

    assert envelope.request_context["intent_hint"] == "library_agent"
