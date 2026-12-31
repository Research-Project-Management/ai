"""Multi-turn trajectory and unit tests for session compaction, shadowing, and rewind."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr, ValidationError

from ai.agent_runtime.workflow.turn import build_turn_tail
from ai.orchestrator.context.budget import (
    SlidingWindowContextPolicy,
    resolve_turn_budget,
)
from ai.orchestrator.context.history.compact import (
    RollingSummaryCompactor,
    find_safe_cut_index,
    is_context_overflow_error,
)
from ai.orchestrator.context.history.rewind import list_thread_checkpoints, rewind_thread_state
from ai.orchestrator.graph import build_root_graph
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.history.session import (
    CompactionConfig,
    ContextBudget,
    SessionSummary,
    estimate_tokens,
)
from ai.shared.llm.catalog import resolve_context_window
from ai.shared.llm.override import LLMOverride, bind_llm_override
from ai.shared.resilience.spill import SpillConfig


class _FakeLLM:
    def __init__(
        self,
        reply: str = '{"text":"User wants a LaTeX introduction.","goals":["write intro"],"decisions":[],"constraints":[],"completed_actions":[],"pending_actions":[],"open_questions":[],"source_refs":[],"entities":[]}',
        *,
        fail: bool = False,
    ) -> None:
        self._reply = reply
        self._fail = fail
        self.calls: list[list[BaseMessage]] = []

    async def ainvoke(self, messages: list[BaseMessage], config: Any = None) -> AIMessage:
        del config
        self.calls.append(list(messages))
        if self._fail:
            raise RuntimeError("summarizer unavailable")
        return AIMessage(content=self._reply)


def test_compaction_config_rejects_invalid_window() -> None:
    with pytest.raises(ValidationError):
        CompactionConfig(trigger_messages=6, keep_recent_messages=6)


def test_context_budget_scales_with_model_window_and_builds_all_tiers() -> None:
    small = ContextBudget.for_context_window(32_000)
    standard = ContextBudget.for_context_window(resolve_context_window("deepseek-chat"))
    large = ContextBudget.for_context_window(resolve_context_window("claude-sonnet-4-6"))

    assert small.max_history_chars < standard.max_history_chars < large.max_history_chars
    assert (
        small.spill_threshold_chars < standard.spill_threshold_chars < large.spill_threshold_chars
    )
    assert (
        small.compaction.trigger_chars
        < standard.compaction.trigger_chars
        < large.compaction.trigger_chars
    )

    # All downstream tiers construct cleanly from the single ContextBudget source of truth
    policy = SlidingWindowContextPolicy.from_budget(large)
    spill_cfg = SpillConfig.from_budget(large)
    compactor = RollingSummaryCompactor(_FakeLLM(), config=large.compaction)
    assert policy is not None
    assert spill_cfg.threshold_chars == large.spill_threshold_chars
    assert compactor is not None
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") >= 3


def test_find_safe_cut_index_preserves_tool_call_pairs() -> None:
    msgs: list[BaseMessage] = [
        HumanMessage(content="q1"),
        AIMessage(
            content="",
            tool_calls=[{"id": "c1", "name": "search", "args": {"q": "rag"}}],
        ),
        ToolMessage(content="result1", tool_call_id="c1"),
        AIMessage(content="a1"),
        HumanMessage(content="q2"),
    ]
    # Cutting at index 2 would split AIMessage(tool_calls) at 1 from ToolMessage at 2.
    assert find_safe_cut_index(msgs, 2) == 1
    assert find_safe_cut_index(msgs, 3) == 3


@pytest.mark.asyncio
async def test_compactor_shadows_old_turns_and_fails_soft_on_error() -> None:
    msgs: list[BaseMessage] = [
        HumanMessage(content=f"user turn {i}") if i % 2 == 0 else AIMessage(content=f"ai turn {i}")
        for i in range(8)
    ]
    cfg = CompactionConfig(trigger_messages=6, keep_recent_messages=2)

    ok_llm = _FakeLLM(
        '{"text":"Goal: benchmark Flux compaction.","goals":["benchmark Flux compaction"],"decisions":[],"constraints":[],"completed_actions":[],"pending_actions":[],"open_questions":[],"source_refs":[],"entities":[]}'
    )
    compactor = RollingSummaryCompactor(ok_llm, config=cfg)
    result = await compactor.compact(msgs, existing=None, config={})
    assert result.summary is not None
    assert result.summary.compacted_count == 6
    assert "benchmark Flux compaction" in result.summary.text

    # Context policy projects summary + unshadowed tail without mutating original messages
    policy = SlidingWindowContextPolicy(max_messages=6, max_chars=12_000)
    projected = policy.select_messages(msgs, summary=result.summary)
    assert len(projected) == 3  # 1 summary SystemMessage + 2 recent messages
    assert "benchmark Flux compaction" in str(projected[0].content)
    assert projected[1].content == "user turn 6"
    assert projected[2].content == "ai turn 7"
    assert len(msgs) == 8

    # Summarizer failure is fail-soft
    broken = RollingSummaryCompactor(_FakeLLM(fail=True), config=cfg)
    assert (await broken.compact(msgs, existing=None, config={})).summary is None


@pytest.mark.asyncio
async def test_compactor_rejects_unstructured_summary_output() -> None:
    msgs: list[BaseMessage] = [
        HumanMessage(content="goal"),
        AIMessage(content="answer"),
        HumanMessage(content="follow up"),
        AIMessage(content="response"),
    ]
    compactor = RollingSummaryCompactor(
        _FakeLLM("free-form prose is not the summary contract"),
        config=CompactionConfig(trigger_messages=4, keep_recent_messages=2),
    )

    result = await compactor.compact(msgs, existing=None, config={})

    assert result.summary is None
    assert result.compacted is False


def test_build_turn_tail_includes_session_summary_for_specialists() -> None:
    state = {
        "session_summary": SessionSummary(text="User prefers IEEE format.", compacted_count=4),
        "messages": [
            HumanMessage(content="earlier"),
            AIMessage(content="ack"),
            HumanMessage(content="latest question"),
        ],
    }
    tail = build_turn_tail(state, exclude_query="latest question")
    assert tail[0].startswith("session_summary: User prefers IEEE format.")
    assert any("user: earlier" in line for line in tail)


@pytest.mark.asyncio
async def test_multi_turn_graph_compacts_and_rewinds_cleanly() -> None:
    chat_llm = _FakeLLM("assistant reply")
    summary_llm = _FakeLLM(
        '{"text":"User asked about Flux session design.","goals":["design Flux session"],"decisions":[],"constraints":[],"completed_actions":[],"pending_actions":[],"open_questions":[],"source_refs":[],"entities":[]}'
    )
    compactor = RollingSummaryCompactor(
        summary_llm,
        config=CompactionConfig(trigger_messages=5, keep_recent_messages=2),
    )
    graph = build_root_graph(
        registry=AgentRegistry(),
        execution_llm=chat_llm,
        compactor=compactor,
        checkpointer=MemorySaver(),
    )
    cfg = {
        "configurable": {
            "thread_id": "chat-compact-1",
            "space_id": "space-1",
            "space_type": "personal",
        }
    }

    # Turns 1 & 2 -> below compaction threshold (4 messages total after turn 2)
    await graph.ainvoke(
        {"messages": [HumanMessage(content="turn 1")], "intent_hint": "answer"}, cfg
    )
    await graph.ainvoke(
        {"messages": [HumanMessage(content="turn 2")], "intent_hint": "answer"}, cfg
    )
    snap_before = await graph.aget_state(cfg)
    assert snap_before.values.get("session_summary") is None
    checkpoints_before = await list_thread_checkpoints(graph, chat_id="chat-compact-1", limit=10)
    pre_compact_cp = checkpoints_before[0].checkpoint_id

    # Turn 3 enters with 5 messages -> triggers compaction, keeping full message history intact
    await graph.ainvoke(
        {"messages": [HumanMessage(content="turn 3")], "intent_hint": "answer"}, cfg
    )
    snap_after = await graph.aget_state(cfg)
    summary = snap_after.values.get("session_summary")
    assert isinstance(summary, SessionSummary)
    assert "Flux session design" in summary.text
    assert len(snap_after.values.get("messages") or []) == 6
    # Direct respond LLM received the compacted summary SystemMessage
    assert any("Flux session design" in str(m.content) for m in chat_llm.calls[-1])

    # Rewind back to pre-compaction checkpoint -> summary reverts to None automatically
    _, msg_count = await rewind_thread_state(
        graph,
        chat_id="chat-compact-1",
        checkpoint_id=pre_compact_cp,
        space_id="space-1",
    )
    assert msg_count == 4
    snap_rewound = await graph.aget_state(cfg)
    assert snap_rewound.values.get("session_summary") is None


def test_dynamic_turn_budget_and_token_window_enforcement() -> None:
    assert resolve_turn_budget({}) is None

    ctx_budget = resolve_turn_budget({"model_id": "claude-sonnet-4-6"})
    assert ctx_budget is not None
    assert ctx_budget.context_window_tokens >= 200_000

    with bind_llm_override(LLMOverride(api_key=SecretStr("sk-test"), model="qwen-plus")):
        override_budget = resolve_turn_budget({"model_id": "claude-sonnet-4-6"})
    assert override_budget is not None
    assert override_budget.context_window_tokens == resolve_context_window("qwen-plus")

    # Token cap drops older messages even when char cap is generous
    policy = SlidingWindowContextPolicy(max_messages=10, max_chars=50_000, max_tokens=200)
    msgs: list[BaseMessage] = [HumanMessage(content="x" * 350) for _ in range(5)]
    selected = policy.select_messages(msgs)
    assert len(selected) == 2


@pytest.mark.asyncio
async def test_token_trigger_compaction_and_overflow_recovery_retry() -> None:
    assert is_context_overflow_error(RuntimeError("Error 400: maximum context length exceeded"))
    assert is_context_overflow_error(ValueError("prompt is too long for model"))
    assert not is_context_overflow_error(RuntimeError("rate limit exceeded"))

    # Token-triggered compaction fires before message/char thresholds
    summary_llm = _FakeLLM(
        '{"text":"Condensed earlier discussion.","goals":[],"decisions":[],"constraints":[],"completed_actions":[],"pending_actions":[],"open_questions":[],"source_refs":[],"entities":[]}'
    )
    compactor = RollingSummaryCompactor(
        summary_llm,
        config=CompactionConfig(
            trigger_messages=20,
            trigger_chars=50_000,
            trigger_tokens=250,
            keep_recent_messages=2,
        ),
    )
    long_msgs: list[BaseMessage] = [
        HumanMessage(content="a" * 350),
        AIMessage(content="b" * 350),
        HumanMessage(content="c" * 350),
        AIMessage(content="d" * 350),
    ]
    tok_summary = await compactor.compact(long_msgs, existing=None, config={})
    assert tok_summary.summary is not None
    assert tok_summary.summary.compacted_count == 2

    # End-to-end overflow recovery in direct_respond: fails once with context_length_exceeded,
    # forces compaction, retries once with compacted summary, and succeeds.
    class _OverflowOnceLLM:
        def __init__(self) -> None:
            self.calls: list[list[BaseMessage]] = []

        async def ainvoke(self, messages: list[BaseMessage], config: Any = None) -> AIMessage:
            del config
            self.calls.append(list(messages))
            if len(self.calls) == 1:
                raise RuntimeError("context_length_exceeded: maximum context length is 32768")
            return AIMessage(content="Recovered after forced compaction.")

    overflow_llm = _OverflowOnceLLM()
    high_threshold_compactor = RollingSummaryCompactor(
        _FakeLLM(
            '{"text":"Forced recovery summary.","goals":[],"decisions":[],"constraints":[],"completed_actions":[],"pending_actions":[],"open_questions":[],"source_refs":[],"entities":[]}'
        ),
        config=CompactionConfig(trigger_messages=50, trigger_chars=100_000, keep_recent_messages=4),
    )
    graph = build_root_graph(
        registry=AgentRegistry(),
        execution_llm=overflow_llm,
        compactor=high_threshold_compactor,
        checkpointer=MemorySaver(),
    )
    cfg = {
        "configurable": {
            "thread_id": "chat-overflow-1",
            "space_id": "space-1",
            "space_type": "personal",
        }
    }
    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content="older q1"),
                AIMessage(content="older a1"),
                HumanMessage(content="older q2"),
                AIMessage(content="older a2"),
                HumanMessage(content="latest q3"),
            ],
            "intent_hint": "answer",
        },
        cfg,
    )
    assert result["final_response"] == "Recovered after forced compaction."
    assert len(overflow_llm.calls) == 2
    assert any("Forced recovery summary" in str(m.content) for m in overflow_llm.calls[1])
    snap = await graph.aget_state(cfg)
    assert isinstance(snap.values.get("session_summary"), SessionSummary)
