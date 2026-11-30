"""Unit tests for model-free head/tail pruning in SlidingWindowContextPolicy."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from ai.orchestrator.context_policy import SlidingWindowContextPolicy


def test_context_policy_prunes_middle_preserving_head_tail_and_original_message() -> None:
    policy = SlidingWindowContextPolicy(
        max_messages=6,
        max_chars=12_000,
        prune_threshold_chars=1000,
        prune_head_chars=300,
        prune_tail_chars=200,
    )
    long_content = "START_" + ("x" * 2000) + "_END"
    original = AIMessage(content=long_content)
    selected = policy.select_messages([original, HumanMessage(content="follow up")])

    assert len(selected) == 2
    projected = str(selected[0].content)
    assert projected.startswith("START_")
    assert projected.endswith("_END")
    assert "middle pruned" in projected
    assert len(projected) < 1000
    # Original message (checkpoint source of truth) is never mutated
    assert original.content == long_content
