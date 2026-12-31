"""Synthetic long-context lifecycle stress evaluator."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from ai.orchestrator.context.budget import SlidingWindowContextPolicy
from ai.orchestrator.context.history.compact import RollingSummaryCompactor
from ai.shared.contracts.history.session import CompactionConfig, ContextBudget, estimate_tokens


def _build_long_conversation(turns: int) -> list[HumanMessage | AIMessage | ToolMessage]:
    messages: list[HumanMessage | AIMessage | ToolMessage] = []
    for index in range(turns):
        messages.append(
            HumanMessage(
                content=(
                    f"Research turn {index}: compare the experimental setup, limitations, "
                    + ("detail " * 110)
                )
            )
        )
        call_id = f"call-{index}"
        messages.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "paper_lookup",
                        "args": {"query": f"study-{index}"},
                        "id": call_id,
                        "type": "tool_call",
                    }
                ],
            )
        )
        messages.append(
            ToolMessage(
                content=f"Verified observation {index}: " + ("evidence " * 80),
                tool_call_id=call_id,
            )
        )
    return messages


async def _run_mode(
    messages: list[HumanMessage | AIMessage | ToolMessage],
    *,
    mode: str,
    budget: ContextBudget,
) -> dict[str, Any]:
    summary = None
    if mode == "enabled":
        summarizer = RunnableLambda(
            lambda _: AIMessage(
                content='{"text":"Compacted verified research history with preserved tool evidence.","goals":[],"decisions":[],"constraints":[],"completed_actions":[],"pending_actions":[],"open_questions":[],"source_refs":[],"entities":[]}'
            )
        )
        compactor = RollingSummaryCompactor(
            summarizer,
            config=CompactionConfig(
                trigger_messages=12,
                trigger_chars=5_000,
                trigger_tokens=1_400,
                keep_recent_messages=6,
                max_summary_chars=1_000,
            ),
        )
        result = await compactor.compact(messages, existing=None, config={})
        summary = result.summary

    policy = SlidingWindowContextPolicy.from_budget(budget)
    selected = policy.select_messages(messages, summary=summary, budget=budget)
    selected_text = "\n".join(str(message.content) for message in selected)
    compacted_count = summary.compacted_count if summary is not None else 0
    safe_cut = compacted_count == 0 or (
        compacted_count < len(messages)
        and not isinstance(messages[compacted_count], ToolMessage)
        and not (
            isinstance(messages[compacted_count - 1], AIMessage)
            and bool(getattr(messages[compacted_count - 1], "tool_calls", None))
        )
    )
    return {
        "mode": mode,
        "total_messages": len(messages),
        "selected_messages": len(selected),
        "total_estimated_tokens": sum(estimate_tokens(str(m.content)) for m in messages),
        "selected_estimated_tokens": estimate_tokens(selected_text),
        "summary_present": summary is not None,
        "compacted_count": compacted_count,
        "safe_tool_pair_cut": safe_cut,
        "selected_chars": len(selected_text),
    }


async def run_stress(*, turns: int = 30) -> dict[str, Any]:
    """Run enabled/disabled compaction over a deterministic long conversation."""
    messages = _build_long_conversation(max(12, turns))
    budget = ContextBudget.for_context_window(32_000)
    rows = [
        await _run_mode(messages, mode="enabled", budget=budget),
        await _run_mode(messages, mode="disabled", budget=budget),
    ]
    return {
        "artifact": "orchestrator_context_lifecycle_stress",
        "schema": "flux.orchestrator.context_lifecycle_stress.v1",
        "turns": max(12, turns),
        "message_count": len(messages),
        "rows": rows,
        "limitations": [
            "Synthetic deterministic summarizer; this measures lifecycle mechanics, not provider summarization quality.",
            "Tool payloads are controlled fixtures and do not represent the full production corpus distribution.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = asyncio.run(run_stress(turns=args.turns))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
