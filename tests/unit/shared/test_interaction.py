"""Unit tests for L3 interaction contracts, tools, and SSE translation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai.agent_runtime.workflow.events import TODO_UPDATED
from ai.api.kernel.streaming.translator import SseTranslator
from ai.orchestrator.tools.interaction import (
    create_ask_user_tool,
    create_todo_write_tool,
)
from ai.shared.contracts.interaction import (
    ClarificationAnswer,
    ClarificationQuestion,
    QuestionOption,
    TodoItem,
    validate_todo_list,
)


def test_validate_todo_list_enforces_uniqueness_and_sequential_in_progress() -> None:
    items = [
        TodoItem(content="Gather sources", status="completed"),
        TodoItem(content="Draft Related Work", status="in_progress"),
        TodoItem(content="Verify citations", status="pending"),
    ]
    validated, summary = validate_todo_list(items, allow_parallel_in_progress=False)
    assert len(validated) == 3
    assert summary == "Updated todo list: 1 pending, 1 in progress, 1 completed."

    # Reject duplicate content (case-insensitive)
    with pytest.raises(ValueError, match="Duplicate todo item"):
        validate_todo_list(
            [TodoItem(content="Draft"), TodoItem(content="draft")],
            allow_parallel_in_progress=True,
        )

    # Reject >1 in_progress in sequential mode, allow in parallel mode
    two_active = [
        TodoItem(content="Step A", status="in_progress"),
        TodoItem(content="Step B", status="in_progress"),
    ]
    with pytest.raises(ValueError, match="Only one todo item"):
        validate_todo_list(two_active, allow_parallel_in_progress=False)
    ok_parallel, _ = validate_todo_list(two_active, allow_parallel_in_progress=True)
    assert len(ok_parallel) == 2

    # Extra fields forbidden
    with pytest.raises(ValidationError):
        TodoItem.model_validate({"content": "x", "status": "pending", "priority": "high"})


def test_ask_user_tool_limits_clarification_to_three_questions() -> None:
    schema = create_ask_user_tool().args_schema
    question = {"id": "q", "question": "Which format?", "options": ["IEEE", "APA"]}

    schema.model_validate({"questions": [question] * 3})
    with pytest.raises(ValidationError):
        schema.model_validate({"questions": [question] * 4})


@pytest.mark.asyncio
async def test_todo_tool_subagent_clarification_guard_and_sse_translation() -> None:
    todo_tool = create_todo_write_tool(allow_parallel_in_progress=False)
    result = await todo_tool.ainvoke(
        {"todos": [{"content": "Read paper", "status": "in_progress"}]},
        config={},
    )
    assert "0 pending, 1 in progress, 0 completed" in result

    # Subagents are strictly forbidden from interrupting the user directly
    sub_ask = create_ask_user_tool(is_subagent=True)
    blocked = await sub_ask.ainvoke(
        {
            "questions": [
                ClarificationQuestion(
                    id="q1",
                    question="Which citation style?",
                    options=(QuestionOption(label="IEEE"), QuestionOption(label="APA")),
                ).model_dump()
            ]
        }
    )
    assert "Subagents cannot ask the user directly" in blocked

    # Skipped answer semantics
    assert ClarificationAnswer(id="q1").is_skipped is True
    assert ClarificationAnswer(id="q1", selected=("IEEE",)).is_skipped is False

    # SSE translator maps TODO_UPDATED cleanly
    translator = SseTranslator(specialist_names=frozenset())
    pairs = translator.translate_pairs(
        {
            "event": "on_custom_event",
            "name": TODO_UPDATED,
            "data": {"todos": [{"content": "Read paper", "status": "completed"}]},
        }
    )
    assert pairs == [(TODO_UPDATED, {"todos": [{"content": "Read paper", "status": "completed"}]})]
