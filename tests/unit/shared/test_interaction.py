"""Unit tests for L3 interaction contracts, tools, KV-safe Plan Mode, and SSE translation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai.api.kernel.streaming.translator import SseTranslator
from ai.shared.contracts.interaction import (
    ClarificationAnswer,
    ClarificationQuestion,
    PlanState,
    QuestionOption,
    TodoItem,
    validate_todo_list,
)
from ai.shared.workflow.events import TODO_UPDATED
from ai.shared.workflow.interaction import (
    create_ask_user_tool,
    create_exit_plan_mode_tool,
    create_todo_write_tool,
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


def test_plan_state_preserves_kv_cache_prefix_across_toggles() -> None:
    initial = PlanState()
    assert initial.render_prompt_sections() == ""

    entered = initial.with_active(True)
    assert entered.active is True
    assert entered.entered is True
    active_prompt = entered.render_prompt_sections()
    assert "[Plan Mode Policy]" in active_prompt
    assert "[Plan Mode Status] ACTIVE" in active_prompt

    exited = entered.with_active(False)
    assert exited.active is False
    assert exited.entered is True
    inactive_prompt = exited.render_prompt_sections()
    # Policy prefix remains identical; only trailing status line flips
    assert inactive_prompt.startswith(active_prompt.split("[Plan Mode Status]")[0])
    assert "[Plan Mode Status] INACTIVE" in inactive_prompt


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

    # exit_plan_mode requires `# ` heading
    exit_tool = create_exit_plan_mode_tool()
    with pytest.raises(ValueError, match="Markdown `# ` heading"):
        await exit_tool.ainvoke({"plan": "No heading plan content here"})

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


def test_reduce_exit_plan_mode_requires_exact_approved_sentinel() -> None:
    from ai.orchestrator.pipeline.executor.direct_tool_executor import _reduce_exit_plan_mode

    active_plan = PlanState(active=True, entered=True, draft="# Old")

    # Revision feedback containing the substring "approved" must NOT flip approved=True
    rev = _reduce_exit_plan_mode(
        {"plan": "# Draft"},
        "PLAN_REVISION_REQUESTED: This plan is not approved yet, please revise.",
        active_plan,
    )
    assert rev.plan_state is None

    dismissed = _reduce_exit_plan_mode(
        {"plan": "# Draft"},
        "PLAN_DISMISSED: Plan review dismissed; conclude turn without mutating space.",
        active_plan,
    )
    assert dismissed.plan_state is None

    approved = _reduce_exit_plan_mode(
        {"plan": "# Final Plan"},
        "PLAN_APPROVED: Plan approved by user. Exit Plan Mode and proceed with execution.",
        active_plan,
    )
    assert approved.plan_state is not None
    assert approved.plan_state.approved is True
    assert approved.plan_state.active is False
    assert approved.plan_state.draft == "# Final Plan"
