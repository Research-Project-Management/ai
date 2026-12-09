"""L3 workflow tools: todo_write, ask_user_question (supervisor-only), and exit_plan_mode."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from ai.shared.contracts.interaction import (
    ClarificationAnswer,
    ClarificationQuestion,
    TodoItem,
)
from ai.shared.workflow.tools import TodoWriteArgs, publish_validated_todos


class _AskUserInput(BaseModel):
    questions: list[ClarificationQuestion] = Field(
        ...,
        min_length=1,
        max_length=4,
        description="1 to 4 concise clarification questions with recommended options.",
    )


class _ExitPlanModeInput(BaseModel):
    plan: str = Field(
        ...,
        min_length=10,
        description="Markdown execution plan starting with a `# ` heading.",
    )


def create_todo_write_tool(
    *,
    allow_parallel_in_progress: bool = False,
    agent_name: str = "supervisor",
) -> BaseTool:
    """Create a validated `todo_write` tool with explicit sequential/parallel policy."""
    policy_note = (
        "Multiple items may be 'in_progress' simultaneously."
        if allow_parallel_in_progress
        else "At most ONE item may be 'in_progress' at a time."
    )

    async def _run(todos: list[TodoItem], config: RunnableConfig) -> str:
        _, summary, _ = await publish_validated_todos(
            todos,
            config,
            agent_name=agent_name,
            allow_parallel_in_progress=allow_parallel_in_progress,
        )
        return summary

    return StructuredTool.from_function(
        coroutine=_run,
        name="todo_write",
        description=(
            "Replace the current turn's live task checklist. Use for multi-step work so the user "
            f"can track progress. {policy_note}"
        ),
        args_schema=TodoWriteArgs,
    )


def _unwrap_resume_payload(raw: Any) -> dict[str, Any]:
    """Normalize flat resume dicts AND HITL `{ decisions: [{ type, edited_action: { args } }] }` envelopes."""
    if not isinstance(raw, dict):
        return {}
    decisions = raw.get("decisions")
    if isinstance(decisions, list) and decisions and isinstance(decisions[0], dict):
        first = decisions[0]
        edited = first.get("edited_action")
        args = edited.get("args") if isinstance(edited, dict) else None
        unwrapped: dict[str, Any] = dict(args) if isinstance(args, dict) else {}
        decision_type = str(first.get("type") or "").strip().lower()
        if "approved" not in unwrapped and decision_type in {"approve", "reject"}:
            unwrapped["approved"] = decision_type == "approve"
        if "feedback" not in unwrapped and isinstance(first.get("message"), str):
            unwrapped["feedback"] = first["message"]
        return unwrapped
    return dict(raw)


def _parse_clarification_answers(
    raw: Any,
    questions: list[ClarificationQuestion],
) -> list[ClarificationAnswer]:
    unwrapped = _unwrap_resume_payload(raw)
    raw_list = unwrapped.get("answers") if unwrapped else raw
    by_id: dict[str, ClarificationAnswer] = {}
    if isinstance(raw_list, list):
        for entry in raw_list:
            if not isinstance(entry, dict):
                continue
            qid = str(entry.get("id") or "").strip()
            if not qid:
                continue
            selected = tuple(
                str(s).strip() for s in (entry.get("selected") or []) if str(s).strip()
            )
            custom = str(entry.get("custom") or "").strip() or None
            by_id[qid] = ClarificationAnswer(id=qid, selected=selected, custom=custom)
    return [by_id.get(q.id, ClarificationAnswer(id=q.id)) for q in questions]


def create_ask_user_tool(*, is_subagent: bool = False) -> BaseTool:
    """Create supervisor-only interactive clarification tool (separate from destructive HITL)."""

    async def _run(questions: list[ClarificationQuestion], config: RunnableConfig) -> str:
        if is_subagent:
            return (
                "Subagents cannot ask the user directly. Return unresolved questions "
                "to the supervisor instead."
            )
        inline_qs = "\n".join(f"- {q.question}" for q in questions)
        has_thread = bool(str((config.get("configurable") or {}).get("thread_id") or "").strip())
        if not has_thread:
            return (
                "Interactive pause unavailable (stateless run). Ask the user these exact "
                f"clarification questions directly in your text reply now:\n{inline_qs}"
            )
        payload = {
            "kind": "clarification",
            "questions": [q.model_dump() for q in questions],
        }
        try:
            raw_reply = interrupt(payload)
        except (RuntimeError, KeyError):
            # Fallback when invoked outside a checkpointer-backed Pregel scratchpad.
            return (
                "Interactive pause unavailable (stateless run). Ask the user these exact "
                f"clarification questions directly in your text reply now:\n{inline_qs}"
            )
        answers = _parse_clarification_answers(raw_reply, questions)
        lines: list[str] = []
        for ans in answers:
            if ans.is_skipped:
                lines.append(f"- {ans.id}: skipped (do not assume permission)")
            else:
                chosen = ", ".join(ans.selected)
                detail = (
                    f"{chosen} | custom: {ans.custom}"
                    if (chosen and ans.custom)
                    else (chosen or ans.custom or "")
                )
                lines.append(f"- {ans.id}: {detail}")
        return "User clarification responses:\n" + "\n".join(lines)

    return StructuredTool.from_function(
        coroutine=_run,
        name="ask_user_question",
        description=(
            "Pause and ask the user 1-3 concise structured clarification questions ONLY when "
            "subjective user preferences or ambiguous write/plan scope genuinely block proceeding. "
            "Do NOT use this for factual lookups, web searches, or entity summaries—run search "
            "tools directly instead. Put your recommended option first with '(Recommended)' and a "
            "1-sentence tradeoff. An empty selected list with no custom text means the user skipped "
            "(never treat skip as approval). Subagents cannot call this directly and must return "
            "unresolved questions in their final result. Never use this for destructive approval gates."
        ),
        args_schema=_AskUserInput,
    )


def create_exit_plan_mode_tool() -> BaseTool:
    """Create `exit_plan_mode` tool that submits a Markdown plan for user review via interrupt."""

    async def _run(plan: str) -> str:
        cleaned = plan.strip()
        if not cleaned.startswith("# "):
            raise ValueError("Plan must start with a Markdown `# ` heading.")
        raw_reply = interrupt({"kind": "plan_review", "plan": cleaned})
        reply = _unwrap_resume_payload(raw_reply)
        if not reply or reply.get("dismissed") is True:
            return (
                "PLAN_DISMISSED: Plan review dismissed; conclude turn without mutating workspace."
            )
        if reply.get("approved") is True:
            return (
                "PLAN_APPROVED: Plan approved by user. Exit Plan Mode and proceed with execution."
            )
        feedback = str(reply.get("feedback") or "Revise the plan based on user feedback.").strip()
        return f"PLAN_REVISION_REQUESTED: {feedback}"

    return StructuredTool.from_function(
        coroutine=_run,
        name="exit_plan_mode",
        description=(
            "Submit a finished Markdown plan (starting with `# `) for user approval before "
            "exiting Plan Mode and starting execution."
        ),
        args_schema=_ExitPlanModeInput,
    )
