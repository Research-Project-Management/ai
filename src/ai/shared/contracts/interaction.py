"""L3 interaction contracts: Todo tracking, interactive clarification, and KV-safe Plan Mode."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TodoStatus = Literal["pending", "in_progress", "completed"]


class TodoItem(BaseModel):
    """Single immutable checklist item owned by the active turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str = Field(..., min_length=1, max_length=240)
    status: TodoStatus = "pending"

    @field_validator("content")
    @classmethod
    def _strip_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Todo item content cannot be blank.")
        return cleaned


def coerce_todo_items(raw: Any) -> Any:
    """Normalize common LLM todo shapes (`list[str]` or dict aliases) into TodoItem dicts."""
    if not isinstance(raw, list):
        return raw
    normalized: list[Any] = []
    has_in_progress = False
    for item in raw:
        if isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            status = "pending" if has_in_progress else "in_progress"
            has_in_progress = True
            normalized.append({"content": text, "status": status})
        elif isinstance(item, dict):
            content = item.get("content") or item.get("title") or item.get("task") or ""
            status = str(item.get("status") or "pending").strip().lower()
            if status not in {"pending", "in_progress", "completed"}:
                status = "pending"
            if status == "in_progress":
                if has_in_progress:
                    status = "pending"
                else:
                    has_in_progress = True
            normalized.append({"content": str(content).strip(), "status": status})
        else:
            normalized.append(item)
    return normalized


def validate_todo_list(
    items: Sequence[TodoItem],
    *,
    allow_parallel_in_progress: bool,
) -> tuple[tuple[TodoItem, ...], str]:
    """Validate whole-list replacement invariants and return `(items, concise_summary)`."""
    seen: set[str] = set()
    in_progress = 0
    pending = 0
    completed = 0

    for item in items:
        key = item.content.casefold()
        if key in seen:
            raise ValueError(f"Duplicate todo item: {item.content!r}")
        seen.add(key)
        if item.status == "in_progress":
            in_progress += 1
        elif item.status == "completed":
            completed += 1
        else:
            pending += 1

    if not allow_parallel_in_progress and in_progress > 1:
        raise ValueError(
            "Only one todo item may be 'in_progress' at a time when sequential mode is active."
        )

    summary = (
        f"Updated todo list: {pending} pending, {in_progress} in progress, {completed} completed."
    )
    return tuple(items), summary


class QuestionOption(BaseModel):
    """Selectable choice presented inside a clarification prompt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=300)

    @model_validator(mode="before")
    @classmethod
    def _coerce_option_input(cls, raw: Any) -> Any:
        if isinstance(raw, str):
            return {"label": raw.strip()[:120]}
        if isinstance(raw, dict):
            label = str(
                raw.get("label") or raw.get("title") or raw.get("value") or ""
            ).strip()[:120]
            desc = str(raw.get("description") or "").strip()[:300]
            return {"label": label, "description": desc}
        return raw


class ClarificationQuestion(BaseModel):
    """Structured question asked by the supervisor when user intent is ambiguous."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(..., min_length=1, max_length=64)
    question: str = Field(..., min_length=1, max_length=400)
    header: str = Field(default="", max_length=80)
    options: tuple[QuestionOption, ...] = Field(..., min_length=2, max_length=6)
    multi_select: bool = False

    @model_validator(mode="before")
    @classmethod
    def _coerce_question_input(cls, raw: Any) -> Any:
        if isinstance(raw, str):
            text = raw.strip()[:400]
            return {
                "id": "q1",
                "question": text,
                "options": [
                    {"label": "(Recommended) Provide exact value"},
                    {"label": "Use default / skip"},
                ],
            }
        if not isinstance(raw, dict):
            return raw
        qid = str(raw.get("id") or "q1").strip()[:64] or "q1"
        qtext = str(raw.get("question") or raw.get("prompt") or "").strip()[:400]
        header = str(raw.get("header") or "").strip()[:80]
        raw_opts = raw.get("options")
        opts: list[Any] = list(raw_opts)[:6] if isinstance(raw_opts, list | tuple) else []
        if len(opts) == 1:
            opts.append({"label": "Other / specify"})
        elif not opts:
            opts = [
                {"label": "(Recommended) Provide exact value"},
                {"label": "Other / specify"},
            ]
        return {
            "id": qid,
            "question": qtext,
            "header": header,
            "options": opts,
            "multi_select": bool(raw.get("multi_select", False)),
        }


class ClarificationAnswer(BaseModel):
    """User answer to one clarification question; empty selection means skipped, never approval."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=1, max_length=64)
    selected: tuple[str, ...] = ()
    custom: str | None = None

    @property
    def is_skipped(self) -> bool:
        return len(self.selected) == 0 and not (self.custom or "").strip()


_PLAN_POLICY_SECTION = (
    "[Plan Mode Policy]\n"
    "When Plan Mode is active, focus on exploring requirements, identifying affected files/sources, "
    "and drafting a clear Markdown plan starting with a `# ` title. Do not execute write or "
    "destructive mutations while planning. When the plan is ready for user approval, call "
    "`exit_plan_mode(plan=...)`."
)


class PlanState(BaseModel):
    """KV-cache-preserving Plan Mode state stored on workflow state.

    `entered` stays True after first activation so `plan:policy` remains stably registered
    in the prompt prefix; toggling `active` only flips the tiny trailing `plan:status` line.
    """

    model_config = ConfigDict(frozen=True)

    active: bool = False
    entered: bool = False
    draft: str = ""
    approved: bool = False

    def with_active(self, active: bool) -> PlanState:
        return self.model_copy(
            update={
                "active": active,
                "entered": self.entered or active,
                "approved": False if active else self.approved,
            }
        )

    def render_prompt_sections(self) -> str:
        """Render zero tokens before first entry; preserve stable prefix once entered."""
        if not self.entered:
            return ""
        status_line = (
            "[Plan Mode Status] ACTIVE — draft and validate the plan before mutating workspace state."
            if self.active
            else "[Plan Mode Status] INACTIVE — execute normally."
        )
        return f"{_PLAN_POLICY_SECTION}\n\n{status_line}"

__all__ = [
    "ClarificationAnswer",
    "ClarificationQuestion",
    "PlanState",
    "QuestionOption",
    "TodoItem",
    "TodoStatus",
    "coerce_todo_items",
    "validate_todo_list",
]
