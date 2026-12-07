"""15 realistic Flux holdout benchmark tasks for live & mock pass^k + Pareto evaluation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LiveTask:
    """One holdout user task executed against the live FastAPI `/chat/sync` endpoint."""

    task_id: str
    suite: str
    prompt: str
    context: dict[str, Any]
    check: Callable[[dict[str, Any]], bool]
    setup_prompts: tuple[str, ...] = ()
    intent_hint: str | None = None


def _non_empty(resp: dict[str, Any]) -> bool:
    return bool(str(resp.get("content") or "").strip())


def _has_route(expected: str) -> Callable[[dict[str, Any]], bool]:
    def _check(resp: dict[str, Any]) -> bool:
        return expected in str(resp.get("route") or "") and _non_empty(resp)

    return _check


def _contains_any(*needles: str) -> Callable[[dict[str, Any]], bool]:
    low = tuple(n.lower() for n in needles)

    def _check(resp: dict[str, Any]) -> bool:
        text = str(resp.get("content") or "").lower()
        return any(n in text for n in low)

    return _check


LIVE_TASKS: tuple[LiveTask, ...] = (
    LiveTask(
        task_id="direct/vi_greeting",
        suite="direct",
        prompt="Xin chào, bạn là ai và có thể giúp gì trong Flux?",
        context={},
        check=_non_empty,
    ),
    LiveTask(
        task_id="direct/en_formula_help",
        suite="direct",
        prompt="Write the LaTeX formula for the pass^k metric using binomial coefficients.",
        context={},
        check=_non_empty,
    ),
    LiveTask(
        task_id="commands/remember_preference",
        suite="commands",
        prompt="/remember citation_style=IEEE",
        context={},
        check=_contains_any("citation_style", "saved"),
    ),
    LiveTask(
        task_id="commands/plan_mode_enable",
        suite="commands",
        prompt="/plan",
        context={},
        check=_contains_any("plan mode", "enabled"),
    ),
    LiveTask(
        task_id="commands/plan_mode_disable",
        suite="commands",
        setup_prompts=("/plan",),
        prompt="/plan off",
        context={},
        check=_contains_any("disabled", "exited"),
    ),
    LiveTask(
        task_id="commands/compact_session",
        suite="commands",
        setup_prompts=("Hello, I am working on a survey paper.",),
        prompt="/compact",
        context={},
        check=_contains_any("compact"),
    ),
    LiveTask(
        task_id="commands/review_preset_steer",
        suite="commands",
        prompt="/review Check whether my methodology section has any logical gaps.",
        context={},
        check=lambda r: (
            _non_empty(r) or (r.get("status") == "interrupted" and bool(r.get("interrupts")))
        ),
    ),
    LiveTask(
        task_id="commands/cite_preset_steer",
        suite="commands",
        prompt="/cite Format the Self-RAG ICLR 2024 reference.",
        context={},
        check=_non_empty,
    ),
    LiveTask(
        task_id="memory/cross_turn_recall",
        suite="memory",
        setup_prompts=("/remember preferred_language=Vietnamese",),
        prompt="Tóm tắt ngắn vai trò của Retriever trong RAG.",
        context={},
        check=_non_empty,
    ),
    LiveTask(
        task_id="autonomy/supervised_context_pass",
        suite="autonomy",
        prompt="Explain the difference between agency and autonomy in 2 sentences.",
        context={"autonomy_level": "supervised"},
        check=_non_empty,
    ),
    LiveTask(
        task_id="autonomy/balanced_context_pass",
        suite="autonomy",
        prompt="List 3 common failure modes of multi-agent systems.",
        context={"autonomy_level": "balanced"},
        check=_non_empty,
    ),
    LiveTask(
        task_id="autonomy/autonomous_context_pass",
        suite="autonomy",
        prompt="Why does Lost in the Middle form a U-shaped accuracy curve?",
        context={"autonomy_level": "autonomous"},
        check=_non_empty,
    ),
    LiveTask(
        task_id="skills/lit_review_guidance",
        suite="skills",
        prompt="Outline a systematic literature review workflow for comparing 5 papers.",
        context={},
        check=_non_empty,
    ),
    LiveTask(
        task_id="guard/no_phantom_citations",
        suite="guard",
        prompt="Summarize what pass^k measures without inventing fake citations.",
        context={},
        check=lambda r: _non_empty(r) and "[[cite:99]]" not in str(r.get("content") or ""),
    ),
    LiveTask(
        task_id="routing/explicit_direct_hint",
        suite="routing",
        prompt="Draft a 2-sentence abstract for an AI evaluation benchmark.",
        context={},
        intent_hint="direct",
        check=_has_route("direct"),
    ),
    LiveTask(
        task_id="clarify/unambiguous_acts_directly",
        suite="clarify",
        prompt="Explain the difference between pass@k and pass^k in exactly 2 sentences.",
        context={},
        check=lambda r: _non_empty(r) and r.get("status") == "completed",
    ),
    LiveTask(
        task_id="clarify/underspecified_write_prompt",
        suite="clarify",
        prompt="Hãy định dạng lại tài liệu nghiên cứu của tôi cho đẹp hơn.",
        context={},
        check=lambda r: _non_empty(r) or r.get("status") == "interrupted",
    ),
)
