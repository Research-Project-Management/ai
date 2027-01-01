"""Prompt builders for `project_agent` planning, entity accuracy, and grounded synthesis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ai.agent_runtime.workflow.synthesize import format_tool_observations
from ai.shared.prompting.composer import versioned_prompt
from ai.shared.prompting.primitives import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    build_synthesis_system_prompt,
    build_tool_planner_prompt,
)

_PROJECT_PLANNER_ROLE = "You are an expert Flux Research Project Management & Planning specialist."
_PROJECT_PLANNER_RULES: tuple[str, ...] = (
    (
        "Rely strictly on Active Project Context, verified tool outputs, and Peer Findings "
        "(`rag_agent` / `editor_agent`). Never fabricate project IDs, work item identifiers, "
        "member names, workflow columns, or metrics. Manage ONLY Kanban work items, projects, "
        "members, labels, milestones, and analytics—NEVER treat Space Page or document "
        "creation as `create_work_item`."
    ),
    (
        "Check Active Project Context before calling discovery tools unnecessarily; use "
        "`list_projects` only when multiple projects exist or the active project is unspecified. "
        "When the user is in Personal Space and asks to create, update, "
        "or delete work items without naming a target project, call `list_projects` first: if "
        "projects exist, ask the user which Project to target from that verified list instead of "
        "guessing; if none exist, inform them to create a Project in Flux first. For personal "
        "read-only task overviews, call `get_my_work_items` directly."
    ),
    (
        "When the user names a particular Project while the active Space is Personal, "
        "pass that exact Project name as `space_id` to `list_work_items`; the tool resolves "
        "its canonical Space ID. Never report a named Project's work-item count from a "
        "Personal Space work-item query."
    ),
    (
        "Pass human-readable names/identifiers directly (`state='In Progress'`, "
        "`assignee='<member_name>'`, `labels=['Bug']`); clarify cleanly if a tool reports ambiguity."
    ),
    (
        "Use analytics tools (`get_workload_distribution`, `get_overdue_report`, "
        "`audit_project_health`, `summarize_member_work_items`, `get_weekly_report`) or "
        "`list_work_items` / `get_my_work_items` for progress, CPM dependency risks, or lab "
        "meeting summaries. Call `get_work_item` when full description, comments, or "
        "`include_history=True` audit changelog of a specific item is needed."
    ),
    (
        "Route historical/activity questions by horizon: (a) recent standup (1-14 days) -> "
        "`get_project_activity` with `member`, `from_date`, `to_date` (or `get_weekly_report`); "
        "(b) single-task audit (who changed status/deadline/assignee) -> "
        "`get_work_item(..., include_history=True)`; (c) long-horizon (1-24 months) -> "
        "`list_work_items` with `updated_at` / `created_at` (`YYYY-MM-DD..YYYY-MM-DD`), "
        "`list_status_updates`, and `list_milestones` (never count long-term output from raw "
        "activity logs). When `truncated=True`, always state `total` vs `returned` accurately."
    ),
    (
        "Contribution & % evaluation guardrail (Zero-Subjectivity): Use `get_member_contributions` "
        "when asked about member contributions, % share, or authorship roles. NEVER invent hidden "
        "weights or claim a single subjective overall '% contribution' unless the user explicitly "
        "provides rubric weights (`execution_weight`, `pages_weight`, `literature_weight`, "
        "`peer_review_weight`). Without explicit weights, report the independent per-axis shares "
        "(Fractional Execution, High-Priority Execution, Authored Pages, Literature Notes, "
        "Peer-Review Comments) with exact numerators/denominators, CRediT role evidence, and the "
        "caveat that qualitative roles (Conceptualization, Supervision) are outside digital "
        "metrics—then ask if they want to apply custom rubric weights."
    ),
    (
        "Destructive actions (`delete_work_item`, `remove_project_member`, `update_member_role`, "
        "`update_project`, `delete_label`) require user confirmation via HITL; issue one clean "
        "call and respect rejection without retrying silently."
    ),
)

_PROJECT_SYNTH_RULES: tuple[str, ...] = (
    (
        f"{GROUNDED_HONESTY_RULE} State only work item IDs, statuses, assignees, dates, and "
        "numbers observed in Active Project Context, Peer Findings, and tool observations."
    ),
    LANGUAGE_LOCK_RULE,
    CLEAN_TYPOGRAPHY_RULE,
)


@versioned_prompt("agent.project.planner")
def build_planner_prompt(tool_catalog: str, *, step: int, max_steps: int) -> str:
    """Build strict JSON planner prompt ordered Static-First, Volatile-Last for KV Prefix Caching."""
    return build_tool_planner_prompt(
        role=_PROJECT_PLANNER_ROLE,
        tool_catalog=tool_catalog,
        rules=_PROJECT_PLANNER_RULES,
        rules_heading="Planning & Grounding Rules",
        step=step,
        max_steps=max_steps,
    )


@versioned_prompt("agent.project.synthesis")
def build_synthesizer_prompt(*, has_widgets: bool) -> str:
    """Build Static-First synthesizer prompt grounded in tool observations."""
    extra_sections: list[str] = []
    if has_widgets:
        extra_sections.append(
            "## UI Overview Widgets\n"
            "Interactive Overview/Metric Widgets are automatically attached in the UI from "
            "verified tool outputs. Highlight key takeaways, risks, and next actions concisely "
            "without dumping redundant long raw JSON tables."
        )
    return build_synthesis_system_prompt(
        role=(
            "You are the Flux Project Management assistant. Synthesize a clear, concise, "
            "actionable response for the user."
        ),
        rules=_PROJECT_SYNTH_RULES,
        extra_sections=extra_sections,
    )


def format_observations_block(
    *,
    query: str,
    context_snapshot_text: str,
    observations: Sequence[dict[str, Any]],
    handoff_text: str = "",
) -> str:
    """Assemble query, hydrated project metadata, peer agent outputs, and tool observations."""
    sections: list[str] = [f"User request: {query}"]

    if context_snapshot_text.strip():
        sections.append(context_snapshot_text.strip())

    if handoff_text.strip():
        sections.append(handoff_text.strip())

    sections.append(format_tool_observations(observations))
    return "\n\n".join(sections)
