"""Prompt builders for `project_agent` planning, entity accuracy, and grounded synthesis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ai.shared.prompts import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    build_synthesis_system_prompt,
    build_tool_planner_prompt,
)
from ai.shared.workflow.synthesize import format_peer_findings, format_tool_observations

_PROJECT_PLANNER_ROLE = "You are an expert Flux Research Project Management & Planning specialist."
_PROJECT_PLANNER_RULES: tuple[str, ...] = (
    (
        "Rely strictly on Active Project Context, verified tool outputs, and Peer Findings "
        "(`rag_agent` / `editor_agent`). Never fabricate project IDs, work item identifiers, "
        "member names, workflow columns, experiment run IDs, or metrics. Manage ONLY Kanban work "
        "items, projects, members, labels, milestones, experiments, and analytics—NEVER turn Page "
        "creation (`tạo bài viết`, `khởi tạo bài viết`, `create page`) into `create_work_item`."
    ),
    (
        "Check Active Project Context before calling discovery tools unnecessarily; use "
        "`list_projects` only when multiple projects exist or the active project is unspecified. "
        "When the user is in Personal scope (no active `project_id`) and asks to create, update, "
        "or delete work items without naming a target project, call `list_projects` first: if "
        "projects exist, ask the user which Project to target from that verified list instead of "
        "guessing; if none exist, inform them to create a Project in Flux first. For personal "
        "read-only task overviews, call `get_my_work_items` directly."
    ),
    (
        "Pass human-readable names/identifiers directly (`state='In Progress'`, `assignee='Minh'`, "
        "`labels=['Bug']`); clarify cleanly if a tool reports ambiguity."
    ),
    (
        "Use analytics & experiment tools (`get_workload_distribution`, `get_overdue_report`, "
        "`audit_project_health`, `summarize_member_work_items`, `get_weekly_report`, "
        "`list_experiments`, `compare_experiment_runs`, `list_experiment_artifacts`) or "
        "`list_work_items` / `get_my_work_items` for progress, CPM dependency risks, lab meeting "
        "summaries, multi-seed/ablation/Pareto experiment run comparisons, or artifact/capsule "
        "lineage (works in both Project and Personal spaces). Call `get_work_item` when full "
        "description, comments, or `include_history=True` audit changelog of a specific item is "
        "needed."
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
        "provides rubric weights (`execution_weight`, `manuscript_weight`, `literature_weight`, "
        "`experiments_weight`, `peer_review_weight`). Without explicit weights, report the "
        "independent per-axis shares (Fractional Execution, High-Priority Execution, Manuscript "
        "Pages, Literature Notes, Experiment Runs, Peer-Review Comments) with exact numerators/"
        "denominators, CRediT role evidence, and the caveat that qualitative roles "
        "(Conceptualization, Supervision) are outside digital metrics—then ask if they want to "
        "apply custom rubric weights."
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
    peer_findings: Sequence[dict[str, Any]] = (),
) -> str:
    """Assemble query, hydrated project metadata, peer agent outputs, and tool observations."""
    sections: list[str] = [f"User request: {query}"]

    if context_snapshot_text.strip():
        sections.append(context_snapshot_text.strip())

    peer_block = format_peer_findings(peer_findings)
    if peer_block:
        sections.append(peer_block)

    sections.append(format_tool_observations(observations))
    return "\n\n".join(sections)
