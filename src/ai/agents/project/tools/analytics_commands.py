"""Read-only analytics, workload, overdue, weekly report, CRediT, and health audit commands."""

from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel, Field

from ai.agents.project.analytics.contribution_matrix import (
    ContributionRubricWeights,
    evaluate_member_contributions,
)
from ai.agents.project.analytics.health_audit import audit_project_health
from ai.agents.project.analytics.widget_builder import (
    build_metric_summary_widget,
    build_work_item_overview_widget,
)
from ai.agents.project.gateway.contracts import ProjectGatewayError
from ai.agents.project.tools.contracts import (
    ProjectToolResult,
    ProjectToolRuntime,
    ProjectToolSpec,
)
from ai.agents.project.tools.project_reads import ProjectRefArgs
from ai.agents.project.tools.work_item_reads import project_compact_work_items


class SummarizeMemberArgs(BaseModel):
    member: str = Field(
        ...,
        min_length=1,
        description="Member name, email, or user ID to summarize workload for.",
    )
    project_id: str | None = Field(
        default=None,
        description="Project ID or name (defaults to active project).",
    )


class WeeklyReportArgs(BaseModel):
    project_id: str | None = Field(
        default=None,
        description="Target project ID or name (defaults to active project).",
    )
    days: int = Field(
        default=7,
        ge=1,
        le=90,
        description="Lookback window in days (1-90, defaults to 7).",
    )


class MemberContributionsArgs(BaseModel):
    project_id: str | None = Field(
        default=None,
        description="Target project ID or name (defaults to active project).",
    )
    member: str | None = Field(
        default=None,
        description="Optional member name, email, or user ID to filter the matrix.",
    )
    milestone_id: str | None = Field(
        default=None,
        description="Optional milestone UUID to scope contributions to a specific milestone.",
    )
    execution_weight: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional explicit rubric weight for task execution (ONLY set if user gave weights).",
    )
    manuscript_weight: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional explicit rubric weight for manuscript pages (ONLY set if user gave weights).",
    )
    literature_weight: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional explicit rubric weight for library notes (ONLY set if user gave weights).",
    )
    experiments_weight: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional explicit rubric weight for experiment runs (ONLY set if user gave weights).",
    )
    peer_review_weight: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional explicit rubric weight for peer-review comments (ONLY set if user gave weights).",
    )


async def _fetch_breakdown_safe(
    runtime: ProjectToolRuntime, project_id: str, milestone_id: str | None = None
) -> dict[str, Any]:
    try:
        res = await runtime.gateway.analytics.get_contribution_breakdown(
            project_id, milestone_id=milestone_id
        )
        return res if isinstance(res, dict) else {}
    except (ProjectGatewayError, OSError, TimeoutError):
        # Fail-open when breakdown endpoint is transiently unavailable.
        return {}


async def handle_get_workload_distribution(
    runtime: ProjectToolRuntime, args: ProjectRefArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_project_id(args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="get_workload_distribution", status="error", error=err)
    analytics = await runtime.gateway.analytics.get_project_analytics(pid)
    runtime.add_widget(build_metric_summary_widget(analytics, title="Workload & Project Metrics"))
    return ProjectToolResult(
        tool="get_workload_distribution",
        status="ok",
        data=analytics.model_dump(mode="json"),
    )


async def handle_get_overdue_report(
    runtime: ProjectToolRuntime, args: ProjectRefArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_project_id(args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="get_overdue_report", status="error", error=err)
    items, _ = await runtime.gateway.work_items.list_work_items(
        pid, completed=False, due_date="overdue", limit=200
    )
    overdue = [w for w in items if w.is_overdue and not w.completed]
    if overdue:
        runtime.add_widget(
            build_work_item_overview_widget(
                overdue, title="Overdue Work Items", group_by="priority"
            )
        )
    rows, _ = project_compact_work_items(overdue[:40])
    return ProjectToolResult(
        tool="get_overdue_report",
        status="ok",
        data={
            "project_id": pid,
            "total_overdue": len(overdue),
            "overdue_items": rows,
        },
    )


async def handle_audit_project_health(
    runtime: ProjectToolRuntime, args: ProjectRefArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_project_id(args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="audit_project_health", status="error", error=err)

    (items, _), analytics, milestones, cpm_data = await asyncio.gather(
        runtime.gateway.work_items.list_work_items(pid, limit=200),
        runtime.gateway.analytics.get_project_analytics(pid),
        runtime.fetch_milestones_safe(pid),
        runtime.fetch_cpm_safe(pid),
    )
    report = audit_project_health(
        items,
        analytics,
        project_id=pid,
        cpm=cpm_data,
        milestones=milestones,
    )
    runtime.add_widget(
        build_metric_summary_widget(
            analytics,
            title="Project Health Summary",
            extra_metrics=[
                {
                    "label": "Health Score",
                    "value": f"{report.score}/100",
                    "tone": "good" if report.status == "healthy" else "warn",
                }
            ],
        )
    )
    data = report.model_dump(mode="json")
    data["milestones"] = milestones
    if cpm_data:
        data["cpm"] = cpm_data
    return ProjectToolResult(
        tool="audit_project_health",
        status="ok",
        data=data,
    )


async def handle_summarize_member_work_items(
    runtime: ProjectToolRuntime, args: SummarizeMemberArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_project_id(args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="summarize_member_work_items", status="error", error=err)

    mem_res = await runtime.resolve_member(pid, args.member)
    if not mem_res.ok or mem_res.match is None:
        return ProjectToolResult(
            tool="summarize_member_work_items",
            status="error",
            error=mem_res.error,
        )

    (items, total_from_list), breakdown = await asyncio.gather(
        runtime.gateway.work_items.list_work_items(pid, assignee_id=mem_res.match.id, limit=200),
        _fetch_breakdown_safe(runtime, pid),
    )
    by_member = breakdown.get("byMember")
    exact_row = (
        next(
            (
                m
                for m in by_member
                if isinstance(m, dict) and str(m.get("userId") or "") == mem_res.match.id
            ),
            None,
        )
        if isinstance(by_member, list)
        else None
    )
    total_count = (
        int(exact_row["total"]) if exact_row and "total" in exact_row else total_from_list
    )
    completed = (
        int(exact_row["completed"])
        if exact_row and "completed" in exact_row
        else sum(1 for w in items if w.completed)
    )
    overdue = (
        int(exact_row["overdue"])
        if exact_row and "overdue" in exact_row
        else sum(1 for w in items if w.is_overdue and not w.completed)
    )
    in_progress = (
        int(exact_row["inProgress"])
        if exact_row and "inProgress" in exact_row
        else sum(1 for w in items if w.state_group == "started" and not w.completed)
    )
    rate = completed / total_count if total_count else 0.0
    compact_rows, _ = project_compact_work_items(items[:30])

    return ProjectToolResult(
        tool="summarize_member_work_items",
        status="ok",
        data={
            "member_id": mem_res.match.id,
            "member_name": mem_res.match.label,
            "total_work_items": total_count,
            "completed_work_items": completed,
            "fractional_completed": exact_row.get("fractionalCompleted") if exact_row else None,
            "high_priority_completed": (
                exact_row.get("highPriorityCompleted") if exact_row else None
            ),
            "pages_count": exact_row.get("pagesCount") if exact_row else None,
            "library_notes_count": exact_row.get("libraryNotesCount") if exact_row else None,
            "experiment_runs_count": (
                exact_row.get("experimentRunsCount") if exact_row else None
            ),
            "peer_review_comments_count": (
                exact_row.get("peerReviewCommentsCount") if exact_row else None
            ),
            "in_progress_work_items": in_progress,
            "overdue_work_items": overdue,
            "completion_rate": round(rate, 3),
            "work_items_truncated": total_count > len(items),
            "work_items": compact_rows,
        },
    )


async def handle_get_member_contributions(
    runtime: ProjectToolRuntime, args: MemberContributionsArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_project_id(args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="get_member_contributions", status="error", error=err)

    filter_uid: str | None = None
    if args.member and args.member.strip():
        filter_uid, mem_err = await runtime.resolve_member_id(pid, args.member.strip())
        if mem_err:
            return ProjectToolResult(
                tool="get_member_contributions", status="error", error=mem_err
            )

    breakdown = await runtime.gateway.analytics.get_contribution_breakdown(
        pid, milestone_id=args.milestone_id
    )
    raw_members = breakdown.get("byMember") if isinstance(breakdown, dict) else None
    by_member_list = (
        [m for m in raw_members if isinstance(m, dict)] if isinstance(raw_members, list) else []
    )

    has_explicit_weights = any(
        w is not None
        for w in (
            args.execution_weight,
            args.manuscript_weight,
            args.literature_weight,
            args.experiments_weight,
            args.peer_review_weight,
        )
    )
    rubric = (
        ContributionRubricWeights(
            execution_weight=args.execution_weight or 0.0,
            manuscript_weight=args.manuscript_weight or 0.0,
            literature_weight=args.literature_weight or 0.0,
            experiments_weight=args.experiments_weight or 0.0,
            peer_review_weight=args.peer_review_weight or 0.0,
        )
        if has_explicit_weights
        else None
    )

    evaluated = evaluate_member_contributions(
        by_member_list,
        weights=rubric,
        filter_user_id=filter_uid,
    )
    evaluated["project_id"] = pid
    evaluated["milestone_id"] = args.milestone_id
    return ProjectToolResult(
        tool="get_member_contributions",
        status="ok",
        data=evaluated,
    )


async def handle_get_weekly_report(
    runtime: ProjectToolRuntime, args: WeeklyReportArgs
) -> ProjectToolResult:
    pid, err = await runtime.resolve_project_id(args.project_id)
    if err or not pid:
        return ProjectToolResult(tool="get_weekly_report", status="error", error=err)
    report = await runtime.gateway.analytics.get_weekly_report(pid, days=args.days)
    return ProjectToolResult(
        tool="get_weekly_report",
        status="ok",
        data={"project_id": pid, "days": args.days, **report},
    )


def build_analytics_tools() -> tuple[ProjectToolSpec, ...]:
    """Build KPI analytics, overdue, weekly report, CRediT matrix, and health audit tools."""
    return (
        ProjectToolSpec(
            name="get_workload_distribution",
            description="Get KPI counts, state breakdown, priority distribution & assignee workload.",
            args_schema=ProjectRefArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_get_workload_distribution,
        ),
        ProjectToolSpec(
            name="get_overdue_report",
            description="List all overdue, incomplete work items in a project.",
            args_schema=ProjectRefArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_get_overdue_report,
        ),
        ProjectToolSpec(
            name="audit_project_health",
            description=(
                "Run structural Project Health Audit checking overdue items, unassigned high-priority "
                "risks, workload imbalance, WIP bottlenecks, CPM dependency cycles/violations, and "
                "overdue milestones."
            ),
            args_schema=ProjectRefArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_audit_project_health,
        ),
        ProjectToolSpec(
            name="summarize_member_work_items",
            description="Summarize workload, completion rate, and multi-axis artifacts for one member.",
            args_schema=SummarizeMemberArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_summarize_member_work_items,
        ),
        ProjectToolSpec(
            name="get_member_contributions",
            description=(
                "Evaluate scientific member contribution matrix across 6 CRediT axes (Fractional "
                "Execution, High-Priority Tasks, Manuscript Pages, Literature Notes, Experiment "
                "Runs, Peer-Review Comments) and optional 5-weight MCDA % score ONLY when explicit "
                "rubric weights are supplied."
            ),
            args_schema=MemberContributionsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_get_member_contributions,
        ),
        ProjectToolSpec(
            name="get_weekly_report",
            description=(
                "Generate server-side Markdown lab progress report for a project over the past "
                "`days` (default 7, up to 90 days)."
            ),
            args_schema=WeeklyReportArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_get_weekly_report,
        ),
    )
