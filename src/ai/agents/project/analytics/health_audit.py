"""Rule pipeline auditing project delivery health."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from ai.agents.project.gateway.contracts import ProjectAnalytics, WorkItemSummary

_OVERDUE_HIGH_SEVERITY_THRESHOLD: Final[int] = 3
_MAX_SUMMARY_TITLES: Final[int] = 5
_MAX_TITLE_PREVIEW_CHARS: Final[int] = 35
_MAX_AFFECTED_IDS: Final[int] = 10
_IMBALANCE_MIN_ASSIGNEES: Final[int] = 2
_IMBALANCE_MIN_ITEMS: Final[int] = 5
_IMBALANCE_MIN_SHARE: Final[float] = 0.6
_DEFAULT_MAX_WIP_RATIO: Final[float] = 0.5
_DEFAULT_MIN_WIP_ITEMS: Final[int] = 8
_SEVERITY_PENALTIES: Final[dict[str, int]] = {"high": 25, "medium": 12, "low": 5}
_DEFAULT_SEVERITY_PENALTY: Final[int] = 5
_MAX_HEALTH_SCORE: Final[int] = 100
_HEALTHY_SCORE_THRESHOLD: Final[int] = 80
_AT_RISK_SCORE_THRESHOLD: Final[int] = 50


class HealthFinding(BaseModel):
    """Single actionable project health risk discovered by a rule."""

    model_config = ConfigDict(frozen=True)

    severity: Literal["high", "medium", "low"]
    category: str
    summary: str
    affected_ids: tuple[str, ...] = ()


class ProjectHealthReport(BaseModel):
    """Structured health report combining KPIs and rule findings."""

    model_config = ConfigDict(frozen=True)

    project_id: str
    score: int
    status: Literal["healthy", "at_risk", "critical"]
    total_items: int
    overdue_count: int
    unassigned_high_priority_count: int
    findings: tuple[HealthFinding, ...] = ()


@dataclass(frozen=True)
class HealthAuditContext:
    """Immutable inputs evaluated by each `ProjectHealthRule`."""

    project_id: str
    items: tuple[WorkItemSummary, ...]
    analytics: ProjectAnalytics | None = None
    overdue_items: tuple[WorkItemSummary, ...] | None = None
    unassigned_high_items: tuple[WorkItemSummary, ...] | None = None
    open_items: tuple[WorkItemSummary, ...] | None = None
    started_items: tuple[WorkItemSummary, ...] | None = None

    @classmethod
    def from_items(
        cls,
        project_id: str,
        items: Sequence[WorkItemSummary],
        analytics: ProjectAnalytics | None = None,
    ) -> HealthAuditContext:
        """Single-pass precomputation of common item buckets reused across rules and report."""
        items_tuple = tuple(items)
        overdue: list[WorkItemSummary] = []
        unassigned_high: list[WorkItemSummary] = []
        open_items: list[WorkItemSummary] = []
        started: list[WorkItemSummary] = []

        for w in items_tuple:
            if not w.completed:
                if w.is_overdue:
                    overdue.append(w)
                if w.priority in {"urgent", "high"} and not w.assignee_id and not w.assignee_ids:
                    unassigned_high.append(w)
                if not w.is_archived:
                    open_items.append(w)
                if w.state_group == "started":
                    started.append(w)

        return cls(
            project_id=project_id,
            items=items_tuple,
            analytics=analytics,
            overdue_items=tuple(overdue),
            unassigned_high_items=tuple(unassigned_high),
            open_items=tuple(open_items),
            started_items=tuple(started),
        )


class ProjectHealthRule(Protocol):
    """Rule contract returning 0 or more `HealthFinding` objects."""

    def evaluate(self, ctx: HealthAuditContext) -> tuple[HealthFinding, ...]: ...


class OverdueWorkItemsRule:
    """Flag open work items whose due date has already passed."""

    def evaluate(self, ctx: HealthAuditContext) -> tuple[HealthFinding, ...]:
        overdue = (
            ctx.overdue_items
            if ctx.overdue_items is not None
            else tuple(w for w in ctx.items if w.is_overdue and not w.completed)
        )
        if not overdue:
            return ()
        sev: Literal["high", "medium", "low"] = (
            "high" if len(overdue) >= _OVERDUE_HIGH_SEVERITY_THRESHOLD else "medium"
        )
        titles = ", ".join(
            w.identifier or w.title[:_MAX_TITLE_PREVIEW_CHARS]
            for w in overdue[:_MAX_SUMMARY_TITLES]
        )
        return (
            HealthFinding(
                severity=sev,
                category="overdue",
                summary=f"{len(overdue)} work item(s) overdue ({titles}).",
                affected_ids=tuple(w.id for w in overdue[:_MAX_AFFECTED_IDS]),
            ),
        )


class UnassignedPriorityRule:
    """Flag urgent or high-priority work items without any assignee."""

    def evaluate(self, ctx: HealthAuditContext) -> tuple[HealthFinding, ...]:
        urgent_unassigned = (
            ctx.unassigned_high_items
            if ctx.unassigned_high_items is not None
            else tuple(
                w
                for w in ctx.items
                if not w.completed
                and w.priority in {"urgent", "high"}
                and not w.assignee_id
                and not w.assignee_ids
            )
        )
        if not urgent_unassigned:
            return ()
        titles = ", ".join(
            w.identifier or w.title[:_MAX_TITLE_PREVIEW_CHARS]
            for w in urgent_unassigned[:_MAX_SUMMARY_TITLES]
        )
        return (
            HealthFinding(
                severity="high",
                category="unassigned_priority",
                summary=f"{len(urgent_unassigned)} urgent/high item(s) have no assignee ({titles}).",
                affected_ids=tuple(w.id for w in urgent_unassigned[:_MAX_AFFECTED_IDS]),
            ),
        )


def _extract_active_assignees(item: WorkItemSummary) -> dict[str, str]:
    """Normalize assignee IDs/names from a work item into `{key: display_label}`."""
    item_assignees: dict[str, str] = {}
    primary_id = (item.assignee_id or "").strip()
    primary_name = item.assignee_name.strip()

    if item.assignee_ids:
        for idx, uid in enumerate(item.assignee_ids):
            clean_uid = uid.strip()
            if not clean_uid:
                continue
            indexed_name = (
                item.assignee_names[idx].strip() if idx < len(item.assignee_names) else ""
            )
            if indexed_name:
                label = indexed_name
            elif clean_uid == primary_id and primary_name:
                label = primary_name
            else:
                label = clean_uid
            item_assignees[clean_uid] = label
        if primary_id and primary_id not in item_assignees:
            item_assignees[primary_id] = primary_name or primary_id
    elif primary_id:
        item_assignees[primary_id] = primary_name or primary_id
    elif item.assignee_names:
        for raw_name in item.assignee_names:
            clean_name = raw_name.strip()
            if clean_name:
                item_assignees[f"name:{clean_name.lower()}"] = clean_name
    elif primary_name:
        item_assignees[f"name:{primary_name.lower()}"] = primary_name

    return item_assignees


class WorkloadImbalanceRule:
    """Flag when one team member holds disproportionate active workload."""

    def evaluate(self, ctx: HealthAuditContext) -> tuple[HealthFinding, ...]:
        active_counts: dict[str, int] = {}
        display_names: dict[str, str] = {}
        open_items = (
            ctx.open_items
            if ctx.open_items is not None
            else tuple(w for w in ctx.items if not w.completed and not w.is_archived)
        )

        for item in open_items:
            for key, label in _extract_active_assignees(item).items():
                active_counts[key] = active_counts.get(key, 0) + 1
                if key not in display_names or display_names[key] == key:
                    display_names[key] = label

        if len(active_counts) < _IMBALANCE_MIN_ASSIGNEES:
            return ()
        top_key, top_count = max(active_counts.items(), key=lambda kv: kv[1])
        top_name = display_names.get(top_key, top_key)
        total_assigned = sum(active_counts.values())
        share = top_count / max(1, total_assigned)
        if top_count >= _IMBALANCE_MIN_ITEMS and share >= _IMBALANCE_MIN_SHARE:
            return (
                HealthFinding(
                    severity="medium",
                    category="workload_imbalance",
                    summary=(
                        f"Workload concentrated on {top_name} "
                        f"({top_count}/{total_assigned} active items, {round(share * 100)}%)."
                    ),
                ),
            )
        return ()


class WipBottleneckRule:
    """Flag excessive concurrent work-in-progress items inflating cycle time."""

    def __init__(
        self,
        *,
        max_wip_ratio: float = _DEFAULT_MAX_WIP_RATIO,
        min_wip_items: int = _DEFAULT_MIN_WIP_ITEMS,
    ) -> None:
        self._max_wip_ratio = max_wip_ratio
        self._min_wip_items = min_wip_items

    def evaluate(self, ctx: HealthAuditContext) -> tuple[HealthFinding, ...]:
        started = (
            ctx.started_items
            if ctx.started_items is not None
            else tuple(w for w in ctx.items if w.state_group == "started" and not w.completed)
        )
        open_items = (
            ctx.open_items
            if ctx.open_items is not None
            else tuple(w for w in ctx.items if not w.completed and not w.is_archived)
        )
        if len(started) >= self._min_wip_items and (
            len(started) / max(1, len(open_items)) >= self._max_wip_ratio
        ):
            return (
                HealthFinding(
                    severity="medium",
                    category="wip_bottleneck",
                    summary=(
                        f"{len(started)} items actively started out of {len(open_items)} open "
                        "(high WIP concentration)."
                    ),
                    affected_ids=tuple(w.id for w in started[:_MAX_AFFECTED_IDS]),
                ),
            )
        return ()


DEFAULT_HEALTH_RULES: tuple[ProjectHealthRule, ...] = (
    OverdueWorkItemsRule(),
    UnassignedPriorityRule(),
    WorkloadImbalanceRule(),
    WipBottleneckRule(),
)


def audit_project_health(
    items: Sequence[WorkItemSummary],
    analytics: ProjectAnalytics | None = None,
    *,
    project_id: str = "",
    rules: Sequence[ProjectHealthRule] = DEFAULT_HEALTH_RULES,
) -> ProjectHealthReport:
    """Evaluate all `ProjectHealthRule` checks and synthesize a normalized health score."""
    ctx = HealthAuditContext.from_items(project_id, items, analytics)
    findings: list[HealthFinding] = []
    for rule in rules:
        findings.extend(rule.evaluate(ctx))

    penalty = sum(_SEVERITY_PENALTIES.get(f.severity, _DEFAULT_SEVERITY_PENALTY) for f in findings)
    score = max(0, _MAX_HEALTH_SCORE - penalty)
    status: Literal["healthy", "at_risk", "critical"] = (
        "healthy"
        if score >= _HEALTHY_SCORE_THRESHOLD
        else ("at_risk" if score >= _AT_RISK_SCORE_THRESHOLD else "critical")
    )

    overdue_count = len(ctx.overdue_items) if ctx.overdue_items is not None else 0
    unassigned_high = len(ctx.unassigned_high_items) if ctx.unassigned_high_items is not None else 0
    total_count = analytics.total_items if analytics and analytics.total_items > 0 else len(items)

    return ProjectHealthReport(
        project_id=project_id,
        score=score,
        status=status,
        total_items=total_count,
        overdue_count=overdue_count,
        unassigned_high_priority_count=unassigned_high,
        findings=tuple(findings),
    )
