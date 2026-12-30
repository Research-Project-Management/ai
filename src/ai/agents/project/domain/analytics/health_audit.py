"""Rule pipeline auditing project delivery, CPM dependency, and milestone health."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from ai.agents.project.adapters.gateway.contracts import (
    ProjectAnalytics,
    WorkItemSummary,
)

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
_INACTIVE_MILESTONE_STATUSES: Final[frozenset[str]] = frozenset(
    {"completed", "cancelled", "done", "archived"}
)
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_past_utc(raw_date: Any) -> bool:
    if not isinstance(raw_date, str) or not raw_date.strip():
        return False
    raw = raw_date.strip()
    try:
        parsed = (
            datetime.fromisoformat(f"{raw}T23:59:59+00:00")
            if _DATE_ONLY_RE.match(raw)
            else datetime.fromisoformat(raw)
        )
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed < datetime.now(UTC)
    except ValueError:
        # Non-ISO milestone dates cannot be evaluated as overdue.
        return False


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

    space_id: str
    space_type: Literal["personal", "project"]
    score: int
    status: Literal["healthy", "at_risk", "critical"]
    total_items: int
    overdue_count: int
    unassigned_high_priority_count: int
    findings: tuple[HealthFinding, ...] = ()


@dataclass(frozen=True)
class HealthAuditContext:
    """Immutable inputs evaluated by each `ProjectHealthRule`."""

    space_id: str
    space_type: Literal["personal", "project"]
    items: tuple[WorkItemSummary, ...]
    analytics: ProjectAnalytics | None = None
    overdue_items: tuple[WorkItemSummary, ...] | None = None
    unassigned_high_items: tuple[WorkItemSummary, ...] | None = None
    open_items: tuple[WorkItemSummary, ...] | None = None
    started_items: tuple[WorkItemSummary, ...] | None = None
    cpm: Mapping[str, Any] | None = None
    milestones: tuple[Mapping[str, Any], ...] = ()

    @classmethod
    def from_items(
        cls,
        space_id: str,
        space_type: Literal["personal", "project"],
        items: Sequence[WorkItemSummary],
        analytics: ProjectAnalytics | None = None,
        *,
        cpm: Mapping[str, Any] | None = None,
        milestones: Sequence[Mapping[str, Any]] = (),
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
            space_id=space_id,
            space_type=space_type,
            items=items_tuple,
            analytics=analytics,
            overdue_items=tuple(overdue),
            unassigned_high_items=tuple(unassigned_high),
            open_items=tuple(open_items),
            started_items=tuple(started),
            cpm=cpm,
            milestones=tuple(milestones),
        )


class ProjectHealthRule(Protocol):
    """Rule contract returning 0 or more `HealthFinding` objects."""

    def evaluate(self, ctx: HealthAuditContext) -> tuple[HealthFinding, ...]: ...


def _preview_titles(items: Sequence[WorkItemSummary]) -> str:
    return ", ".join(
        w.identifier or w.title[:_MAX_TITLE_PREVIEW_CHARS] for w in items[:_MAX_SUMMARY_TITLES]
    )


class OverdueWorkItemsRule:
    """Flag open work items whose due date has already passed."""

    def evaluate(self, ctx: HealthAuditContext) -> tuple[HealthFinding, ...]:
        overdue = ctx.overdue_items or tuple(
            w for w in ctx.items if w.is_overdue and not w.completed
        )
        if not overdue:
            return ()
        sev: Literal["high", "medium"] = (
            "high" if len(overdue) >= _OVERDUE_HIGH_SEVERITY_THRESHOLD else "medium"
        )
        return (
            HealthFinding(
                severity=sev,
                category="overdue",
                summary=f"{len(overdue)} work item(s) overdue ({_preview_titles(overdue)}).",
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
        msg = f"{len(urgent_unassigned)} urgent/high item(s) have no assignee ({_preview_titles(urgent_unassigned)})."
        return (
            HealthFinding(
                severity="high",
                category="unassigned_priority",
                summary=msg,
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
            idx_name = item.assignee_names[idx].strip() if idx < len(item.assignee_names) else ""
            item_assignees[clean_uid] = idx_name or (
                primary_name if clean_uid == primary_id and primary_name else clean_uid
            )
        if primary_id and primary_id not in item_assignees:
            item_assignees[primary_id] = primary_name or primary_id
    elif primary_id:
        item_assignees[primary_id] = primary_name or primary_id
    elif item.assignee_names:
        for raw_name in item.assignee_names:
            if clean_name := raw_name.strip():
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
        total_assigned = sum(active_counts.values())
        share = top_count / max(1, total_assigned)
        if top_count >= _IMBALANCE_MIN_ITEMS and share >= _IMBALANCE_MIN_SHARE:
            top_name = display_names.get(top_key, top_key)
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
        if len(started) < self._min_wip_items:
            return ()
        if len(started) / max(1, len(open_items)) < self._max_wip_ratio:
            return ()
        msg = f"{len(started)} items actively started out of {len(open_items)} open (high WIP concentration)."
        return (
            HealthFinding(
                severity="medium",
                category="wip_bottleneck",
                summary=msg,
                affected_ids=tuple(w.id for w in started[:_MAX_AFFECTED_IDS]),
            ),
        )


class DependencyCycleRule:
    """Flag circular dependencies discovered by server-side CPM graph analysis."""

    def evaluate(self, ctx: HealthAuditContext) -> tuple[HealthFinding, ...]:
        if not ctx.cpm:
            return ()
        raw_cycles = ctx.cpm.get("cycles")
        cycles = raw_cycles if isinstance(raw_cycles, list) else []
        if not ctx.cpm.get("has_cycles") and not cycles:
            return ()
        affected: list[str] = []
        for entry in cycles:
            for node in entry if isinstance(entry, list) else [entry]:
                nid = str(node.get("id") if isinstance(node, dict) else node).strip()
                if nid and nid not in affected:
                    affected.append(nid)
        msg = f"{max(1, len(cycles))} circular dependency cycle(s) detected in work-item graph."
        return (
            HealthFinding(
                severity="high",
                category="dependency_cycle",
                summary=msg,
                affected_ids=tuple(affected[:_MAX_AFFECTED_IDS]),
            ),
        )


class ScheduleViolationRule:
    """Flag timeline dependency violations reported by CPM analysis."""

    def evaluate(self, ctx: HealthAuditContext) -> tuple[HealthFinding, ...]:
        raw_violations = ctx.cpm.get("violations") if ctx.cpm else None
        if not isinstance(raw_violations, list) or not raw_violations:
            return ()
        affected: list[str] = []
        for v in raw_violations:
            raw_id = (
                v.get("workItemId") or v.get("sourceId") or v.get("targetId") or v.get("id") or ""
                if isinstance(v, dict)
                else v
            )
            if (vid := str(raw_id).strip()) and vid not in affected:
                affected.append(vid)
        sev: Literal["high", "medium"] = (
            "high" if len(raw_violations) >= _OVERDUE_HIGH_SEVERITY_THRESHOLD else "medium"
        )
        return (
            HealthFinding(
                severity=sev,
                category="schedule_violation",
                summary=f"{len(raw_violations)} CPM schedule dependency violation(s) detected.",
                affected_ids=tuple(affected[:_MAX_AFFECTED_IDS]),
            ),
        )


class OverdueMilestoneRule:
    """Flag active milestones whose target/due date has already passed."""

    def evaluate(self, ctx: HealthAuditContext) -> tuple[HealthFinding, ...]:
        overdue_ms: list[tuple[str, str]] = []
        for ms in ctx.milestones:
            if str(ms.get("status") or "").strip().lower() in _INACTIVE_MILESTONE_STATUSES:
                continue
            due = (
                ms.get("due_date")
                or ms.get("target_date")
                or ms.get("dueDate")
                or ms.get("targetDate")
            )
            if _is_past_utc(due):
                mid = str(ms.get("id") or "").strip()
                label = str(ms.get("title") or ms.get("name") or mid or "Milestone").strip()
                overdue_ms.append((mid, label[:_MAX_TITLE_PREVIEW_CHARS]))
        if not overdue_ms:
            return ()
        sev: Literal["high", "medium"] = "high" if len(overdue_ms) >= 2 else "medium"
        names = ", ".join(lbl for _, lbl in overdue_ms[:_MAX_SUMMARY_TITLES])
        return (
            HealthFinding(
                severity=sev,
                category="overdue_milestone",
                summary=f"{len(overdue_ms)} active milestone(s) past due date ({names}).",
                affected_ids=tuple(mid for mid, _ in overdue_ms[:_MAX_AFFECTED_IDS] if mid),
            ),
        )


DEFAULT_HEALTH_RULES: tuple[ProjectHealthRule, ...] = (
    OverdueWorkItemsRule(),
    UnassignedPriorityRule(),
    WorkloadImbalanceRule(),
    WipBottleneckRule(),
    DependencyCycleRule(),
    ScheduleViolationRule(),
    OverdueMilestoneRule(),
)


def audit_project_health(
    items: Sequence[WorkItemSummary],
    analytics: ProjectAnalytics | None = None,
    *,
    space_id: str = "",
    space_type: Literal["personal", "project"],
    cpm: Mapping[str, Any] | None = None,
    milestones: Sequence[Mapping[str, Any]] = (),
    rules: Sequence[ProjectHealthRule] = DEFAULT_HEALTH_RULES,
) -> ProjectHealthReport:
    """Evaluate all `ProjectHealthRule` checks and synthesize a normalized health score."""
    ctx = HealthAuditContext.from_items(
        space_id, space_type, items, analytics, cpm=cpm, milestones=milestones
    )
    findings = tuple(f for rule in rules for f in rule.evaluate(ctx))
    score = max(
        0,
        _MAX_HEALTH_SCORE
        - sum(_SEVERITY_PENALTIES.get(f.severity, _DEFAULT_SEVERITY_PENALTY) for f in findings),
    )
    status: Literal["healthy", "at_risk", "critical"] = (
        "healthy"
        if score >= _HEALTHY_SCORE_THRESHOLD
        else ("at_risk" if score >= _AT_RISK_SCORE_THRESHOLD else "critical")
    )
    return ProjectHealthReport(
        space_id=space_id,
        space_type=space_type,
        score=score,
        status=status,
        total_items=analytics.total_items
        if analytics and analytics.total_items > 0
        else len(items),
        overdue_count=max(
            len(ctx.overdue_items or ()), analytics.overdue_items if analytics else 0
        ),
        unassigned_high_priority_count=len(ctx.unassigned_high_items or ()),
        findings=findings,
    )
