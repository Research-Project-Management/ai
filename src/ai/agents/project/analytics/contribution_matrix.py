"""Deterministic Researcher Contribution Matrix & opt-in MCDA evaluator (ANSI/NISO CRediT & SPACE)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

WEIGHTABLE_AXES: tuple[str, ...] = (
    "execution",
    "manuscript",
    "literature",
    "experiments",
    "peer_review",
)


class ContributionRubricWeights(BaseModel):
    """Explicit, user-supplied MCDA weights (must contain at least one positive weight)."""

    model_config = ConfigDict(frozen=True)

    execution_weight: float = Field(default=0.0, ge=0.0)
    manuscript_weight: float = Field(default=0.0, ge=0.0)
    literature_weight: float = Field(default=0.0, ge=0.0)
    experiments_weight: float = Field(default=0.0, ge=0.0)
    peer_review_weight: float = Field(default=0.0, ge=0.0)

    @property
    def total_raw(self) -> float:
        return (
            self.execution_weight
            + self.manuscript_weight
            + self.literature_weight
            + self.experiments_weight
            + self.peer_review_weight
        )


def _safe_float(val: Any) -> float:
    if isinstance(val, int | float):
        return float(val)
    return 0.0


def _safe_int(val: Any) -> int:
    if isinstance(val, int | float):
        return int(val)
    return 0


def _share_pct(numerator: float, denominator: float) -> float | None:
    if denominator <= 0.0:
        return None
    return round((numerator / denominator) * 100.0, 2)


def _infer_credit_roles(
    *,
    completed: int,
    high_priority_completed: int,
    is_top_high_priority: bool,
    experiment_runs_count: int,
    pages_count: int,
    peer_review_comments_count: int,
    library_notes_count: int,
) -> list[str]:
    roles: list[str] = []
    if completed > 0:
        lead_tag = (
            "Lead"
            if is_top_high_priority and high_priority_completed > 0
            else "Contributing"
        )
        roles.append(f"Investigation & Software ({lead_tag})")
    if high_priority_completed > 0:
        roles.append("Methodology & Validation")
    if experiment_runs_count > 0:
        roles.append("Investigation & Validation (Experiments)")
    if pages_count > 0:
        roles.append("Writing - Original Draft")
    if peer_review_comments_count > 0:
        roles.append("Writing - Review & Editing")
    if library_notes_count > 0:
        roles.append("Data Curation & Literature Synthesis")
    return roles


def evaluate_member_contributions(
    by_member_raw: Sequence[Mapping[str, Any]],
    *,
    weights: ContributionRubricWeights | None = None,
    filter_user_id: str | None = None,
) -> dict[str, Any]:
    """Compute per-axis empirical shares (Fractional Counting, 6-axis CRediT) and optional MCDA."""
    normalized_rows: list[dict[str, Any]] = []
    for raw in by_member_raw:
        uid = str(raw.get("userId") or raw.get("user_id") or "").strip()
        if not uid:
            continue
        completed = _safe_int(raw.get("completed"))
        # Fallback to full count only when legacy payload omits `fractionalCompleted`.
        frac_raw = raw.get("fractionalCompleted")
        fractional = _safe_float(frac_raw) if frac_raw is not None else float(completed)
        normalized_rows.append(
            {
                "user_id": uid,
                "name": str(raw.get("name") or uid).strip(),
                "total_assigned": _safe_int(raw.get("total")),
                "in_progress": _safe_int(raw.get("inProgress") or raw.get("in_progress")),
                "completed": completed,
                "fractional_completed": round(fractional, 2),
                "high_priority_completed": _safe_int(
                    raw.get("highPriorityCompleted") or raw.get("high_priority_completed")
                ),
                "overdue": _safe_int(raw.get("overdue")),
                "pages_count": _safe_int(raw.get("pagesCount") or raw.get("pages_count")),
                "library_notes_count": _safe_int(
                    raw.get("libraryNotesCount") or raw.get("library_notes_count")
                ),
                "library_items_count": _safe_int(
                    raw.get("libraryItemsCount") or raw.get("library_items_count")
                ),
                "experiment_runs_count": _safe_int(
                    raw.get("experimentRunsCount") or raw.get("experiment_runs_count")
                ),
                "peer_review_comments_count": _safe_int(
                    raw.get("peerReviewCommentsCount") or raw.get("peer_review_comments_count")
                ),
            }
        )

    tot_fractional = sum(r["fractional_completed"] for r in normalized_rows)
    tot_high_prio = sum(r["high_priority_completed"] for r in normalized_rows)
    tot_pages = sum(r["pages_count"] for r in normalized_rows)
    tot_notes = sum(r["library_notes_count"] for r in normalized_rows)
    tot_experiment_runs = sum(r["experiment_runs_count"] for r in normalized_rows)
    tot_peer_review = sum(r["peer_review_comments_count"] for r in normalized_rows)
    max_high_prio = max((r["high_priority_completed"] for r in normalized_rows), default=0)

    active_axes = {
        "execution": tot_fractional > 0.0,
        "manuscript": tot_pages > 0,
        "literature": tot_notes > 0,
        "experiments": tot_experiment_runs > 0,
        "peer_review": tot_peer_review > 0,
    }

    eff_weights: dict[str, float] | None = None
    inactive_excluded: list[str] = []
    if weights is not None and weights.total_raw > 0.0:
        raw_map = {
            "execution": weights.execution_weight,
            "manuscript": weights.manuscript_weight,
            "literature": weights.literature_weight,
            "experiments": weights.experiments_weight,
            "peer_review": weights.peer_review_weight,
        }
        inactive_excluded = [
            axis for axis, w in raw_map.items() if w > 0.0 and not active_axes[axis]
        ]
        active_weight_sum = sum(w for axis, w in raw_map.items() if active_axes[axis])
        if active_weight_sum > 0.0:
            eff_weights = {
                axis: (w / active_weight_sum if active_axes[axis] else 0.0)
                for axis, w in raw_map.items()
            }

    members_out: list[dict[str, Any]] = []
    for row in normalized_rows:
        if filter_user_id and row["user_id"] != filter_user_id:
            continue

        exec_share = _share_pct(row["fractional_completed"], tot_fractional)
        hp_share = _share_pct(float(row["high_priority_completed"]), float(tot_high_prio))
        page_share = _share_pct(float(row["pages_count"]), float(tot_pages))
        lit_share = _share_pct(float(row["library_notes_count"]), float(tot_notes))
        exp_share = _share_pct(
            float(row["experiment_runs_count"]), float(tot_experiment_runs)
        )
        rev_share = _share_pct(
            float(row["peer_review_comments_count"]), float(tot_peer_review)
        )

        composite_pct: float | None = None
        formula_trace: str | None = None
        if eff_weights is not None:
            terms: list[str] = []
            acc_score = 0.0
            axis_shares = {
                "execution": exec_share or 0.0,
                "manuscript": page_share or 0.0,
                "literature": lit_share or 0.0,
                "experiments": exp_share or 0.0,
                "peer_review": rev_share or 0.0,
            }
            for axis in WEIGHTABLE_AXES:
                w_eff = eff_weights[axis]
                if w_eff > 0.0:
                    acc_score += w_eff * axis_shares[axis]
                    terms.append(f"{round(w_eff, 4)} * {axis_shares[axis]:.2f}% ({axis})")
            composite_pct = round(acc_score, 2)
            formula_trace = " + ".join(terms) if terms else "0.0%"

        members_out.append(
            {
                **row,
                "axis_shares_pct": {
                    "execution_fractional": exec_share,
                    "high_priority_execution": hp_share,
                    "manuscript_pages": page_share,
                    "literature_notes": lit_share,
                    "experiment_runs": exp_share,
                    "peer_review_comments": rev_share,
                },
                "composite_mcda_pct": composite_pct,
                "formula_trace": formula_trace,
                "credit_taxonomy_evidence": _infer_credit_roles(
                    completed=row["completed"],
                    high_priority_completed=row["high_priority_completed"],
                    is_top_high_priority=(
                        max_high_prio > 0 and row["high_priority_completed"] == max_high_prio
                    ),
                    experiment_runs_count=row["experiment_runs_count"],
                    pages_count=row["pages_count"],
                    peer_review_comments_count=row["peer_review_comments_count"],
                    library_notes_count=row["library_notes_count"],
                ),
            }
        )

    return {
        "mode": "mcda_weighted" if eff_weights is not None else "multi_axis_evidence",
        "project_denominators": {
            "total_fractional_completed_tasks": round(tot_fractional, 2),
            "total_high_priority_completed_tasks": tot_high_prio,
            "total_manuscript_pages": tot_pages,
            "total_literature_notes": tot_notes,
            "total_experiment_runs": tot_experiment_runs,
            "total_peer_review_comments": tot_peer_review,
        },
        "active_axes": active_axes,
        "effective_weights": (
            {k: round(v, 4) for k, v in eff_weights.items()} if eff_weights is not None else None
        ),
        "inactive_axes_excluded": inactive_excluded,
        "scientific_caveat": (
            "Measures digital Flux artifacts only (Fractional Counting & SPACE/CRediT). "
            "Qualitative roles (Conceptualization, Supervision, Funding Acquisition) must be "
            "confirmed by the PI/authors."
        ),
        "members": members_out,
    }
