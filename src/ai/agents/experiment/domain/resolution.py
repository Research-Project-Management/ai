"""Pure zero-I/O scope resolution, entity matching, URI paths, and snapshot formatting (Ring 0)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from ai.agents.experiment.domain.models import (
    ActiveExperimentsUIContext,
    ExperimentContextSnapshot,
    ExperimentScope,
    ExperimentScopeType,
    ExperimentSummary,
    ProtocolRecord,
    RunSummaryRecord,
    SweepRecord,
)

_MAX_SNAPSHOT_CHARS = 2500


@dataclass(frozen=True, slots=True)
class EntityMatchResult[T]:
    """Outcome of matching a user-supplied ID, code, or name against cached domain entities."""

    match: T | None = None
    ambiguous: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.match is not None and not self.ambiguous


def build_space_resource_path(space_id: str, resource: str, *segments: str) -> str:
    """Build a canonical Backend REST URI path under `/api/v1/spaces/{space_id}/{resource}`."""
    enc_space = quote(space_id.strip() or "personal", safe="")
    enc_res = resource.strip().strip("/")
    base = f"/api/v1/spaces/{enc_space}/{enc_res}"
    if not segments:
        return base
    tail = "/".join(quote(seg.strip(), safe="") for seg in segments if seg and seg.strip())
    return f"{base}/{tail}" if tail else base


def parse_active_ui_context(raw_context: Mapping[str, Any] | None) -> ActiveExperimentsUIContext:
    """Extract sanitized `context['experiments']` attached by the frontend Experiments UI."""
    if not isinstance(raw_context, Mapping):
        return ActiveExperimentsUIContext()
    exp_block = raw_context.get("experiments")
    if not isinstance(exp_block, Mapping):
        return ActiveExperimentsUIContext()
    return ActiveExperimentsUIContext.model_validate(dict(exp_block))


def resolve_effective_space(
    *,
    space_id: str | None,
    project_id: str | None,
    user_id: str | None,
    raw_context: Mapping[str, Any] | None = None,
) -> ExperimentScope:
    """Resolve dual-space targeting (`personal` vs `project`) matching Backend `resolveSpaceAccess`."""
    ctx = raw_context if isinstance(raw_context, Mapping) else {}
    exp_ctx = ctx.get("experiments")
    exp_map = exp_ctx if isinstance(exp_ctx, Mapping) else {}

    clean_user = str(user_id or ctx.get("user_id") or "").strip()
    raw_pid = project_id or ctx.get("project_id")
    clean_pid = str(raw_pid).strip() if isinstance(raw_pid, str) and raw_pid.strip() else None
    clean_space = str(space_id or ctx.get("space_id") or "").strip()

    explicit_scope = str(exp_map.get("scope") or ctx.get("scope_type") or "").strip().lower()
    if explicit_scope == "personal":
        return ExperimentScope(
            space_id=clean_space or "personal",
            effective_space_id="personal",
            scope_type="personal",
            project_id=None,
            user_id=clean_user,
        )

    if clean_pid:
        return ExperimentScope(
            space_id=clean_space or clean_pid,
            effective_space_id=clean_pid,
            scope_type="project",
            project_id=clean_pid,
            user_id=clean_user,
        )

    if (
        not clean_space
        or clean_space.lower() == "personal"
        or (clean_user and clean_space == clean_user)
    ):
        return ExperimentScope(
            space_id=clean_space or "personal",
            effective_space_id="personal",
            scope_type="personal",
            project_id=None,
            user_id=clean_user,
        )

    inferred_type: ExperimentScopeType = (
        "project" if explicit_scope == "project" or clean_space else "personal"
    )
    return ExperimentScope(
        space_id=clean_space,
        effective_space_id=clean_space,
        scope_type=inferred_type,
        project_id=clean_space if inferred_type == "project" else None,
        user_id=clean_user,
    )


def _match_named_items[T](
    query: str,
    items: Sequence[T],
    *,
    entity_label: str,
    get_id: Any,
    get_code: Any,
    get_name: Any,
) -> EntityMatchResult[T]:
    needle = query.strip()
    if not needle:
        return EntityMatchResult(error=f"Empty {entity_label} identifier.")
    low = needle.lower()

    for item in items:
        if str(get_id(item)).strip().lower() == low:
            return EntityMatchResult(match=item)

    code_hits = [item for item in items if str(get_code(item)).strip().lower() == low]
    if len(code_hits) == 1:
        return EntityMatchResult(match=code_hits[0])
    if len(code_hits) > 1:
        opts = ", ".join(f"{get_code(i)} ({get_id(i)})" for i in code_hits[:5])
        return EntityMatchResult(
            ambiguous=True,
            error=f"Multiple {entity_label}s share code '{needle}': {opts}. Specify exact ID.",
        )

    name_hits = [item for item in items if str(get_name(item)).strip().lower() == low]
    if len(name_hits) == 1:
        return EntityMatchResult(match=name_hits[0])
    if len(name_hits) > 1:
        opts = ", ".join(f"'{get_name(i)}' ({get_id(i)})" for i in name_hits[:5])
        return EntityMatchResult(
            ambiguous=True,
            error=f"Multiple {entity_label}s match '{needle}': {opts}. Specify exact ID.",
        )

    sub_hits = [
        item
        for item in items
        if low in str(get_name(item)).strip().lower()
        or (str(get_code(item)).strip() and low in str(get_code(item)).strip().lower())
    ]
    if len(sub_hits) == 1:
        return EntityMatchResult(match=sub_hits[0])
    if len(sub_hits) > 1:
        opts = ", ".join(f"'{get_name(i)}' ({get_id(i)})" for i in sub_hits[:5])
        return EntityMatchResult(
            ambiguous=True,
            error=f"Ambiguous {entity_label} '{needle}' matches: {opts}. Specify exact ID.",
        )

    return EntityMatchResult(error=f"{entity_label.capitalize()} '{needle}' not found in cache.")


def resolve_experiment_ref(
    query: str, experiments: Sequence[ExperimentSummary]
) -> EntityMatchResult[ExperimentSummary]:
    """Match an experiment by UUID, exact code (e.g. `EXP-01`), exact name, or unique substring."""
    return _match_named_items(
        query,
        experiments,
        entity_label="experiment",
        get_id=lambda e: e.id,
        get_code=lambda e: e.code,
        get_name=lambda e: e.name,
    )


def resolve_run_ref(
    query: str, runs: Sequence[RunSummaryRecord]
) -> EntityMatchResult[RunSummaryRecord]:
    """Match an experiment run by UUID, exact name, or unique substring."""
    return _match_named_items(
        query,
        runs,
        entity_label="run",
        get_id=lambda r: r.id,
        get_code=lambda _: "",
        get_name=lambda r: r.name,
    )


def resolve_sweep_ref(
    query: str, sweeps: Sequence[SweepRecord]
) -> EntityMatchResult[SweepRecord]:
    """Match a hyperparameter sweep by UUID or name."""
    return _match_named_items(
        query,
        sweeps,
        entity_label="sweep",
        get_id=lambda s: s.id,
        get_code=lambda _: "",
        get_name=lambda s: s.name,
    )


def resolve_protocol_ref(
    query: str, protocols: Sequence[ProtocolRecord]
) -> EntityMatchResult[ProtocolRecord]:
    """Match an experimental protocol by UUID, exact code (e.g. `PROT-01`), or title."""
    return _match_named_items(
        query,
        protocols,
        entity_label="protocol",
        get_id=lambda p: p.id,
        get_code=lambda p: p.code,
        get_name=lambda p: p.title,
    )


def _format_metrics_inline(metrics: Mapping[str, Any], *, max_items: int = 4) -> str:
    if not metrics:
        return "none"
    parts: list[str] = []
    for idx, (k, v) in enumerate(metrics.items()):
        if idx >= max_items:
            parts.append("...")
            break
        if isinstance(v, float):
            parts.append(f"{k}={v:.4g}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def format_experiment_context_snapshot(snapshot: ExperimentContextSnapshot) -> str:
    """Render a compact, token-bounded Markdown workspace summary for planner and synthesizer."""
    scope = snapshot.scope
    ui = snapshot.ui_context
    lines: list[str] = [
        f"Space: `{scope.effective_space_id}` (mode: `{scope.scope_type}`)",
    ]
    ui_bits: list[str] = []
    if ui.active_view:
        ui_bits.append(f"view=`{ui.active_view}`")
    if ui.selected_group_id:
        ui_bits.append(f"selected_group_id=`{ui.selected_group_id}`")
    if ui.active_run_id:
        ui_bits.append(f"active_run_id=`{ui.active_run_id}`")
    if ui.selected_run_ids:
        joined = ", ".join(f"`{rid}`" for rid in ui.selected_run_ids[:8])
        ui_bits.append(f"selected_run_ids=[{joined}]")
    if ui_bits:
        lines.append("Active UI Selection: " + " | ".join(ui_bits))

    if snapshot.active_experiment is not None:
        exp = snapshot.active_experiment
        code_prefix = f"[{exp.code}] " if exp.code else ""
        lines.append(
            f"Focused Experiment: {code_prefix}**{exp.name}** (`{exp.id}`, "
            f"domain=`{exp.domain}`, conclusion=`{exp.conclusion_status}`)"
        )
        if exp.hypothesis:
            lines.append(f"  Hypothesis: {exp.hypothesis[:220]}")

    if snapshot.active_run is not None:
        run = snapshot.active_run
        flags = [
            flag
            for flag, active in (
                ("baseline", run.is_baseline),
                ("sota", run.is_sota),
                ("frozen", run.is_frozen),
                ("stalled", run.stalled),
            )
            if active
        ]
        flag_txt = f" [{', '.join(flags)}]" if flags else ""
        lines.append(
            f"Focused Run: **{run.name}** (`{run.id}`, status=`{run.status}`, "
            f"seed={run.seed}){flag_txt} — metrics: {_format_metrics_inline(run.summary_metrics)}"
        )

    if snapshot.experiments:
        lines.append(f"Experiments in Space ({len(snapshot.experiments)} total):")
        for exp in snapshot.experiments[:10]:
            code_part = f"{exp.code}: " if exp.code else ""
            lines.append(
                f"- `{exp.id}` | {code_part}{exp.name} "
                f"(`{exp.domain}`, `{exp.conclusion_status}`, runs={exp.run_count})"
            )
    else:
        lines.append("Experiments in Space: none yet.")

    if snapshot.runs:
        lines.append(f"Recent / Selected Runs ({len(snapshot.runs)} cached):")
        for run in snapshot.runs[:8]:
            lines.append(
                f"- `{run.id}` | {run.name} (`{run.status}`, seed={run.seed}) "
                f"[{_format_metrics_inline(run.summary_metrics, max_items=3)}]"
            )

    rendered = "\n".join(lines)
    if len(rendered) <= _MAX_SNAPSHOT_CHARS:
        return rendered
    return rendered[: _MAX_SNAPSHOT_CHARS - 16].rstrip() + "\n...(truncated)"
