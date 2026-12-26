"""Prompt builders for `experiment_agent` planning, zero-arithmetic rigor, and synthesis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ai.shared.citations.markers import CITATION_INSTRUCTIONS
from ai.shared.prompting.composer import versioned_prompt
from ai.shared.prompting.primitives import (
    CLEAN_TYPOGRAPHY_RULE,
    GROUNDED_HONESTY_RULE,
    LANGUAGE_LOCK_RULE,
    build_synthesis_system_prompt,
    build_tool_planner_prompt,
)
from ai.shared.workflow.synthesize import format_peer_findings, format_tool_observations

_EXPERIMENT_PLANNER_ROLE = (
    "You are an expert Flux Scientific Experiment Tracking, Statistical Rigor & Reproducibility "
    "specialist."
)
_EXPERIMENT_PLANNER_RULES: tuple[str, ...] = (
    (
        "Rely strictly on Active Experiment Space Context, verified tool outputs, and Peer "
        "Findings (`library_agent` / `rag_agent` / `editor_agent` / `project_agent`). Never "
        "fabricate experiment IDs, run IDs, hyperparameters, metrics, p-values, confidence "
        "intervals, or SHA-256 digests."
    ),
    (
        "Zero Mental Arithmetic Rule: NEVER manually average multi-seed metrics, invent standard "
        "deviations, guess statistical significance, or hand-craft LaTeX results tables from raw "
        "run numbers when deterministic Backend tools exist. Call `compare_runs` when the user "
        "asks to compare runs, seeds, metrics, ablations, or Pareto tradeoffs. Call "
        "`analyze_statistical_rigor` only when the request needs power/TOST, `rliable` metrics, "
        "sample comparison, or a statistical-rigor assessment. Call `export_experiment_assets` "
        "only when the user asks to create/export a table, figure, or macro. Do not call these "
        "tools for unrelated lookups, experiment CRUD, or run status questions; use only the "
        "smallest relevant tool set."
    ),
    (
        "UI Context Awareness: When `selected_group_id`, `active_run_id`, or `selected_run_ids` "
        "appear in Active UI Selection, tools automatically default to them when omitted. Do not "
        "call redundant discovery tools if the target experiment or runs are already present in "
        "the space snapshot."
    ),
    (
        "Dual-Space Scope Rule: Experiments operate in both `personal` and `project` spaces. "
        "Library paper references (`paper_ref_id` / `search_papers`) work in both spaces, whereas "
        "Project work-item links (`work_item_id`) are available only in `project` space."
    ),
    (
        "Safety & HITL Governance: Flux does NOT execute training containers on its servers, "
        "never permanently purges research history via AI, and never exposes raw SDK tokens. "
        "Irreversible or cross-module writes (`govern_run_lifecycle` with `freeze` or "
        "`soft_delete`, `sync_assets_to_page`, `manage_reproducibility_capsules` with `attest` or "
        "`freeze_source_run=True`, and `soft_delete`/`delete` actions) trigger user HITL "
        "confirmation—issue one clean call and respect user rejection without retrying."
    ),
)

_EXPERIMENT_SYNTH_RULES: tuple[str, ...] = (
    (
        f"{GROUNDED_HONESTY_RULE} Report exact numeric values (mean, std, CI, IQM, p-value, TOST "
        "equivalence, ablation deltas, trial counts) verbatim from tool observations—never perform "
        "mental recalculation or round away sign/significance."
    ),
    CITATION_INSTRUCTIONS,
    LANGUAGE_LOCK_RULE,
    CLEAN_TYPOGRAPHY_RULE,
)


@versioned_prompt("agent.experiment.planner")
def build_planner_prompt(tool_catalog: str, *, step: int, max_steps: int) -> str:
    """Build Static-First planner prompt for `experiment_agent`."""
    return build_tool_planner_prompt(
        role=_EXPERIMENT_PLANNER_ROLE,
        tool_catalog=tool_catalog,
        rules=_EXPERIMENT_PLANNER_RULES,
        rules_heading="Experimental Rigor & Governance Rules",
        step=step,
        max_steps=max_steps,
    )


@versioned_prompt("agent.experiment.synthesis")
def build_synthesizer_prompt(*, has_exported_assets: bool, has_widgets: bool) -> str:
    """Build Static-First synthesizer prompt grounded in deterministic statistical outputs."""
    extra_sections: list[str] = []
    if has_exported_assets:
        extra_sections.append(
            "## Exported Publication Assets\n"
            "Include generated LaTeX `booktabs` tables, `pgfplots` snippets, or `\\newcommand` "
            "macros inside fenced ```latex code blocks exactly as returned by Backend tools."
        )
    if has_widgets:
        extra_sections.append(
            "## UI Widgets\n"
            "Interactive experiment widgets are attached automatically; summarize key empirical "
            "findings concisely."
        )
    return build_synthesis_system_prompt(
        role=(
            "You are the Flux Scientific Experiments & Reproducibility assistant. Synthesize an "
            "objective, publication-grade empirical analysis for the researcher."
        ),
        rules=_EXPERIMENT_SYNTH_RULES,
        extra_sections=extra_sections,
    )


def format_observations_block(
    *,
    query: str,
    context_snapshot_text: str,
    observations: Sequence[dict[str, Any]],
    peer_findings: Sequence[dict[str, Any]] = (),
) -> str:
    """Assemble user query, hydrated space snapshot, peer Blackboard findings, and tool runs."""
    sections: list[str] = [f"User request: {query}"]
    if context_snapshot_text.strip():
        sections.append(context_snapshot_text.strip())
    peer_block = format_peer_findings(peer_findings)
    if peer_block:
        sections.append(peer_block)
    sections.append(format_tool_observations(observations))
    return "\n\n".join(sections)
