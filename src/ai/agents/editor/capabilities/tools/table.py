"""Tool synthesizing publication-grade LaTeX booktabs tables from Page VFS or GitHub."""

from __future__ import annotations

import re
from functools import partial
from typing import Any, Self

from pydantic import BaseModel, Field, model_validator

from ai.agents.editor.adapters.github.contracts import GitHubArtifactGateway
from ai.agents.editor.capabilities.context.latex_scanner import strip_latex_comments
from ai.agents.editor.capabilities.patching.contracts import PatchKind
from ai.agents.editor.capabilities.patching.pipeline import build_verified_patch
from ai.agents.editor.capabilities.tools.contracts import (
    EditorToolResult,
    EditorToolRuntime,
    EditorToolSpec,
)
from ai.agents.editor.capabilities.tools.file_ops import resolve_and_cache_file
from ai.agents.editor.capabilities.tools.table_sources import resolve_file_table_payload

_LATEX_SOURCE_EXTS = (".tex", ".bib", ".sty", ".cls")
_SECTION_ANCHOR_RE = re.compile(r"\\(?:sub)*section\*?\{([^}]+)\}", re.IGNORECASE)


class InsertResultsTableArgs(BaseModel):
    """Arguments for exporting CSV/TSV/JSON files into a verified LaTeX table patch."""

    repo: str | None = Field(
        default=None,
        description=(
            "GitHub repository in 'owner/repo' format (e.g. 'deepmind/alpha-exp'). "
            "Omit to use the active page's linked GitHub repository or Page VFS files."
        ),
    )
    file_path: str | None = Field(
        default=None,
        description=(
            "Path to a CSV/TSV/JSON metric file in the GitHub repo or active Page VFS "
            "(e.g. 'eval/results.csv' or 'benchmark.json')."
        ),
    )
    file_paths: list[str] | None = Field(
        default=None,
        description=(
            "Multiple CSV/TSV/JSON metric file paths (e.g. multi-seed runs) to pool and aggregate "
            "Mean ± Std into one LaTeX table."
        ),
    )
    ref: str | None = Field(
        default=None,
        description=(
            "Branch, tag, or 40-character commit SHA. Omit to use the linked repository's "
            "configured branch (or 'main')."
        ),
    )
    caption: str = Field(
        default="Experimental Results",
        description="Scientific caption for the LaTeX table.",
    )
    label: str = Field(
        default="tab:results",
        description="LaTeX label for cross-referencing (e.g. 'tab:eval').",
    )
    target_file: str | None = Field(
        default=None,
        description="Target page file path (defaults to active file or 'main.tex').",
    )
    target_section: str | None = Field(
        default=None,
        description="Optional section title (e.g. 'Experiments', 'Evaluation') to insert after.",
    )
    search_text: str | None = Field(
        default=None,
        description="Exact 2-5 anchor lines to insert around if specified explicitly.",
    )
    precision: int = Field(
        default=2,
        ge=0,
        le=6,
        description="Decimal places for floating point metrics.",
    )

    @model_validator(mode="after")
    def _require_source(self) -> Self:
        has_single = bool((self.file_path or "").strip())
        has_multi = bool([p for p in (self.file_paths or ()) if str(p).strip()])
        if not (has_single or has_multi):
            raise ValueError(
                "Provide `file_path` or `file_paths` to synthesize a LaTeX results table."
            )
        return self


def _find_section_anchor(content: str, section_title: str) -> str | None:
    norm_title = section_title.strip().lower()
    for line in content.splitlines():
        uncommented = strip_latex_comments(line)
        if not uncommented.strip():
            continue
        match = _SECTION_ANCHOR_RE.search(uncommented)
        if match and norm_title in match.group(1).strip().lower():
            return line
    return None


def _choose_anchor(content: str, args: InsertResultsTableArgs) -> tuple[str, PatchKind]:
    """Pick where the table goes: explicit anchor, target section, `\\end{document}`, or EOF."""
    explicit = (args.search_text or "").strip()
    if explicit:
        return explicit, "insert_after"
    if args.target_section:
        section_line = _find_section_anchor(content, args.target_section)
        if section_line:
            return section_line, "insert_after"
    if "\\end{document}" in content:
        return "\\end{document}", "insert_before"
    last_lines = [line for line in content.splitlines() if line.strip()]
    return (last_lines[-1] if last_lines else ""), "insert_after"


def _failure(error: str) -> EditorToolResult:
    return EditorToolResult(tool="insert_results_table", status="error", error=error)


def _collect_requested_paths(args: InsertResultsTableArgs) -> list[str]:
    ordered: dict[str, None] = {}
    if args.file_path and args.file_path.strip():
        ordered[args.file_path.strip().lstrip("/")] = None
    for raw in args.file_paths or ():
        clean = str(raw).strip().lstrip("/")
        if clean:
            ordered[clean] = None
    return list(ordered.keys())


async def handle_insert_results_table(
    runtime: EditorToolRuntime,
    args: InsertResultsTableArgs,
    *,
    artifact_client: GitHubArtifactGateway | None = None,
) -> EditorToolResult:
    """Synthesize a LaTeX booktabs table from Page VFS or GitHub and propose patch."""
    if len(runtime.patches) >= runtime.max_patches:
        return _failure(f"Reached maximum patch proposals ({runtime.max_patches}) for one turn.")

    paths = _collect_requested_paths(args)

    for path in paths:
        if path.lower().endswith(_LATEX_SOURCE_EXTS):
            return _failure(
                f"'{path}' is a LaTeX file, not a data file. "
                "Pass the CSV/JSON/TSV data file path (e.g. 'results.csv') in `file_path` / "
                "`file_paths`, and pass the LaTeX document path in `target_file`."
            )

    resolved, err_msg = await resolve_file_table_payload(
        runtime,
        paths=paths,
        repo=args.repo,
        ref=args.ref,
        caption=args.caption,
        label=args.label,
        precision=args.precision,
        artifact_client=artifact_client,
    )
    if err_msg or resolved is None:
        return _failure(err_msg or "Failed to resolve tabular result data.")

    target_path = (args.target_file or runtime.scope.active_file_path or "main.tex").lstrip("/")
    cached, err = await resolve_and_cache_file(runtime, file_path=target_path)
    if err or cached is None:
        return _failure(err or f"Could not resolve target file '{target_path}'.")

    search_text, kind = _choose_anchor(cached.content, args)
    outcome = build_verified_patch(
        runtime.patches,
        content=cached.content,
        file_id=cached.file_id,
        file_path=cached.file_path,
        kind=kind,
        search_text=search_text,
        replace_text="\n" + resolved.table_latex + "\n",
        title=resolved.title,
        rationale=resolved.rationale,
        known_cite_keys=frozenset(runtime.known_cite_keys),
        known_labels=frozenset(runtime.known_labels),
    )
    if outcome.patch is None:
        return _failure(outcome.error or "Failed to anchor table insertion into page.")

    runtime.patches.append(outcome.patch)

    data: dict[str, Any] = {
        "file_path": cached.file_path,
        "table_latex": resolved.table_latex,
        "warnings": list(outcome.patch.warnings),
        "provenance": {
            "src_id": f"page:{runtime.scope.space_id}#{args.label}",
            "dst_id": resolved.provenance_dst,
            "relation": "derived_from",
        },
        "rows_count": resolved.rows_count,
        "metrics_count": resolved.metrics_count,
        **resolved.extra_data,
    }
    if resolved.artifact is not None:
        data["artifact"] = resolved.artifact
    if len(resolved.artifacts) > 1:
        data["artifacts"] = resolved.artifacts

    return EditorToolResult(
        tool="insert_results_table",
        status="ok",
        patch=outcome.patch,
        data=data,
    )


def build_table_tools(
    *,
    artifact_client: GitHubArtifactGateway | None = None,
) -> tuple[EditorToolSpec, ...]:
    """Assemble non-idempotent patch-proposing results table tools for `editor_agent`."""
    handler = (
        partial(handle_insert_results_table, artifact_client=artifact_client)
        if artifact_client is not None
        else handle_insert_results_table
    )
    return (
        EditorToolSpec(
            name="insert_results_table",
            description=(
                "Fetch single or multi-seed CSV/TSV/JSON benchmark results from a GitHub "
                "repository or Page VFS (`file_path` / `file_paths`), synthesize a publication-"
                "grade LaTeX booktabs table (auto-bolding best values, calculating Mean ± Std), "
                "and propose a patch to insert it into the page."
            ),
            args_schema=InsertResultsTableArgs,
            risk_tier="propose",
            idempotent=False,
            handler=handler,
        ),
    )
