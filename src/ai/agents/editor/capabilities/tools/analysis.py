"""Read-only citation, static LaTeX lint, and multi-file structure analysis tools."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from ai.agents.editor.adapters.gateway.contracts import EditorGatewayError
from ai.agents.editor.capabilities.context.citation_audit import (
    audit_citation_gaps,
    audit_project_citation_gaps,
)
from ai.agents.editor.capabilities.context.latex_scanner import normalize_path
from ai.agents.editor.capabilities.context.preamble import extract_local_symbols
from ai.agents.editor.capabilities.context.project_lint import (
    build_citation_validation_report,
    lint_tex_files,
)
from ai.agents.editor.capabilities.context.structure_audit import audit_page_structure
from ai.agents.editor.capabilities.tools.contracts import (
    EditorToolResult,
    EditorToolRuntime,
    EditorToolSpec,
)
from ai.agents.editor.capabilities.tools.file_ops import EmptyArgs, resolve_and_cache_file
from ai.agents.editor.capabilities.tools.project_sources import (
    collect_project_tex_files,
    ensure_known_cite_keys,
)

logger = logging.getLogger(__name__)


class InspectCitationsArgs(BaseModel):
    query: str = Field(default="", description="Optional author, title, key, or year filter.")
    limit: int = Field(default=30, ge=1, le=100)


class LintPagesArgs(BaseModel):
    file_path: str | None = Field(
        default=None,
        description="Specific cached/open file path to lint; defaults to active file or whole project.",
    )
    whole_project: bool = Field(
        default=False,
        description="Set true to run project-wide LaTeX + cross-file citation/label lint.",
    )


class ScanCitationGapsArgs(BaseModel):
    file_path: str | None = Field(
        default=None,
        description="Target .tex file path to scan (defaults to active file when whole_project=false).",
    )
    file_id: str | None = Field(default=None, description="Optional target file UUID.")
    whole_project: bool = Field(
        default=False,
        description=(
            "Set true to scan all .tex files in the project and identify project-wide unused .bib keys."
        ),
    )
    max_candidates: int = Field(
        default=15,
        ge=1,
        le=30,
        description="Maximum uncited claim candidates to return.",
    )


class AuditPageStructureArgs(BaseModel):
    include_unreferenced_labels: bool = Field(
        default=False,
        description="Set true to also list labels defined in the page without any \\ref.",
    )
    max_issues_per_category: int = Field(
        default=25,
        ge=5,
        le=100,
        description="Maximum issues to return per structural/ref/package category.",
    )


async def handle_inspect_citations(
    runtime: EditorToolRuntime,
    args: InspectCitationsArgs,
) -> EditorToolResult:
    entries = await runtime.gateway.list_citations(
        runtime.scope,
        query=args.query,
        limit=args.limit,
    )
    for entry in entries:
        runtime.known_cite_keys.add(entry.key)
    runtime.bib_fetch_error = None
    return EditorToolResult(
        tool="inspect_citations",
        status="ok",
        data={
            "total": len(entries),
            "entries": [
                {
                    "key": e.key,
                    "entry_type": e.entry_type,
                    "title": e.title,
                    "authors": e.authors,
                    "year": e.year,
                    "file_path": e.file_path,
                }
                for e in entries
            ],
        },
    )


async def handle_validate_citations(
    runtime: EditorToolRuntime,
    args: EmptyArgs,
) -> EditorToolResult:
    del args
    try:
        entries = await runtime.gateway.list_citations(runtime.scope, limit=500)
    except EditorGatewayError as exc:
        logger.warning(
            "validate_citations failed to fetch .bib entries (space=%s, page=%s): %s",
            runtime.scope.space_id,
            runtime.scope.page_id,
            exc,
        )
        err_msg = f"Failed to load project .bib entries ({exc.detail})."
        runtime.bib_fetch_error = err_msg
        return EditorToolResult(
            tool="validate_citations",
            status="error",
            error=err_msg,
            data={"bib_fetch_error": err_msg},
        )
    for entry in entries:
        runtime.known_cite_keys.add(entry.key)
    runtime.bib_fetch_error = None
    tex_files, _, skipped_files = await collect_project_tex_files(runtime)
    report = build_citation_validation_report(entries, tex_files, include_unused=True)
    if skipped_files:
        report["skipped_files"] = skipped_files
    return EditorToolResult(tool="validate_citations", status="ok", data=report)


async def handle_lint_latex(
    runtime: EditorToolRuntime,
    args: LintPagesArgs,
) -> EditorToolResult:
    bib_err = await ensure_known_cite_keys(runtime)
    target_path = normalize_path(args.file_path or runtime.scope.active_file_path) or "main.tex"
    tex_files: dict[str, str] = {}
    root_path: str | None = None
    skipped_files: list[str] = []

    if args.whole_project:
        tex_files, root_path, skipped_files = await collect_project_tex_files(runtime)
    else:
        entry, _ = await resolve_and_cache_file(runtime, file_path=target_path)
        if entry is not None:
            tex_files[entry.file_path] = entry.content
            root_path = entry.file_path
        else:
            tex_files, root_path, skipped_files = await collect_project_tex_files(runtime)

    for content in tex_files.values():
        local_labels, _ = extract_local_symbols(content)
        runtime.known_labels.update(local_labels)

    effective_cite_keys = frozenset() if bib_err else frozenset(runtime.known_cite_keys)
    errors, warnings = lint_tex_files(
        tex_files,
        root_file_hint=root_path or runtime.scope.active_file_path,
        known_cite_keys=effective_cite_keys,
        known_labels=frozenset(runtime.known_labels),
        fallback_file=target_path,
    )
    if bib_err:
        warnings.append(
            {
                "file": target_path,
                "line": None,
                "severity": "warning",
                "message": bib_err,
            }
        )

    for diag in runtime.compile_errors:
        diag_file = normalize_path(diag.file) or target_path
        if not args.whole_project and diag.file and normalize_path(diag.file) != target_path:
            continue
        item = {
            "file": diag_file,
            "line": diag.line,
            "severity": diag.severity,
            "message": diag.message,
        }
        if diag.severity == "warning":
            warnings.append(item)
        else:
            errors.append(item)

    data: dict[str, Any] = {
        "errors": errors,
        "warnings": warnings,
        "checkedFiles": sorted(tex_files.keys()),
    }
    if bib_err:
        data["bib_fetch_error"] = bib_err
    if skipped_files:
        data["skipped_files"] = skipped_files

    return EditorToolResult(tool="lint_pages", status="ok", data=data)


handle_lint_pages = handle_lint_latex


async def handle_scan_citation_gaps(
    runtime: EditorToolRuntime,
    args: ScanCitationGapsArgs,
) -> EditorToolResult:
    skipped_files: list[str] = []
    if args.whole_project:
        tex_files, _, skipped_files = await collect_project_tex_files(runtime)
        if not tex_files:
            return EditorToolResult(
                tool="scan_citation_gaps",
                status="error",
                error="No .tex page files available for citation audit.",
            )
        bib_err = await ensure_known_cite_keys(runtime)
        effective_bib = frozenset() if bib_err else frozenset(runtime.known_cite_keys)
        report = audit_project_citation_gaps(
            tex_files,
            known_bib_keys=effective_bib,
            max_candidates=args.max_candidates,
        )
    else:
        entry, err = await resolve_and_cache_file(
            runtime,
            file_id=args.file_id,
            file_path=args.file_path or runtime.scope.active_file_path,
        )
        if err or entry is None:
            return EditorToolResult(
                tool="scan_citation_gaps",
                status="error",
                error=err or "Could not load file for citation audit.",
            )
        bib_err = await ensure_known_cite_keys(runtime)
        effective_bib = frozenset() if bib_err else frozenset(runtime.known_cite_keys)
        report = audit_citation_gaps(
            entry.content,
            file_path=entry.file_path,
            known_bib_keys=effective_bib,
            max_candidates=args.max_candidates,
            include_unused_bib=False,
        )

    data = report.model_dump(mode="json")
    if bib_err:
        data["bib_fetch_error"] = bib_err
    if skipped_files:
        data["skipped_files"] = skipped_files
    return EditorToolResult(tool="scan_citation_gaps", status="ok", data=data)


async def handle_audit_page_structure(
    runtime: EditorToolRuntime,
    args: AuditPageStructureArgs,
) -> EditorToolResult:
    tex_files, root_path, skipped_files = await collect_project_tex_files(runtime)

    if not tex_files:
        return EditorToolResult(
            tool="audit_page_structure",
            status="error",
            error="No .tex page files available to audit.",
        )

    for content in tex_files.values():
        local_labels, _ = extract_local_symbols(content)
        runtime.known_labels.update(local_labels)

    report = audit_page_structure(
        tex_files,
        root_file_hint=root_path or runtime.scope.active_file_path,
        include_unreferenced_labels=args.include_unreferenced_labels,
        max_issues_per_category=args.max_issues_per_category,
    )
    data = report.model_dump(mode="json")
    if skipped_files:
        data["skipped_files"] = skipped_files
    return EditorToolResult(tool="audit_page_structure", status="ok", data=data)


def build_analysis_tools() -> tuple[EditorToolSpec, ...]:
    """Build read-only citation, static LaTeX lint, and multi-file structure tools."""
    return (
        EditorToolSpec(
            name="inspect_citations",
            description="List or filter BibTeX entries defined in the project's .bib files.",
            args_schema=InspectCitationsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_inspect_citations,
        ),
        EditorToolSpec(
            name="validate_citations",
            description="Check project .bib files for duplicate citation keys or missing metadata.",
            args_schema=EmptyArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_validate_citations,
        ),
        EditorToolSpec(
            name="lint_pages",
            description="Run static LaTeX linter on a cached file or the whole project.",
            args_schema=LintPagesArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_lint_pages,
        ),
        EditorToolSpec(
            name="scan_citation_gaps",
            description=(
                "Citation Reviewer: scan a .tex file (or `whole_project=true`) for undefined "
                "\\cite keys, unused .bib entries, and claims/benchmarks likely needing citations."
            ),
            args_schema=ScanCitationGapsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_scan_citation_gaps,
        ),
        EditorToolSpec(
            name="audit_page_structure",
            description=(
                "Structure Auditor: analyze multi-file outline balance, reading order, word counts, "
                "duplicate/undefined \\label & \\ref links, \\input graph, orphan .tex files, and "
                "missing packages."
            ),
            args_schema=AuditPageStructureArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_audit_page_structure,
        ),
    )
