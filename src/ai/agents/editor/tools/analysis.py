"""Read-only citation, lint, review comment, and multi-file structure analysis tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ai.agents.editor.context.citation_audit import audit_citation_gaps
from ai.agents.editor.context.latex_scanner import (
    VERBATIM_ENVS,
    extract_cite_keys,
    is_tex_or_sty_path,
    mask_environments,
    normalize_path,
)
from ai.agents.editor.context.preamble import extract_local_symbols
from ai.agents.editor.context.structure_audit import StructureAuditor, audit_page_structure
from ai.agents.editor.gateway.contracts import EditorGatewayError
from ai.agents.editor.patching.validator import lint_latex_syntax
from ai.agents.editor.tools.contracts import (
    EditorToolResult,
    EditorToolRuntime,
    EditorToolSpec,
)
from ai.agents.editor.tools.file_ops import EmptyArgs, resolve_and_cache_file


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


class ListReviewCommentsArgs(BaseModel):
    file_id: str | None = Field(default=None, description="Optional target document UUID.")
    file_path: str | None = Field(
        default=None,
        description="Optional file path (defaults to active file).",
    )
    status: Literal["open", "resolved", "all"] = Field(
        default="open",
        description="Filter review comments by status.",
    )
    include_suggestions: bool = Field(
        default=True,
        description="Also include pending Track Changes suggestions for the file.",
    )


class ScanCitationGapsArgs(BaseModel):
    file_path: str | None = Field(
        default=None,
        description="Target .tex file path to scan (defaults to active file).",
    )
    file_id: str | None = Field(default=None, description="Optional target file UUID.")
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


async def _collect_project_tex_files(
    runtime: EditorToolRuntime,
) -> tuple[dict[str, str], str | None]:
    """Hydrate `.tex`/`.sty` sources across project files and runtime cache."""
    tex_files: dict[str, str] = {}
    root_path: str | None = None

    files = []
    if runtime.scope.page_id.strip():
        try:
            files = await runtime.gateway.list_files(runtime.scope, include_content=True)
        except EditorGatewayError:
            files = []

    fallback_reads = 0
    for f in files:
        clean_path = f.path.strip().replace("\\", "/").lstrip("/") or f.title
        if not is_tex_or_sty_path(clean_path, is_root=f.is_root):
            continue
        if f.is_root:
            root_path = clean_path

        existing = runtime.get_cached_file(file_id=f.id, file_path=clean_path)
        if f.content is not None:
            tex_files[clean_path] = f.content
            if existing is None:
                runtime.put_cached_file(file_id=f.id, file_path=clean_path, content=f.content)
        elif existing is not None:
            tex_files[clean_path] = existing.content
        elif fallback_reads < 15:
            try:
                doc = await runtime.gateway.read_file(runtime.scope, f.id)
            except EditorGatewayError:
                continue
            fallback_reads += 1
            runtime.put_cached_file(file_id=doc.id, file_path=clean_path, content=doc.content)
            tex_files[clean_path] = doc.content

    for entry in runtime.file_cache.values():
        epath = entry.file_path.strip().replace("\\", "/").lstrip("/")
        if epath and is_tex_or_sty_path(epath):
            tex_files[epath] = entry.content

    return tex_files, root_path


async def _ensure_known_cite_keys(runtime: EditorToolRuntime) -> None:
    if runtime.known_cite_keys or not (
        runtime.scope.space_id.strip() or runtime.scope.page_id.strip()
    ):
        return
    try:
        bib_entries = await runtime.gateway.list_citations(runtime.scope, limit=500)
        for bib in bib_entries:
            runtime.known_cite_keys.add(bib.key)
    except EditorGatewayError:
        pass


async def handle_validate_citations(
    runtime: EditorToolRuntime,
    args: EmptyArgs,
) -> EditorToolResult:
    del args
    entries = await runtime.gateway.list_citations(runtime.scope, limit=500)
    seen_lower: dict[str, str] = {}
    duplicate_keys: list[str] = []
    missing_metadata: list[dict[str, Any]] = []

    for entry in entries:
        runtime.known_cite_keys.add(entry.key)
        low = entry.key.lower()
        if low in seen_lower and entry.key not in duplicate_keys:
            duplicate_keys.append(entry.key)
        else:
            seen_lower[low] = entry.key

        missing_fields: list[str] = []
        if not entry.title.strip():
            missing_fields.append("title")
        if not entry.authors.strip():
            missing_fields.append("authors")
        if not entry.year.strip():
            missing_fields.append("year")
        if missing_fields:
            missing_metadata.append({"key": entry.key, "missing": missing_fields})

    tex_files, _ = await _collect_project_tex_files(runtime)
    known_bib = frozenset(runtime.known_cite_keys)
    undefined_keys: set[str] = set()
    used_lower: set[str] = set()

    for path, content in tex_files.items():
        if path.lower().endswith(".sty"):
            continue
        clean = "\n".join(mask_environments(content, skipped_envs=VERBATIM_ENVS, strip_inline_verb=True))
        for k in extract_cite_keys(clean):
            used_lower.add(k.lower())
        gap = audit_citation_gaps(content, file_path=path, known_bib_keys=known_bib)
        undefined_keys.update(gap.undefined_keys)

    unused_keys = (
        sorted(k for k in known_bib if k.lower() not in used_lower) if tex_files else []
    )
    report: dict[str, Any] = {
        "valid": not duplicate_keys and not undefined_keys,
        "totalEntries": len(entries),
        "duplicateKeys": duplicate_keys,
        "missingMetadata": missing_metadata,
        "undefinedKeys": sorted(undefined_keys),
        "unusedKeys": unused_keys,
    }
    return EditorToolResult(tool="validate_citations", status="ok", data=report)


async def handle_lint_latex(
    runtime: EditorToolRuntime,
    args: LintPagesArgs,
) -> EditorToolResult:
    await _ensure_known_cite_keys(runtime)
    target_path = normalize_path(args.file_path or runtime.scope.active_file_path) or "main.tex"
    tex_files: dict[str, str] = {}
    root_path: str | None = None

    if args.whole_project:
        tex_files, root_path = await _collect_project_tex_files(runtime)
    else:
        entry, _ = await resolve_and_cache_file(runtime, file_path=target_path)
        if entry is not None:
            tex_files[entry.file_path] = entry.content
            root_path = entry.file_path
        else:
            tex_files, root_path = await _collect_project_tex_files(runtime)

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    for content in tex_files.values():
        local_labels, _ = extract_local_symbols(content)
        runtime.known_labels.update(local_labels)

    known_bib = frozenset(runtime.known_cite_keys)
    known_lbls = frozenset(runtime.known_labels)

    for path, content in tex_files.items():
        if path.lower().endswith(".sty"):
            continue
        f_errs, f_warns = lint_latex_syntax(
            content,
            file_path=path,
            known_cite_keys=known_bib,
            known_labels=known_lbls,
        )
        errors.extend(f_errs)
        warnings.extend(f_warns)

        if known_bib:
            gap = audit_citation_gaps(content, file_path=path, known_bib_keys=known_bib)
            for ukey in gap.undefined_keys:
                msg = f"Undefined citation key `\\cite{{{ukey}}}`"
                if not any(ukey in str(w.get("message", "")) for w in warnings):
                    warnings.append(
                        {"file": path, "line": None, "severity": "warning", "message": msg}
                    )

    if tex_files:
        auditor = StructureAuditor()
        struct = auditor.audit(
            tex_files,
            root_file_hint=root_path or runtime.scope.active_file_path,
        )
        for dup in struct.duplicate_labels:
            warnings.append(
                {
                    "file": root_path or target_path,
                    "line": None,
                    "severity": "warning",
                    "message": f"Duplicate label `{dup.label}` at {', '.join(dup.locations)}",
                }
            )
        for uref in struct.undefined_refs:
            if not any(uref.key in str(w.get("message", "")) for w in warnings):
                warnings.append(
                    {
                        "file": uref.file_path,
                        "line": uref.line,
                        "severity": "warning",
                        "message": f"Undefined reference `{uref.command}{{{uref.key}}}`",
                    }
                )
        for minc in struct.missing_includes:
            errors.append(
                {
                    "file": minc.file_path,
                    "line": minc.line,
                    "severity": "error",
                    "message": f"Missing included file `{minc.target}`",
                }
            )
        for mpkg in struct.missing_packages:
            warnings.append(
                {
                    "file": mpkg.file_path,
                    "line": mpkg.line,
                    "severity": "warning",
                    "message": f"Missing `\\usepackage{{{mpkg.package}}}` for {mpkg.trigger}",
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

    return EditorToolResult(
        tool="lint_pages",
        status="ok",
        data={
            "errors": errors,
            "warnings": warnings,
            "checkedFiles": sorted(tex_files.keys()),
        },
    )


handle_lint_pages = handle_lint_latex


async def handle_list_review_comments(
    runtime: EditorToolRuntime,
    args: ListReviewCommentsArgs,
) -> EditorToolResult:
    target_id = (args.file_id or "").strip() or None
    target_path = (args.file_path or "").strip().lstrip("/") or None
    if not target_id and target_path:
        cached = runtime.get_cached_file(file_path=target_path)
        if cached and cached.file_id:
            target_id = cached.file_id
        else:
            files = await runtime.gateway.list_files(runtime.scope, include_content=False)
            exact = [
                f for f in files if f.path.lstrip("/") == target_path or f.title == target_path
            ]
            if exact:
                target_id = exact[0].id
    target_id = target_id or runtime.scope.active_file_id or runtime.scope.page_id or None

    status_filter = None if args.status == "all" else args.status
    comments = await runtime.gateway.list_review_comments(
        runtime.scope,
        doc_id=target_id,
        status=status_filter,
    )
    suggestions = (
        await runtime.gateway.list_review_suggestions(
            runtime.scope,
            doc_id=target_id,
            status="pending",
        )
        if args.include_suggestions
        else []
    )
    return EditorToolResult(
        tool="list_review_comments",
        status="ok",
        data={
            "doc_id": target_id,
            "total_comments": len(comments),
            "comments": [c.model_dump() for c in comments],
            "total_pending_suggestions": len(suggestions),
            "suggestions": [s.model_dump() for s in suggestions],
        },
    )


async def handle_scan_citation_gaps(
    runtime: EditorToolRuntime,
    args: ScanCitationGapsArgs,
) -> EditorToolResult:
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

    await _ensure_known_cite_keys(runtime)

    report = audit_citation_gaps(
        entry.content,
        file_path=entry.file_path,
        known_bib_keys=frozenset(runtime.known_cite_keys),
        max_candidates=args.max_candidates,
    )
    return EditorToolResult(
        tool="scan_citation_gaps",
        status="ok",
        data=report.model_dump(mode="json"),
    )


async def handle_audit_page_structure(
    runtime: EditorToolRuntime,
    args: AuditPageStructureArgs,
) -> EditorToolResult:
    tex_files, root_path = await _collect_project_tex_files(runtime)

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
    return EditorToolResult(
        tool="audit_page_structure",
        status="ok",
        data=report.model_dump(mode="json"),
    )


def build_analysis_tools() -> tuple[EditorToolSpec, ...]:
    """Build read-only citation, lint, review comment, and multi-file structure tools."""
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
            name="list_review_comments",
            description=(
                "Inspect collaborator review comment threads and pending Track Changes suggestions "
                "on a page file."
            ),
            args_schema=ListReviewCommentsArgs,
            risk_tier="read",
            idempotent=True,
            handler=handle_list_review_comments,
        ),
        EditorToolSpec(
            name="scan_citation_gaps",
            description=(
                "Citation Reviewer: scan a .tex file for undefined \\cite keys, unused .bib entries, "
                "and claims/benchmarks likely needing citations."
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
