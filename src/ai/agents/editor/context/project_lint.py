"""Shared domain services for project-wide citation validation and LaTeX linting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ai.agents.editor.context.citation_audit import audit_citation_gaps
from ai.agents.editor.context.latex_scanner import (
    VERBATIM_ENVS,
    extract_cite_keys,
    mask_environments,
)
from ai.agents.editor.context.structure_audit import StructureAuditor
from ai.agents.editor.gateway.contracts import EditorCitationEntry
from ai.agents.editor.patching.validator import lint_latex_syntax


def build_citation_validation_report(
    entries: Sequence[EditorCitationEntry],
    tex_files: Mapping[str, str],
    *,
    include_unused: bool = True,
) -> dict[str, Any]:
    """Validate BibTeX entries for duplicates, missing metadata, undefined keys, and unused keys."""
    seen_lower: dict[str, str] = {}
    seen_dups: set[str] = set()
    duplicate_keys: list[str] = []
    missing_metadata: list[dict[str, Any]] = []
    known_keys: set[str] = set()

    for entry in entries:
        known_keys.add(entry.key)
        low = entry.key.lower()
        if low in seen_lower:
            if entry.key not in seen_dups:
                seen_dups.add(entry.key)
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

    known_bib = frozenset(known_keys)
    undefined_keys: set[str] = set()
    used_lower: set[str] = set()

    for path, content in tex_files.items():
        if path.lower().endswith(".sty"):
            continue
        clean = "\n".join(
            mask_environments(content, skipped_envs=VERBATIM_ENVS, strip_inline_verb=True)
        )
        for key in extract_cite_keys(clean):
            used_lower.add(key.lower())
        gap = audit_citation_gaps(content, file_path=path, known_bib_keys=known_bib)
        undefined_keys.update(gap.undefined_keys)

    unused_keys = (
        sorted(k for k in known_bib if k.lower() not in used_lower)
        if include_unused and tex_files
        else []
    )
    return {
        "valid": not duplicate_keys and not undefined_keys,
        "totalEntries": len(entries),
        "duplicateKeys": duplicate_keys,
        "missingMetadata": missing_metadata,
        "undefinedKeys": sorted(undefined_keys),
        "unusedKeys": unused_keys,
    }


def lint_tex_files(
    tex_files: Mapping[str, str],
    *,
    root_file_hint: str | None = None,
    known_cite_keys: frozenset[str] = frozenset(),
    known_labels: frozenset[str] = frozenset(),
    fallback_file: str = "main.tex",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run syntax linting, citation gap checks, and multi-file structure auditing on `.tex` files."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    warned_keys: set[str] = set()

    for path, content in tex_files.items():
        if path.lower().endswith(".sty"):
            continue
        f_errs, f_warns = lint_latex_syntax(
            content,
            file_path=path,
            known_cite_keys=known_cite_keys,
            known_labels=known_labels,
        )
        errors.extend(f_errs)
        warnings.extend(f_warns)

    syntax_warn_blob = "\n".join(str(w.get("message", "")) for w in warnings)

    if known_cite_keys:
        for path, content in tex_files.items():
            if path.lower().endswith(".sty"):
                continue
            gap = audit_citation_gaps(content, file_path=path, known_bib_keys=known_cite_keys)
            for ukey in gap.undefined_keys:
                if ukey not in warned_keys and ukey not in syntax_warn_blob:
                    warned_keys.add(ukey)
                    warnings.append(
                        {
                            "file": path,
                            "line": None,
                            "severity": "warning",
                            "message": f"Undefined citation key `\\cite{{{ukey}}}`",
                        }
                    )

    if tex_files:
        auditor = StructureAuditor()
        struct = auditor.audit(
            tex_files,
            root_file_hint=root_file_hint,
        )
        for dup in struct.duplicate_labels:
            warnings.append(
                {
                    "file": root_file_hint or fallback_file,
                    "line": None,
                    "severity": "warning",
                    "message": f"Duplicate label `{dup.label}` at {', '.join(dup.locations)}",
                }
            )
        for uref in struct.undefined_refs:
            if uref.key not in warned_keys and uref.key not in syntax_warn_blob:
                warned_keys.add(uref.key)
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

    return errors, warnings
