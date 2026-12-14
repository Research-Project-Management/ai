"""Shared domain services for project-wide citation validation and LaTeX linting."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from ai.agents.editor.adapters.gateway.contracts import EditorCitationEntry
from ai.agents.editor.capabilities.context.citation_audit import audit_citation_gaps
from ai.agents.editor.capabilities.context.latex_scanner import (
    VERBATIM_ENVS,
    extract_cite_keys,
    mask_environments,
)
from ai.agents.editor.capabilities.context.structure_audit import StructureAuditor
from ai.agents.editor.capabilities.context.syntax_rules import lint_latex_syntax

_CITE_WARN_PREFIX = "Citation key(s) not verified in project .bib files:"
_REF_WARN_PREFIX = "Reference label(s) not found in known page labels:"
_INLINE_CITE_CMD_RE = re.compile(r"\\(?:[a-zA-Z]*cite[a-zA-Z]*)\*?(?:\[[^\]]*\])*\{([^}]+)\}")
_INLINE_REF_CMD_RE = re.compile(r"\\(?:ref|eqref|pageref|autoref|nameref|cref|Cref)\{([^}]+)\}")


def _extract_syntax_warned_keys(
    warnings: Sequence[Mapping[str, Any]],
) -> tuple[set[str], set[str]]:
    """Extract exact citation keys (lowercased) and reference keys from syntax warnings."""
    cite_keys: set[str] = set()
    ref_keys: set[str] = set()
    for warn in warnings:
        msg = str(warn.get("message") or "").strip()
        if not msg:
            continue
        if msg.startswith(_CITE_WARN_PREFIX):
            suffix = msg[len(_CITE_WARN_PREFIX) :].rstrip(".")
            for tok in suffix.split(","):
                clean = tok.strip()
                if clean:
                    cite_keys.add(clean.lower())
        elif msg.startswith(_REF_WARN_PREFIX):
            suffix = msg[len(_REF_WARN_PREFIX) :].rstrip(".")
            for tok in suffix.split(","):
                clean = tok.strip()
                if clean:
                    ref_keys.add(clean)
        for cm in _INLINE_CITE_CMD_RE.finditer(msg):
            for tok in cm.group(1).split(","):
                clean = tok.strip()
                if clean:
                    cite_keys.add(clean.lower())
        for rm in _INLINE_REF_CMD_RE.finditer(msg):
            for tok in rm.group(1).split(","):
                clean = tok.strip()
                if clean:
                    ref_keys.add(clean)
    return cite_keys, ref_keys


def _parse_first_location(
    locations: Sequence[str],
    default_file: str,
) -> tuple[str, int | None]:
    """Parse `'path/to/file.tex:L42'` from `dup.locations[0]` into `(file, line)`."""
    if not locations:
        return default_file, None
    first = locations[0].strip()
    if ":L" in first:
        file_part, line_part = first.rsplit(":L", 1)
        if file_part.strip() and line_part.isdigit():
            return file_part.strip(), int(line_part)
    return (first or default_file), None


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
        gap = audit_citation_gaps(
            content,
            file_path=path,
            known_bib_keys=known_bib,
            include_unused_bib=False,
        )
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

    warned_cite_keys, warned_ref_keys = _extract_syntax_warned_keys(warnings)

    if known_cite_keys:
        for path, content in tex_files.items():
            if path.lower().endswith(".sty"):
                continue
            gap = audit_citation_gaps(
                content,
                file_path=path,
                known_bib_keys=known_cite_keys,
                include_unused_bib=False,
            )
            for ukey in gap.undefined_keys:
                ukey_low = ukey.lower()
                if ukey_low not in warned_cite_keys:
                    warned_cite_keys.add(ukey_low)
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
        default_dup_file = root_file_hint or fallback_file
        for dup in struct.duplicate_labels:
            dup_file, dup_line = _parse_first_location(dup.locations, default_dup_file)
            warnings.append(
                {
                    "file": dup_file,
                    "line": dup_line,
                    "severity": "warning",
                    "message": f"Duplicate label `{dup.label}` at {', '.join(dup.locations)}",
                }
            )
        for uref in struct.undefined_refs:
            if uref.key not in warned_ref_keys:
                warned_ref_keys.add(uref.key)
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
