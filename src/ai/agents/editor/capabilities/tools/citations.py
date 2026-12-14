"""HITL-gated BibTeX and citation synchronization write tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ai.agents.editor.capabilities.tools.contracts import (
    EditorToolResult,
    EditorToolRuntime,
    EditorToolSpec,
)


class AddBibtexEntriesArgs(BaseModel):
    raw_bibtex: str | None = Field(
        default=None,
        description="Raw BibTeX entry/entries verified from Library or peer search results.",
    )
    entries: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Optional structured citation objects if raw BibTeX was not provided.",
    )
    target_bib_file: str = Field(
        default="references.bib",
        description="Target .bib filename in the project.",
    )


class ResolveCitationArgs(BaseModel):
    identifier: str = Field(
        ...,
        min_length=3,
        description="Verified DOI (e.g. 10.1145/...) or arXiv ID (e.g. 1706.03762).",
    )
    target_bib_file: str = Field(
        default="references.bib",
        description="Target .bib filename to append resolved entry into.",
    )


class SyncLibraryCitationsArgs(BaseModel):
    collection_id: str = Field(..., min_length=1, description="Library collection UUID.")
    target_bib_file: str = Field(
        default="references.bib",
        description="Target .bib filename in the project.",
    )


def _invalidate_bib_cache(runtime: EditorToolRuntime, target_bib_file: str) -> None:
    clean = target_bib_file.strip().lstrip("/")
    if clean:
        runtime.file_cache.pop(clean, None)


def _record_returned_keys(runtime: EditorToolRuntime, payload: Any) -> list[str]:
    added_keys: list[str] = []
    if not isinstance(payload, dict):
        return added_keys

    single_entry = payload.get("entry")
    if isinstance(single_entry, dict):
        k = str(single_entry.get("key") or single_entry.get("citeKey") or "").strip()
        if k:
            runtime.known_cite_keys.add(k)
            added_keys.append(k)

    raw_entries = payload.get("entries")
    if isinstance(raw_entries, list):
        for item in raw_entries:
            if isinstance(item, dict):
                k = str(item.get("key") or item.get("citeKey") or "").strip()
                if k:
                    runtime.known_cite_keys.add(k)
                    added_keys.append(k)

    direct_key = payload.get("key") or payload.get("citeKey")
    if isinstance(direct_key, str) and direct_key.strip():
        runtime.known_cite_keys.add(direct_key.strip())
        added_keys.append(direct_key.strip())

    return list(dict.fromkeys(added_keys))


async def handle_add_bibtex_entries(
    runtime: EditorToolRuntime,
    args: AddBibtexEntriesArgs,
) -> EditorToolResult:
    has_raw = bool(args.raw_bibtex and args.raw_bibtex.strip())
    if not has_raw and not args.entries:
        return EditorToolResult(
            tool="add_bibtex_entries",
            status="error",
            error="Provide non-empty `raw_bibtex` or structured `entries`.",
        )

    res = await runtime.gateway.add_bibtex_entries(
        runtime.scope,
        raw_bibtex=args.raw_bibtex,
        entries=args.entries,
        target_bib_file=args.target_bib_file,
    )
    _invalidate_bib_cache(runtime, args.target_bib_file)
    keys = _record_returned_keys(runtime, res)
    return EditorToolResult(
        tool="add_bibtex_entries",
        status="ok",
        data={"added_keys": keys, "result": res},
    )


async def handle_resolve_citation(
    runtime: EditorToolRuntime,
    args: ResolveCitationArgs,
) -> EditorToolResult:
    res = await runtime.gateway.resolve_citation(
        runtime.scope,
        identifier=args.identifier,
        target_bib_file=args.target_bib_file,
    )
    _invalidate_bib_cache(runtime, args.target_bib_file)
    keys = _record_returned_keys(runtime, res)
    return EditorToolResult(
        tool="resolve_citation",
        status="ok",
        data={"added_keys": keys, "result": res},
    )


async def handle_sync_library_citations(
    runtime: EditorToolRuntime,
    args: SyncLibraryCitationsArgs,
) -> EditorToolResult:
    res = await runtime.gateway.sync_library_citations(
        runtime.scope,
        collection_id=args.collection_id,
        target_bib_file=args.target_bib_file,
    )
    _invalidate_bib_cache(runtime, args.target_bib_file)
    _record_returned_keys(runtime, res)
    return EditorToolResult(tool="sync_library_citations", status="ok", data=res)


def _confirm_add_bibtex(args: dict[str, Any]) -> str:
    target_bib = str(args.get("target_bib_file") or "references.bib")
    return f"Add BibTeX citation entries to `{target_bib}`"


def _confirm_resolve_citation(args: dict[str, Any]) -> str:
    ident = str(args.get("identifier") or "")
    target_bib = str(args.get("target_bib_file") or "references.bib")
    return f"Resolve academic identifier `{ident}` and append BibTeX to `{target_bib}`"


def _confirm_sync_library(args: dict[str, Any]) -> str:
    col_id = str(args.get("collection_id") or "")
    target_bib = str(args.get("target_bib_file") or "references.bib")
    return f"Sync Library collection `{col_id}` into `{target_bib}`"


def build_citation_write_tools() -> tuple[EditorToolSpec, ...]:
    """Build HITL-gated bibliography and citation write tools."""
    return (
        EditorToolSpec(
            name="add_bibtex_entries",
            description=(
                "HITL-gated write: format and append verified BibTeX entries into the project's .bib file."
            ),
            args_schema=AddBibtexEntriesArgs,
            risk_tier="write",
            idempotent=False,
            handler=handle_add_bibtex_entries,
            describe_confirmation=_confirm_add_bibtex,
        ),
        EditorToolSpec(
            name="resolve_citation",
            description=(
                "HITL-gated write: resolve a verified DOI or arXiv ID via Crossref/arXiv and append BibTeX."
            ),
            args_schema=ResolveCitationArgs,
            risk_tier="write",
            idempotent=False,
            handler=handle_resolve_citation,
            describe_confirmation=_confirm_resolve_citation,
        ),
        EditorToolSpec(
            name="sync_library_citations",
            description=(
                "HITL-gated write: sync a Flux Library collection into the project's references .bib file."
            ),
            args_schema=SyncLibraryCitationsArgs,
            risk_tier="write",
            idempotent=False,
            handler=handle_sync_library_citations,
            describe_confirmation=_confirm_sync_library,
        ),
    )
