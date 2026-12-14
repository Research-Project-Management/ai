"""Paper ingestion tools (`add_paper`, `add_papers`) for `library_agent`."""

from __future__ import annotations

import asyncio
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

from ai.agents.library.adapters.gateway.contracts import (
    LibraryGateway,
    LibraryGatewayError,
    LibraryScope,
)
from ai.agents.library.capabilities.tools.contracts import LibraryToolSpec, ToolResult

_BATCH_CONCURRENCY = 3


class AddPaperArgs(BaseModel):
    source: Literal["doi", "arxiv", "pmid", "isbn", "url"]
    identifier: str = ""
    url: str | None = None
    collection_id: str | None = None

    @model_validator(mode="after")
    def _require_identifier_or_url(self) -> Self:
        if not self.identifier.strip() and not (self.url or "").strip():
            raise ValueError("Either identifier or url must be provided")
        return self


class AddPapersArgs(BaseModel):
    items: list[AddPaperArgs] = Field(..., min_length=1, max_length=10)
    collection_id: str | None = None


def _dedupe_papers(items: list[AddPaperArgs]) -> list[AddPaperArgs]:
    unique: list[AddPaperArgs] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        effective = (item.identifier or item.url or "").strip().lower()
        key = (item.source, effective)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


async def _handle_add_papers(
    gateway: LibraryGateway,
    scope: LibraryScope,
    args: AddPapersArgs,
) -> ToolResult:
    unique_items = _dedupe_papers(args.items)
    sem = asyncio.Semaphore(_BATCH_CONCURRENCY)

    async def _ingest_one(item: AddPaperArgs) -> tuple[bool, dict[str, Any]]:
        async with sem:
            try:
                data = await gateway.write.add_paper(
                    scope,
                    source=item.source,
                    identifier=item.identifier,
                    url=item.url,
                    collection_id=item.collection_id or args.collection_id,
                )
                return True, data
            except LibraryGatewayError as exc:
                # Isolate per-item gateway failures so remaining papers in the batch still succeed.
                return False, {
                    "source": item.source,
                    "identifier": item.identifier or item.url or "",
                    "error": str(exc),
                }
            except (OSError, TimeoutError, ValueError):
                # Isolate transport/validation failures without leaking raw internals.
                return False, {
                    "source": item.source,
                    "identifier": item.identifier or item.url or "",
                    "error": "Ingestion request failed",
                }

    results = await asyncio.gather(*(_ingest_one(item) for item in unique_items))
    added = [payload for ok, payload in results if ok]
    failed = [payload for ok, payload in results if not ok]
    status: Literal["ok", "error"] = "ok" if added or not failed else "error"
    error_summary = (
        f"{len(failed)} of {len(unique_items)} paper(s) failed to ingest" if failed else None
    )
    return ToolResult(
        tool="add_papers",
        status=status,
        error=error_summary,
        data={
            "total": len(unique_items),
            "added_count": len(added),
            "failed_count": len(failed),
            "added": added,
            "failed": failed,
        },
    )


async def _handle_add_paper(
    gateway: LibraryGateway,
    scope: LibraryScope,
    args: AddPaperArgs,
) -> ToolResult:
    data = await gateway.write.add_paper(
        scope,
        source=args.source,
        identifier=args.identifier,
        url=args.url,
        collection_id=args.collection_id,
    )
    return ToolResult(tool="add_paper", status="ok", data=data)


def build_paper_tools() -> tuple[LibraryToolSpec, ...]:
    """Build safe_write paper ingestion tools."""
    return (
        LibraryToolSpec(
            name="add_paper",
            description="Ingest a paper into the Flux Library from a DOI, arXiv ID, PMID, ISBN, or URL (optionally into collection_id).",
            args_schema=AddPaperArgs,
            risk_tier="safe_write",
            idempotent=False,
            handler=_handle_add_paper,
        ),
        LibraryToolSpec(
            name="add_papers",
            description="Batch-ingest 1 to 10 papers into the Flux Library (deduplicated, partial-failure safe, single HITL approval).",
            args_schema=AddPapersArgs,
            risk_tier="safe_write",
            idempotent=False,
            handler=_handle_add_papers,
        ),
    )
