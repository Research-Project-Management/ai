"""Bounded multi-paper comparison tool (`compare_items`) for `library_agent`."""

from __future__ import annotations

import asyncio
from typing import Any, Final

from pydantic import BaseModel, Field

from ai.agents.library.adapters.gateway.contracts import (
    ItemDetail,
    LibraryGateway,
    LibraryGatewayError,
    LibraryScope,
)
from ai.agents.library.capabilities.analytics.literature_matrix import (
    build_literature_comparison_matrix,
)
from ai.agents.library.capabilities.tools.contracts import LibraryToolSpec, ToolResult
from ai.shared.contracts.citation import CitationItem

_COMPARE_CONCURRENCY: Final[int] = 6


class CompareItemsArgs(BaseModel):
    item_ids: list[str] = Field(default_factory=list)
    collection_id: str | None = None
    tag: str | None = None
    query: str = ""
    limit: int = Field(default=15, ge=1, le=25)


def _to_citation(item: ItemDetail | dict[str, Any]) -> CitationItem | None:
    if isinstance(item, ItemDetail):
        item_id = item.id.strip()
        title = item.title.strip()
        doi = (item.doi or "").strip()
        raw_url = (item.url or "").strip()
        year = item.year
        venue = item.venue.strip()
    else:
        item_id = str(item.get("id") or "").strip()
        title = str(item.get("title") or "").strip()
        doi = str(item.get("doi") or "").strip()
        raw_url = str(item.get("url") or "").strip()
        year_raw = item.get("year")
        year = year_raw if isinstance(year_raw, int) and not isinstance(year_raw, bool) else None
        venue = str(item.get("venue") or "").strip()

    if not item_id:
        return None
    url = raw_url or (f"https://doi.org/{doi}" if doi else None)
    snippet_parts = [p for p in (str(year) if year else "", venue) if p]
    return CitationItem(
        source_id=item_id,
        title=title,
        url=url,
        snippet=" | ".join(snippet_parts),
    )


async def _handle_compare_items(
    gateway: LibraryGateway,
    scope: LibraryScope,
    args: CompareItemsArgs,
) -> ToolResult:
    explicit_ids = list(
        dict.fromkeys(i.strip() for i in args.item_ids if isinstance(i, str) and i.strip())
    )[: args.limit]
    summaries_by_id: dict[str, dict[str, Any]] = {}

    if explicit_ids:
        target_ids = explicit_ids
    else:
        search_res = await gateway.read.search_items(
            scope,
            query=args.query,
            collection_id=args.collection_id,
            tag=args.tag,
            limit=args.limit,
        )
        raw_items = search_res.get("items") or []
        if isinstance(raw_items, list):
            for entry in raw_items:
                if isinstance(entry, dict):
                    eid = str(entry.get("id") or "").strip()
                    if eid and eid not in summaries_by_id:
                        summaries_by_id[eid] = entry
                        if len(summaries_by_id) >= args.limit:
                            break
        target_ids = list(summaries_by_id.keys())

    if not target_ids:
        empty_matrix = build_literature_comparison_matrix(())
        return ToolResult(tool="compare_items", status="ok", data=empty_matrix, citations=())

    sem = asyncio.Semaphore(_COMPARE_CONCURRENCY)

    async def _hydrate_one(item_id: str) -> ItemDetail | dict[str, Any] | None:
        async with sem:
            try:
                return await gateway.read.get_item(
                    scope,
                    item_id,
                    include_notes=True,
                    include_relations=False,
                    include_annotations=False,
                )
            except LibraryGatewayError as exc:
                # Fall back to search summary or skip stale 404 IDs without aborting batch; surface 401/5xx.
                if exc.status_code == 404:
                    return summaries_by_id.get(item_id)
                raise

    hydrated_raw = await asyncio.gather(*(_hydrate_one(iid) for iid in target_ids))
    hydrated = [item for item in hydrated_raw if item is not None]
    matrix = build_literature_comparison_matrix(hydrated)
    citations = tuple(c for item in hydrated if (c := _to_citation(item)) is not None)
    return ToolResult(
        tool="compare_items",
        status="ok",
        data=matrix,
        citations=citations,
    )


def build_compare_tools() -> tuple[LibraryToolSpec, ...]:
    """Return bounded multi-paper comparison read tools."""
    return (
        LibraryToolSpec(
            name="compare_items",
            description=(
                "Compare/synthesize multiple papers (by item_ids, collection_id, tag, or query) "
                "into a compact M-papers x 7-axes matrix with abstract facets, notes, and corpus denominators."
            ),
            args_schema=CompareItemsArgs,
            risk_tier="read",
            idempotent=True,
            handler=_handle_compare_items,
        ),
    )
