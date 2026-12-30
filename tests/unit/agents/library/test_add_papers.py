"""Unit tests for `add_papers` batch ingestion tool in `library_agent`."""

from __future__ import annotations

from typing import Any, cast

from ai.agents.library.adapters.gateway.contracts import (
    LibraryGateway,
    LibraryGatewayError,
    LibraryScope,
)
from ai.agents.library.capabilities.tools.papers import (
    AddPaperArgs,
    AddPapersArgs,
    _handle_add_papers,
)


class _FakeWriteGateway:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def add_paper(
        self,
        scope: LibraryScope,
        *,
        source: str,
        identifier: str | None = None,
        url: str | None = None,
        collection_id: str | None = None,
    ) -> dict[str, Any]:
        del scope
        self.calls.append(
            {
                "source": source,
                "identifier": identifier,
                "url": url,
                "collection_id": collection_id,
            }
        )
        if identifier == "10.9999/bad":
            raise LibraryGatewayError(404, "DOI not found")
        return {"id": f"item-{identifier or url}", "identifier": identifier or url}


class _FakeGateway:
    def __init__(self) -> None:
        self.write = _FakeWriteGateway()


async def test_add_papers_deduplicates_and_isolates_partial_failures() -> None:
    gw = _FakeGateway()
    scope = LibraryScope(space_id="sp-1", space_type="personal")
    args = AddPapersArgs(
        collection_id="col-ref",
        items=[
            AddPaperArgs(source="arxiv", identifier="2401.15884"),
            AddPaperArgs(source="arxiv", identifier="2401.15884"),
            AddPaperArgs(source="doi", identifier="10.9999/bad"),
            AddPaperArgs(source="arxiv", identifier="2310.11511"),
        ],
    )
    res = await _handle_add_papers(cast(LibraryGateway, gw), scope, args)
    assert res.status == "ok"
    assert res.data["total"] == 3
    assert res.data["added_count"] == 2
    assert res.data["failed_count"] == 1
    assert len(gw.write.calls) == 3
    assert all(c["collection_id"] == "col-ref" for c in gw.write.calls)
