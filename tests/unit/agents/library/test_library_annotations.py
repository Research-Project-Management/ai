"""Unit tests for Library PDF highlights/annotations enrichment in `get_item`."""

from __future__ import annotations

import httpx
import pytest

from ai.agents.library.adapters.gateway.contracts import (
    LibraryGatewayError,
    LibraryScope,
)
from ai.agents.library.adapters.gateway.reader import LibraryReader
from ai.shared.gateway.transport import BackendTransport


@pytest.mark.asyncio
async def test_library_reader_get_item_fetches_pdf_annotations() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/spaces/personal-space-1/library/items/item-1":
            return httpx.Response(
                200,
                json={
                    "id": "item-1",
                    "title": "Attention Is All You Need",
                    "abstract": "The dominant sequence transduction models...",
                    "attachments": [{"id": "att-pdf-1", "mimeType": "application/pdf"}],
                },
            )
        if request.url.path == "/api/v1/spaces/personal-space-1/library/notes":
            return httpx.Response(200, json={"notes": []})
        if request.url.path == "/api/v1/spaces/personal-space-1/library/items/item-1/relations":
            return httpx.Response(200, json=[])
        if request.url.path == "/api/v1/spaces/personal-space-1/library/attachments/att-pdf-1/annotations":
            return httpx.Response(
                200,
                json={
                    "annotations": [
                        {
                            "id": "ann-1",
                            "type": "highlight",
                            "pageIndex": 2,
                            "text": "Multi-head attention allows the model to jointly attend...",
                            "comment": "Key architecture motivation",
                            "color": "#FDE047",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        transport = BackendTransport(
            base_url="http://backend.local",
            service="Library",
            error_factory=LibraryGatewayError,
            http_client=http,
            token_provider=lambda: "jwt",
        )
        reader = LibraryReader(transport)
        detail = await reader.get_item(
            LibraryScope(space_id="personal-space-1", space_type="personal"), "item-1"
        )
        assert detail.attachment_count == 1
        assert len(detail.annotations) == 1
        assert detail.annotations[0].page_index == 2
        assert "Multi-head attention" in detail.annotations[0].text
        assert detail.annotations[0].comment == "Key architecture motivation"
