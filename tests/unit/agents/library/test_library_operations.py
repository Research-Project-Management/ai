"""Regression unit tests for Library routes, reader relations, annotation opt-in, and caps."""

from __future__ import annotations

from typing import Any, cast

import httpx
import pytest
from langchain_core.runnables import RunnableLambda

from ai.agent_runtime.workflow.plan import ToolAgentConfig
from ai.agents.library.adapters.gateway.client_base import library_route
from ai.agents.library.adapters.gateway.contracts import (
    ItemDetail,
    LibraryGateway,
    LibraryScope,
)
from ai.agents.library.adapters.gateway.http import HttpLibraryGateway
from ai.agents.library.application.service import LibraryApplication
from ai.agents.library.capabilities.tools.organization import (
    OrganizeItemArgs,
    _handle_organize_item,
)
from ai.agents.library.capabilities.tools.read import (
    GetItemArgs,
    SearchItemsArgs,
    _handle_get_item,
    _handle_search_items,
)
from ai.agents.library.capabilities.tools.registry import build_default_tool_registry
from ai.agents.library.workflow.runner import LibraryWorkflowRunner
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.llm.factory import ChatRunnable
from ai.shared.resilience.mutations import MemoryJournal, bind_turn_journal


def test_library_route_uses_canonical_space_id_for_personal_scopes() -> None:
    assert (
        library_route(LibraryScope(space_id="personal-space-1", space_type="personal"), "/items")
        == "/api/v1/spaces/personal-space-1/library/items"
    )
    assert (
        library_route(LibraryScope(space_id="personal-space-1", space_type="personal"), "search")
        == "/api/v1/spaces/personal-space-1/library/search"
    )
    assert (
        library_route(LibraryScope(space_id="personal-space-1", user_id="u-42", space_type="personal"), "notes")
        == "/api/v1/spaces/personal-space-1/library/notes"
    )
    assert (
        library_route(LibraryScope(space_id="proj-9", space_type="project"), "items")
        == "/api/v1/spaces/proj-9/library/items"
    )


@pytest.mark.asyncio
async def test_library_reader_unwraps_related_items_and_target_fields() -> None:
    seen_paths: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append(req.url.path)
        if req.url.path == "/api/v1/spaces/personal-space-1/library/items/item-1":
            return httpx.Response(
                200,
                json={
                    "id": "item-1",
                    "title": "Main Paper",
                    "tags": ["ml"],
                    "attachments": [{"id": "att-1", "mimeType": "application/pdf"}],
                },
            )
        if req.url.path == "/api/v1/spaces/personal-space-1/library/notes":
            return httpx.Response(200, json={"notes": []})
        if req.url.path == "/api/v1/spaces/personal-space-1/library/items/item-1/relations":
            return httpx.Response(
                200,
                json={
                    "relatedItems": [
                        {
                            "id": "rel-row-99",
                            "targetItemId": "item-2",
                            "targetTitle": "Related Transformer Paper",
                            "relationType": "cites",
                        }
                    ],
                    "total": 1,
                },
            )
        if req.url.path == "/api/v1/spaces/personal-space-1/library/attachments/att-1/annotations":
            return httpx.Response(
                200,
                json={"annotations": [{"id": "a1", "type": "highlight", "text": "Key line"}]},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = HttpLibraryGateway(base_url="http://backend.local", http_client=client)
        scope = LibraryScope(space_id="personal-space-1", user_id="u1", space_type="personal")
        with bind_delegation_token("lib-jwt"):
            # Default GetItemArgs has include_annotations=False -> MUST NOT call /annotations
            res_default = await _handle_get_item(gw, scope, GetItemArgs(item_id="item-1"))
            assert res_default.status == "ok"
            assert res_default.data["annotations"] == []
            assert "/api/v1/spaces/personal-space-1/library/attachments/att-1/annotations" not in seen_paths
            assert not any(p.startswith("/api/v1/library/") for p in seen_paths)

            # Opt-in include_annotations=True fetches PDF annotations cleanly
            res_with_ann = await _handle_get_item(
                gw, scope, GetItemArgs(item_id="item-1", include_annotations=True)
            )
            assert len(res_with_ann.data["annotations"]) == 1
            assert "/api/v1/spaces/personal-space-1/library/attachments/att-1/annotations" in seen_paths

            detail = await gw.read.get_item(scope, "item-1")

    assert len(detail.relations) == 1
    assert detail.relations[0].id == "item-2"
    assert detail.relations[0].target_item_id == "item-2"
    assert detail.relations[0].title == "Related Transformer Paper"
    assert detail.relations[0].relation_type == "cites"


@pytest.mark.asyncio
async def test_search_items_allows_limit_up_to_25() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v1/spaces/proj-1/library/items":
            assert req.url.params.get("limit") == "25"
            return httpx.Response(
                200,
                json={
                    "items": [{"id": f"it-{i}", "title": f"Paper {i}"} for i in range(25)],
                    "meta": {"totalCount": 25},
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = HttpLibraryGateway(base_url="http://backend.local", http_client=client)
        with bind_delegation_token("lib-jwt"):
            res = await _handle_search_items(
                gw,
                LibraryScope(space_id="proj-1", space_type="project"),
                SearchItemsArgs(limit=25),
            )
    assert res.status == "ok"
    assert res.data["returned_count"] == 25
    assert len(res.data["items"]) == 25


@pytest.mark.asyncio
async def test_organize_item_merges_existing_tags_and_records_undo() -> None:
    seen_tags: list[list[str] | None] = []

    class _FakeLibGw:
        @property
        def read(self) -> _FakeLibGw:
            return self

        @property
        def write(self) -> _FakeLibGw:
            return self

        async def get_item(
            self,
            scope: LibraryScope,
            item_id: str,
            *,
            include_notes: bool = True,
            include_relations: bool = True,
            include_annotations: bool = True,
        ) -> ItemDetail:
            del scope, include_notes, include_relations, include_annotations
            return ItemDetail(
                id=item_id,
                title="Attention Paper",
                tags=("transformers", "foundations"),
                read_status="unread",
            )

        async def organize_item(
            self,
            scope: LibraryScope,
            *,
            item_id: str,
            tags: Any = None,
            read_status: str | None = None,
            is_starred: bool | None = None,
            link_item_ids: Any = (),
            unlink_item_id: str | None = None,
            expected_version: int | None = None,
        ) -> dict[str, Any]:
            del scope, read_status, is_starred, link_item_ids, unlink_item_id, expected_version
            seen_tags.append(list(tags) if tags is not None else None)
            return {"item_id": item_id, "tags": list(tags or ())}

    journal = MemoryJournal()
    with bind_turn_journal(journal, space_id="proj-1", trace_id="trace-lib-1"):
        res = await _handle_organize_item(
            cast(LibraryGateway, _FakeLibGw()),
            LibraryScope(space_id="proj-1", space_type="project"),
            OrganizeItemArgs(item_id="item-1", tags=["rag", "Transformers"]),
        )

    assert res.status == "ok"
    assert seen_tags == [["transformers", "foundations", "rag"]]
    records = journal.list_mutations("proj-1", "trace-lib-1")
    assert len(records) == 1
    assert records[0].undo_method == "PATCH"
    assert records[0].undo_body == {"tags": ["transformers", "foundations"]}


@pytest.mark.asyncio
async def test_policy_gate_uses_attached_items_for_known_titles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads: list[dict[str, Any]] = []

    def _fake_interrupt(payload: dict[str, Any]) -> dict[str, Any]:
        captured_payloads.append(payload)
        return {"decision": "approve"}

    monkeypatch.setattr("ai.agent_runtime.workflow.gate.interrupt", _fake_interrupt)

    registry = build_default_tool_registry()
    nodes = LibraryWorkflowRunner(
        llm=cast(ChatRunnable, RunnableLambda(lambda _: None)),
        application=LibraryApplication(
            gateway=cast(LibraryGateway, object()), tool_registry=registry
        ),
        agent_config=ToolAgentConfig(hitl_policy="destructive"),
    )
    await nodes.policy_gate(
        {
            "step": 1,
            "observations": [],
            "attached_items": [{"item_id": "att-123", "title": "DeepSeek-R1 Paper"}],
            "pending_calls": [
                {"tool": "trash_items", "args": {"item_ids": ["att-123"]}, "reason": "cleanup"}
            ],
        },
        config={},
    )
    assert len(captured_payloads) == 1
    assert "DeepSeek-R1 Paper" in str(captured_payloads[0])


@pytest.mark.asyncio
async def test_application_rejects_invalid_lifecycle_transition_before_write() -> None:
    class _StateGateway:
        supports_postcondition_verification = True

        @property
        def read(self) -> _StateGateway:
            return self

        @property
        def write(self) -> _StateGateway:
            return self

        async def get_item_state(self, scope: LibraryScope, item_id: str) -> dict[str, Any]:
            del scope, item_id
            return {"state": "persisted"}

        async def restore_items(self, scope: LibraryScope, *, item_ids: Any) -> dict[str, Any]:
            del scope, item_ids
            pytest.fail("invalid restore must not reach the gateway")

    registry = build_default_tool_registry()
    spec = registry.get("restore_items")
    assert spec is not None
    result = await LibraryApplication(
        gateway=cast(LibraryGateway, _StateGateway()), tool_registry=registry
    ).invoke_tool(
        spec,
        {"space_id": "personal-space-1", "user_id": "u-1", "space_type": "personal"},
        spec.args_schema(item_ids=["item-1"]),
    )

    assert result.status == "rejected"
    assert "persisted" in (result.error or "")
