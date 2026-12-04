"""Regression unit tests for Library agent reader relations, tag merge/undo, and attached titles."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from langchain_core.runnables import RunnableLambda

from ai.agents.library.gateway.contracts import ItemDetail, LibraryScope
from ai.agents.library.gateway.http import HttpLibraryGateway
from ai.agents.library.tools.organization import OrganizeItemArgs, _handle_organize_item
from ai.agents.library.tools.registry import build_default_tool_registry
from ai.agents.library.workflow.nodes import LibraryWorkflowNodes
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.resilience.mutations import MemoryJournal, bind_turn_journal
from ai.shared.workflow.plan import ToolAgentConfig


@pytest.mark.asyncio
async def test_library_reader_unwraps_related_items_and_target_fields() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v1/library/items/item-1":
            return httpx.Response(
                200,
                json={"id": "item-1", "title": "Main Paper", "tags": ["ml"]},
            )
        if req.url.path == "/api/v1/library/notes":
            return httpx.Response(200, json={"notes": []})
        if req.url.path == "/api/v1/library/items/item-1/relations":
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
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = HttpLibraryGateway(base_url="http://backend.local", http_client=client)
        with bind_delegation_token("lib-jwt"):
            detail = await gw.read.get_item(
                LibraryScope(space_id="u1", user_id="u1", scope_type="personal"),
                "item-1",
            )

    assert len(detail.relations) == 1
    assert detail.relations[0].id == "item-2"
    assert detail.relations[0].target_item_id == "item-2"
    assert detail.relations[0].title == "Related Transformer Paper"
    assert detail.relations[0].relation_type == "cites"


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
            _FakeLibGw(),  # type: ignore[arg-type]
            LibraryScope(space_id="proj-1", scope_type="project"),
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

    monkeypatch.setattr("ai.shared.workflow.gate.interrupt", _fake_interrupt)

    registry = build_default_tool_registry()
    nodes = LibraryWorkflowNodes(
        llm=RunnableLambda(lambda _: None),  # type: ignore[arg-type]
        gateway=None,  # type: ignore[arg-type]
        tool_registry=registry,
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
