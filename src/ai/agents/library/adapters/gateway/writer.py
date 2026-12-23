"""Library write client: import, collections, organize, notes, trash, merge."""

import asyncio
from collections.abc import Sequence
from typing import Any, Literal, assert_never
from urllib.parse import quote

from ai.agents.library.adapters.gateway.client_base import (
    collection_bulk_detach_route,
    collection_items_route,
    collection_move_items_route,
    collection_route,
    item_route,
    item_state_route,
    library_route,
    note_route,
)
from ai.agents.library.adapters.gateway.contracts import (
    LibraryGatewayError,
    LibraryScope,
)
from ai.agents.library.adapters.gateway.mapping import (
    clean_str_list,
    normalize_read_status,
)
from ai.shared.gateway.transport import BackendTransport


def _normalize_response_payload(response: Any) -> dict[str, Any]:
    return response if isinstance(response, dict) else {"result": response}


class LibraryWriter:
    """`LibraryWritePort` over the Flux Backend Library REST API."""

    def __init__(self, transport: BackendTransport) -> None:
        self._transport = transport

    async def add_paper(
        self,
        scope: LibraryScope,
        *,
        source: Literal["doi", "arxiv", "pmid", "isbn", "url"],
        identifier: str = "",
        url: str | None = None,
        collection_id: str | None = None,
    ) -> dict[str, Any]:
        field_by_source = {
            "doi": "doi",
            "arxiv": "arxivId",
            "pmid": "pmid",
            "isbn": "isbn",
            "url": "url",
        }
        target_field = field_by_source[source]
        target_value = (url if source == "url" and url else identifier or url or "").strip()
        if not target_value:
            raise LibraryGatewayError(
                400, f"add_paper requires a non-empty value for source={source}"
            )

        body: dict[str, Any] = {"source": source, target_field: target_value}
        if collection_id and collection_id.strip():
            body["collectionId"] = collection_id.strip()
        response = await self._transport.request(
            "POST", library_route(scope, "ingestion"), json_body=body
        )
        return _normalize_response_payload(response)

    async def _create_collection(
        self,
        scope: LibraryScope,
        *,
        name: str | None,
        parent_id: str | None,
    ) -> dict[str, Any]:
        if not (name and name.strip()):
            raise LibraryGatewayError(400, "collection name is required for action='create'")
        body: dict[str, Any] = {"name": name.strip()}
        if parent_id and parent_id.strip():
            body["parentId"] = parent_id.strip()
        return _normalize_response_payload(
            await self._transport.request(
                "POST", library_route(scope, "collections"), json_body=body
            )
        )

    async def _rename_collection(
        self,
        scope: LibraryScope,
        *,
        collection_id: str,
        name: str | None,
    ) -> dict[str, Any]:
        if not (name and name.strip()):
            raise LibraryGatewayError(400, "collection name is required for action='rename'")
        return _normalize_response_payload(
            await self._transport.request(
                "PUT",
                collection_route(scope, collection_id),
                json_body={"name": name.strip()},
            )
        )

    async def _mutate_collection_items(
        self,
        scope: LibraryScope,
        *,
        action: Literal["assign", "move", "detach"],
        collection_id: str,
        item_ids: list[str],
        source_collection_id: str | None,
    ) -> dict[str, Any]:
        if not item_ids:
            raise LibraryGatewayError(400, f"item_ids must not be empty for action={action!r}")
        match action:
            case "assign":
                path = collection_items_route(scope, collection_id)
                body: dict[str, Any] = {"itemIds": item_ids}
            case "move":
                path = collection_move_items_route(scope, collection_id)
                body = {"itemIds": item_ids}
                if source_collection_id and source_collection_id.strip():
                    body["sourceCollectionId"] = source_collection_id.strip()
            case "detach":
                path = collection_bulk_detach_route(scope, collection_id)
                body = {"itemIds": item_ids}
            case _:
                assert_never(action)
        return _normalize_response_payload(
            await self._transport.request("POST", path, json_body=body)
        )

    async def manage_collection(
        self,
        scope: LibraryScope,
        *,
        action: Literal["create", "rename", "assign", "move", "detach"],
        collection_id: str | None = None,
        name: str | None = None,
        parent_id: str | None = None,
        item_ids: Sequence[str] = (),
        source_collection_id: str | None = None,
    ) -> dict[str, Any]:
        match action:
            case "create":
                return await self._create_collection(scope, name=name, parent_id=parent_id)
            case "rename":
                if not (collection_id and collection_id.strip()):
                    raise LibraryGatewayError(
                        400, f"collection_id is required for action={action!r}"
                    )
                return await self._rename_collection(scope, collection_id=collection_id, name=name)
            case "assign" | "move" | "detach":
                if not (collection_id and collection_id.strip()):
                    raise LibraryGatewayError(
                        400, f"collection_id is required for action={action!r}"
                    )
                return await self._mutate_collection_items(
                    scope,
                    action=action,
                    collection_id=collection_id,
                    item_ids=clean_str_list(item_ids),
                    source_collection_id=source_collection_id,
                )
            case _:
                assert_never(action)

    async def organize_item(
        self,
        scope: LibraryScope,
        *,
        item_id: str,
        tags: Sequence[str] | None = None,
        read_status: str | None = None,
        is_starred: bool | None = None,
        link_item_ids: Sequence[str] = (),
        unlink_item_id: str | None = None,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        enc_id = quote(item_id.strip(), safe="")
        results: dict[str, Any] = {"item_id": item_id}
        tasks: dict[str, Any] = {}

        if tags is not None:
            patch_body: dict[str, Any] = {"tags": clean_str_list(tags)}
            if expected_version is not None:
                patch_body["expectedVersion"] = expected_version
            tasks["tags_update"] = self._transport.request(
                "PATCH",
                item_route(scope, item_id),
                json_body=patch_body,
            )

        norm_status = normalize_read_status(read_status)
        if norm_status is not None or is_starred is not None:
            state_body: dict[str, Any] = {}
            if norm_status is not None:
                state_body["readStatus"] = norm_status
            if is_starred is not None:
                state_body["isStarred"] = is_starred
            tasks["state_update"] = self._transport.request(
                "PATCH",
                item_state_route(scope, item_id),
                json_body=state_body,
            )

        clean_links = clean_str_list(link_item_ids)
        if clean_links:
            tasks["relations_linked"] = self._transport.request(
                "POST",
                library_route(scope, f"items/{enc_id}/relations"),
                json_body={"targetItemIds": clean_links},
            )

        if unlink_item_id and unlink_item_id.strip():
            enc_target = quote(unlink_item_id.strip(), safe="")
            tasks["relation_unlinked"] = self._transport.request(
                "DELETE",
                library_route(scope, f"items/{enc_id}/relations/{enc_target}"),
            )

        if tasks:
            keys = list(tasks)
            values = await asyncio.gather(*(tasks[k] for k in keys))
            results.update(zip(keys, values, strict=True))

        return results

    async def save_note(
        self,
        scope: LibraryScope,
        *,
        note_id: str | None = None,
        item_id: str | None = None,
        title: str | None = None,
        content_md: str = "",
        tags: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if title is not None and title.strip():
            body["title"] = title.strip()
        if content_md:
            body["contentMd"] = content_md
        if tags is not None:
            body["tags"] = clean_str_list(tags)

        if note_id and note_id.strip():
            raw = await self._transport.request(
                "PATCH",
                note_route(scope, note_id),
                json_body=body,
            )
            return _normalize_response_payload(raw)

        if item_id and item_id.strip():
            body["itemId"] = item_id.strip()
        raw = await self._transport.request("POST", library_route(scope, "notes"), json_body=body)
        return _normalize_response_payload(raw)

    async def trash_items(
        self,
        scope: LibraryScope,
        *,
        item_ids: Sequence[str],
    ) -> dict[str, Any]:
        clean_ids = clean_str_list(item_ids)
        if not clean_ids:
            raise LibraryGatewayError(400, "trash_items requires at least one item_id")
        raw = await self._transport.request(
            "POST",
            library_route(scope, "items/bulk-trash"),
            json_body={"itemIds": clean_ids},
        )
        return raw if isinstance(raw, dict) else {"trashed_ids": clean_ids, "result": raw}

    async def restore_items(
        self,
        scope: LibraryScope,
        *,
        item_ids: Sequence[str],
    ) -> dict[str, Any]:
        clean_ids = clean_str_list(item_ids)
        if not clean_ids:
            raise LibraryGatewayError(400, "restore_items requires at least one item_id")
        raw = await self._transport.request(
            "POST",
            library_route(scope, "items/bulk-restore"),
            json_body={"itemIds": clean_ids},
        )
        return raw if isinstance(raw, dict) else {"restored_ids": clean_ids, "result": raw}

    async def merge_duplicates(
        self,
        scope: LibraryScope,
        *,
        primary_item_id: str,
        duplicate_item_ids: Sequence[str],
    ) -> dict[str, Any]:
        clean_dups = clean_str_list(duplicate_item_ids)
        if not primary_item_id.strip() or not clean_dups:
            raise LibraryGatewayError(
                400,
                "merge_duplicates requires primary_item_id and duplicate_item_ids",
            )
        raw = await self._transport.request(
            "POST",
            library_route(scope, "curation/merge"),
            json_body={
                "primaryItemId": primary_item_id.strip(),
                "duplicateItemIds": clean_dups,
            },
        )
        return _normalize_response_payload(raw)
