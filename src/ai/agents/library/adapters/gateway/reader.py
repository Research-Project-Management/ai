"""Library read client: search, overview, item detail, health audit, citations."""

import asyncio
from collections.abc import Sequence
from typing import Any, Final, Literal
from urllib.parse import quote

from ai.agents.library.adapters.gateway.client_base import library_route
from ai.agents.library.adapters.gateway.contracts import (
    AnnotationSummary,
    ItemDetail,
    LibraryGatewayError,
    LibraryOverview,
    LibraryScope,
    TagSummary,
)
from ai.agents.library.adapters.gateway.mapping import (
    clean_str_list,
    normalize_read_status,
    project_annotations,
    project_collections,
    project_notes,
    project_relations,
    project_summary,
)
from ai.shared.gateway.transport import BackendTransport

_EXPORT_FORMATS: Final[frozenset[str]] = frozenset(
    {"bibtex", "ris", "csl-json", "csl_json", "csv", "markdown"}
)
_MAX_OVERVIEW_TAGS: Final[int] = 50
_MAX_ABSTRACT_CHARS: Final[int] = 1500
_MAX_AUDIT_ENTRIES: Final[int] = 20
_MAX_CITE_BATCH_IDS: Final[int] = 100
_MAX_ANNOTATION_ATTACHMENTS: Final[int] = 2
_MAX_EXPORT_CHARS: Final[int] = 32_000


class LibraryReader:
    """`LibraryReadPort` over the Flux Backend Library REST API."""

    def __init__(self, transport: BackendTransport, *, max_items_per_call: int = 25) -> None:
        self._transport = transport
        self._max_items_per_call = max_items_per_call

    async def search_items(
        self,
        scope: LibraryScope,
        *,
        query: str = "",
        year_from: int | None = None,
        year_to: int | None = None,
        item_type: str | None = None,
        collection_id: str | None = None,
        tag: str | None = None,
        read_status: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        capped = max(1, min(limit, self._max_items_per_call))
        clean_query = query.strip()
        params: dict[str, Any] = {
            "fromYear": year_from,
            "toYear": year_to,
            "itemType": item_type,
            "collectionId": collection_id,
            "tag": tag,
            "readStatus": normalize_read_status(read_status),
            "limit": capped,
        }
        if clean_query:
            params["q"] = clean_query
            raw = await self._transport.request(
                "GET", library_route(scope, "search"), params=params
            )
        else:
            raw = await self._transport.request("GET", library_route(scope, "items"), params=params)

        raw_items = raw.get("items", []) if isinstance(raw, dict) else raw
        items = [
            project_summary(item).model_dump(mode="json")
            for item in (raw_items if isinstance(raw_items, list) else [])[:capped]
            if isinstance(item, dict)
        ]
        meta = raw.get("meta") or raw.get("pagination") or {} if isinstance(raw, dict) else {}
        return {
            "items": items,
            "returned_count": len(items),
            "total_count": meta.get("totalCount", len(items))
            if isinstance(meta, dict)
            else len(items),
        }

    async def get_overview(self, scope: LibraryScope) -> LibraryOverview:
        counts_raw, tree_raw, tags_raw = await asyncio.gather(
            self._transport.request("GET", library_route(scope, "items/counts")),
            self._transport.request("GET", library_route(scope, "collections/tree")),
            self._transport.request("GET", library_route(scope, "tags")),
        )
        counts = counts_raw if isinstance(counts_raw, dict) else {}
        tree_list = (
            tree_raw.get("tree") or tree_raw.get("collections") or []
            if isinstance(tree_raw, dict)
            else tree_raw
        )
        raw_tags = tags_raw.get("tags", []) if isinstance(tags_raw, dict) else tags_raw
        tags: list[TagSummary] = []
        if isinstance(raw_tags, list):
            for entry in raw_tags[:_MAX_OVERVIEW_TAGS]:
                if isinstance(entry, dict) and str(entry.get("name") or "").strip():
                    tags.append(
                        TagSummary(
                            id=str(entry.get("id") or ""),
                            name=str(entry.get("name") or "").strip(),
                            count=int(entry.get("itemCount") or entry.get("count") or 0),
                        )
                    )
        return LibraryOverview(
            counts=counts,
            collections=project_collections(tree_list),
            tags=tuple(tags),
        )

    async def _safe_get(
        self,
        scope: LibraryScope,
        suffix: str,
        params: dict[str, Any] | None = None,
    ) -> Any:
        try:
            return await self._transport.request("GET", library_route(scope, suffix), params=params)
        except LibraryGatewayError as exc:
            # Only treat 404 as absent for optional auxiliary sub-resources; surface auth/5xx/network errors.
            if exc.status_code == 404:
                return None
            raise

    async def _fetch_annotations(
        self,
        scope: LibraryScope,
        attachments: Any,
    ) -> tuple[AnnotationSummary, ...]:
        if not isinstance(attachments, list):
            return ()
        att_ids = [
            str(att.get("id") or "").strip()
            for att in attachments
            if isinstance(att, dict) and str(att.get("id") or "").strip()
        ][:_MAX_ANNOTATION_ATTACHMENTS]
        if not att_ids:
            return ()
        ann_batches = await asyncio.gather(
            *(
                self._safe_get(scope, f"attachments/{quote(aid, safe='')}/annotations")
                for aid in att_ids
            )
        )
        return project_annotations(ann_batches)

    async def get_item(
        self,
        scope: LibraryScope,
        item_id: str,
        *,
        include_notes: bool = True,
        include_relations: bool = True,
        include_annotations: bool = True,
    ) -> ItemDetail:
        enc_id = quote(item_id.strip(), safe="")
        item_raw = await self._transport.request("GET", library_route(scope, f"items/{enc_id}"))
        if not isinstance(item_raw, dict):
            raise LibraryGatewayError(502, "Unexpected item response format from Backend")

        summary = project_summary(item_raw)
        attachments = item_raw.get("attachments")
        aux_tasks: dict[str, Any] = {}
        if include_notes:
            aux_tasks["notes"] = self._safe_get(scope, "notes", {"itemId": item_id})
        if include_relations:
            aux_tasks["relations"] = self._safe_get(scope, f"items/{enc_id}/relations")
        if include_annotations:
            aux_tasks["annotations"] = self._fetch_annotations(scope, attachments)

        aux_results: dict[str, Any] = {}
        if aux_tasks:
            keys = list(aux_tasks)
            values = await asyncio.gather(*(aux_tasks[k] for k in keys))
            aux_results = dict(zip(keys, values, strict=True))

        notes = project_notes(aux_results["notes"]) if include_notes else ()
        relations = project_relations(aux_results["relations"]) if include_relations else ()
        annotations = aux_results["annotations"] if include_annotations else ()

        abstract = str(item_raw.get("abstract") or item_raw.get("abstractNote") or "").strip()[
            :_MAX_ABSTRACT_CHARS
        ]
        attachment_count = (
            len(attachments)
            if isinstance(attachments, list)
            else int(item_raw.get("attachmentCount") or 0)
        )
        return ItemDetail(
            **summary.model_dump(),
            abstract=abstract,
            citation_key=str(item_raw.get("citationKey") or item_raw.get("citeKey") or ""),
            notes=notes,
            relations=relations,
            annotations=annotations,
            attachment_count=attachment_count,
        )

    async def get_item_state(self, scope: LibraryScope, item_id: str) -> dict[str, Any]:
        """Read the user-scoped state used to verify organization mutations."""
        enc_id = quote(item_id.strip(), safe="")
        raw = await self._transport.request(
            "GET", library_route(scope, f"items/{enc_id}/state")
        )
        return raw if isinstance(raw, dict) else {}

    async def audit_health(
        self,
        scope: LibraryScope,
        *,
        check: Literal["all", "duplicates", "quality", "retractions"] = "all",
    ) -> dict[str, Any]:
        tasks: dict[str, Any] = {}
        if check in ("all", "duplicates"):
            tasks["duplicates"] = self._transport.request(
                "GET", library_route(scope, "curation/duplicates")
            )
        if check in ("all", "quality"):
            tasks["quality"] = self._transport.request(
                "GET", library_route(scope, "curation/quality")
            )
        if check in ("all", "retractions"):
            tasks["retractions"] = self._transport.request(
                "GET", library_route(scope, "retraction/items")
            )

        keys = list(tasks.keys())
        values = await asyncio.gather(*(tasks[k] for k in keys))
        report: dict[str, Any] = {}
        for key, val in zip(keys, values, strict=True):
            if isinstance(val, list):
                report[key] = val[:_MAX_AUDIT_ENTRIES]
            elif isinstance(val, dict):
                compact: dict[str, Any] = {}
                for sub_k, sub_v in val.items():
                    compact[sub_k] = (
                        sub_v[:_MAX_AUDIT_ENTRIES] if isinstance(sub_v, list) else sub_v
                    )
                report[key] = compact
            else:
                report[key] = val
        return report

    async def cite_items(
        self,
        scope: LibraryScope,
        *,
        item_ids: Sequence[str] = (),
        style: str = "apa-7th",
        export_format: str | None = None,
    ) -> dict[str, Any]:
        fmt = (export_format or "").strip().lower()
        clean_ids = clean_str_list(item_ids)[:_MAX_CITE_BATCH_IDS]

        if fmt:
            if fmt not in _EXPORT_FORMATS:
                raise LibraryGatewayError(400, f"Unsupported export format: {export_format}")
            if clean_ids:
                raw = await self._transport.request(
                    "POST",
                    library_route(scope, "exports"),
                    json_body={"format": fmt, "itemIds": clean_ids},
                )
            else:
                raw = await self._transport.request(
                    "GET",
                    library_route(scope, "exports"),
                    params={"format": fmt},
                )
            if isinstance(raw, dict):
                raw_content = str(raw.get("content") or raw.get("bibtex") or raw.get("text") or "")
                truncated = len(raw_content) > _MAX_EXPORT_CHARS
                return {
                    "format": fmt,
                    "filename": raw.get("filename"),
                    "item_count": raw.get("itemCount") or raw.get("total"),
                    "content": raw_content[:_MAX_EXPORT_CHARS],
                    "truncated": truncated,
                }
            raw_text = str(raw)
            return {
                "format": fmt,
                "content": raw_text[:_MAX_EXPORT_CHARS],
                "truncated": len(raw_text) > _MAX_EXPORT_CHARS,
            }

        if not clean_ids:
            raise LibraryGatewayError(
                400,
                "cite_items requires item_ids when formatting styles (or pass export_format for bulk export)",
            )
        raw = await self._transport.request(
            "POST",
            library_route(scope, "citation/batch-items"),
            json_body={"itemIds": clean_ids, "style": style.strip() or "apa-7th"},
        )
        return raw if isinstance(raw, dict) else {"citations": raw}
