"""Backend payload -> Library DTO mapping helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from ai.agents.library.adapters.gateway.contracts import (
    AnnotationSummary,
    CollectionNode,
    ItemSummary,
    NoteSummary,
    RelationSummary,
)

_MAX_ITEM_NOTES: Final[int] = 10
_MAX_NOTE_CONTENT_CHARS: Final[int] = 600
_MAX_ITEM_RELATIONS: Final[int] = 15
_MAX_ITEM_ANNOTATIONS: Final[int] = 25
_MAX_ANNOTATION_TEXT_CHARS: Final[int] = 400


def clean_str_list(values: Sequence[str]) -> list[str]:
    """Strip whitespace and drop empty entries from a sequence of strings."""
    return [str(v).strip() for v in values if str(v).strip()]


def _extract_authors(raw: dict[str, Any]) -> tuple[str, ...]:
    names: list[str] = []
    for key in ("authors", "contributors", "creators"):
        entries = raw.get(key)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, str) and entry.strip():
                names.append(entry.strip())
            elif isinstance(entry, dict):
                full = str(
                    entry.get("fullName")
                    or entry.get("name")
                    or f"{entry.get('firstName', '')} {entry.get('lastName', '')}"
                ).strip()
                if full:
                    names.append(full)
        if names:
            return tuple(names[:3])

    single = str(raw.get("author") or "").strip()
    if single:
        return tuple(part.strip() for part in single.split(",")[:3] if part.strip())
    return ()


def _extract_label_list(raw_entries: Any, *, nested_key: str) -> tuple[str, ...]:
    if not isinstance(raw_entries, list):
        return ()
    labels: list[str] = []
    for entry in raw_entries:
        if isinstance(entry, str) and entry.strip():
            labels.append(entry.strip())
        elif isinstance(entry, dict):
            nested = entry.get(nested_key)
            if isinstance(nested, dict) and str(nested.get("name") or "").strip():
                labels.append(str(nested["name"]).strip())
            elif str(entry.get("name") or entry.get("title") or "").strip():
                labels.append(str(entry.get("name") or entry.get("title")).strip())
    return tuple(dict.fromkeys(labels))


def project_summary(raw: dict[str, Any]) -> ItemSummary:
    venue = str(
        raw.get("publicationTitle")
        or raw.get("journal")
        or raw.get("proceedingsTitle")
        or raw.get("conferenceName")
        or raw.get("publisher")
        or ""
    ).strip()
    year_val = raw.get("year")
    parsed_year = int(year_val) if isinstance(year_val, int) else None
    if parsed_year is None and isinstance(year_val, str) and year_val.strip().isdigit():
        parsed_year = int(year_val.strip())

    version_val = raw.get("version")
    parsed_version = (
        int(version_val)
        if isinstance(version_val, int) and not isinstance(version_val, bool)
        else None
    )

    return ItemSummary(
        id=str(raw.get("id") or ""),
        title=str(raw.get("title") or "Untitled").strip() or "Untitled",
        authors=_extract_authors(raw),
        year=parsed_year,
        venue=venue,
        item_type=str(raw.get("itemType") or raw.get("type") or ""),
        version=parsed_version,
        doi=str(raw["doi"]).strip() if raw.get("doi") else None,
        arxiv_id=str(raw["arxivId"]).strip() if raw.get("arxivId") else None,
        url=str(raw["url"]).strip() if raw.get("url") else None,
        read_status=str(raw.get("readStatus") or ""),
        tags=_extract_label_list(raw.get("tags"), nested_key="tag"),
        collections=_extract_label_list(
            raw.get("collectionItems") or raw.get("collections"),
            nested_key="collection",
        ),
    )


_MAX_COLLECTION_DEPTH = 20


def project_collections(
    raw_nodes: Any,
    *,
    _depth: int = 0,
    _visited: frozenset[str] = frozenset(),
) -> tuple[CollectionNode, ...]:
    if not isinstance(raw_nodes, list) or _depth >= _MAX_COLLECTION_DEPTH:
        return ()
    nodes: list[CollectionNode] = []
    for entry in raw_nodes[:50]:
        if not isinstance(entry, dict):
            continue
        node_id = str(entry.get("id") or "")
        if node_id and node_id in _visited:
            continue
        next_visited = _visited | {node_id} if node_id else _visited
        raw_count = entry.get("itemCount")
        if raw_count is None and isinstance(entry.get("_count"), dict):
            raw_count = entry["_count"].get("items", 0)
        nodes.append(
            CollectionNode(
                id=node_id,
                name=str(entry.get("name") or "").strip(),
                parent_id=str(entry["parentId"]) if entry.get("parentId") else None,
                item_count=int(raw_count or 0),
                children=project_collections(
                    entry.get("children"),
                    _depth=_depth + 1,
                    _visited=next_visited,
                ),
            )
        )
    return tuple(nodes)


def normalize_read_status(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().lower()
    if cleaned == "read":
        return "completed"
    return cleaned or None


def project_notes(raw: Any) -> tuple[NoteSummary, ...]:
    """Project raw Backend note list into bounded typed NoteSummary models."""
    raw_list = raw.get("notes", raw) if isinstance(raw, dict) else raw
    if not isinstance(raw_list, list):
        return ()
    notes: list[NoteSummary] = []
    for note in raw_list[:_MAX_ITEM_NOTES]:
        if isinstance(note, dict):
            notes.append(
                NoteSummary(
                    id=str(note.get("id") or ""),
                    title=str(note.get("title") or ""),
                    content=str(note.get("contentMd") or note.get("content") or "")[
                        :_MAX_NOTE_CONTENT_CHARS
                    ],
                )
            )
    return tuple(notes)


def project_relations(raw: Any) -> tuple[RelationSummary, ...]:
    """Project raw Backend relation list into bounded typed RelationSummary models."""
    raw_list = (
        raw.get("relatedItems")
        if isinstance(raw, dict) and isinstance(raw.get("relatedItems"), list)
        else raw.get("relations", raw)
        if isinstance(raw, dict)
        else raw
    )
    if not isinstance(raw_list, list):
        return ()
    relations: list[RelationSummary] = []
    for rel in raw_list[:_MAX_ITEM_RELATIONS]:
        if isinstance(rel, dict):
            target_id = str(rel.get("targetItemId") or rel.get("id") or "").strip()
            target_title = str(rel.get("targetTitle") or rel.get("title") or "").strip()
            relations.append(
                RelationSummary(
                    id=target_id,
                    target_item_id=target_id,
                    title=target_title,
                    relation_type=str(rel.get("relationType") or "related"),
                )
            )
    return tuple(relations)


def project_annotations(batches: Sequence[Any]) -> tuple[AnnotationSummary, ...]:
    """Flatten and bound attachment annotation batches into typed AnnotationSummary models."""
    annotations: list[AnnotationSummary] = []
    for batch in batches:
        raw_anns = (
            batch.get("annotations") or batch.get("items") or []
            if isinstance(batch, dict)
            else batch
        )
        if not isinstance(raw_anns, list):
            continue
        for ann in raw_anns:
            if len(annotations) >= _MAX_ITEM_ANNOTATIONS:
                return tuple(annotations)
            if not isinstance(ann, dict):
                continue
            text = str(ann.get("text") or ann.get("selectedText") or "").strip()[
                :_MAX_ANNOTATION_TEXT_CHARS
            ]
            comment = str(ann.get("comment") or ann.get("note") or "").strip()[
                :_MAX_ANNOTATION_TEXT_CHARS
            ]
            if not text and not comment:
                continue
            raw_page_index = ann.get("pageIndex")
            page_index = int(raw_page_index) if isinstance(raw_page_index, int) else None
            annotations.append(
                AnnotationSummary(
                    id=str(ann.get("id") or ""),
                    type=str(ann.get("type") or "highlight"),
                    page_index=page_index,
                    text=text,
                    comment=comment,
                    color=str(ann.get("color") or ""),
                )
            )
    return tuple(annotations)
