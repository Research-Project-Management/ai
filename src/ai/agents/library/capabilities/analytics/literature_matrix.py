"""Deterministic O(N) Literature Comparison Matrix projector."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any, Final

from ai.agents.library.adapters.gateway.contracts import (
    ItemDetail,
    ItemSummary,
    NoteSummary,
)
from ai.agents.library.capabilities.analytics.curation_matrix import (
    detect_has_pdf,
    extract_label_values,
    parse_item_year,
)
from ai.agents.library.capabilities.analytics.facet_extractor import (
    MAX_FACET_TOTAL_CHARS,
    collapse_ws,
    extract_abstract_facets,
    truncate_clean,
)

_MD_STRIP_RE: Final[re.Pattern[str]] = re.compile(r"[#*`_>~]+")
_MAX_NOTE_DIGEST_CHARS: Final[int] = 160
_TARGET_MATRIX_20_CHARS: Final[int] = 7_000
_MAX_NO_SPILL_CHARS: Final[int] = 8_000
_TYPE_ALIASES: Final[dict[str, str]] = {
    "journalarticle": "article",
    "conferencepaper": "conference",
    "booksection": "chapter",
}


def _get_attr_or_key(obj: Any, *names: str) -> Any:
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return None
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


def _extract_authors_list(item: Any) -> list[str]:
    raw_authors = _get_attr_or_key(item, "authors", "creators", "contributors")
    if isinstance(raw_authors, str) and raw_authors.strip():
        return [p.strip() for p in raw_authors.split(",") if p.strip()]
    if not isinstance(raw_authors, Sequence) or isinstance(raw_authors, str | bytes):
        return []
    out: list[str] = []
    for entry in raw_authors:
        if isinstance(entry, str) and entry.strip():
            out.append(entry.strip())
        elif isinstance(entry, Mapping):
            full = str(
                entry.get("fullName")
                or entry.get("name")
                or f"{entry.get('firstName', '')} {entry.get('lastName', '')}"
            ).strip()
            if full:
                out.append(full)
    return out


def _first_author_surname(authors: Sequence[str]) -> str:
    if not authors or not authors[0].strip():
        return "Unknown"
    first = authors[0].strip()
    if "," in first:
        return first.split(",", 1)[0].strip() or "Unknown"
    tokens = [t for t in first.split() if t]
    suffixes = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"}
    return tokens[-2] if len(tokens) >= 2 and tokens[-1].lower() in suffixes else tokens[-1]


def _format_short_citation(authors: Sequence[str], year: int | None) -> str:
    surname = _first_author_surname(authors)
    year_label = str(year) if year is not None else "n.d."
    return f"{surname} et al., {year_label}" if len(authors) > 1 else f"{surname}, {year_label}"


def _extract_note_digest(
    raw_notes: Sequence[NoteSummary | Mapping[str, Any] | str],
    *,
    max_chars: int = _MAX_NOTE_DIGEST_CHARS,
) -> tuple[int, str]:
    count = len(raw_notes)
    if count == 0 or max_chars <= 0:
        return count, ""
    snippets: list[str] = []
    budget_left = max_chars
    for note in raw_notes[:3]:
        if isinstance(note, NoteSummary):
            title, body = note.title, note.content
        elif isinstance(note, Mapping):
            title = str(note.get("title") or "")
            body = str(note.get("content") or note.get("contentMd") or "")
        else:
            title, body = "", str(note)
        clean_title = collapse_ws(_MD_STRIP_RE.sub(" ", title))
        clean_body = collapse_ws(_MD_STRIP_RE.sub(" ", body))
        piece = (
            f"{clean_title}: {clean_body}"
            if clean_title and clean_body and not clean_body.lower().startswith(clean_title.lower())
            else (clean_body or clean_title)
        )
        if piece:
            snippets.append(piece)
            budget_left -= len(piece)
            if budget_left <= 0:
                break
    return count, truncate_clean(" | ".join(snippets), max_chars)


def _budget_caps_for_corpus(count: int) -> tuple[int, int, int, int, bool]:
    if count <= 8:
        return (120, MAX_FACET_TOTAL_CHARS, _MAX_NOTE_DIGEST_CHARS, 6, False)
    if count <= 14:
        return (72, 138, 90, 3, True)
    if count <= 20:
        return (38, 66, 40, 1, True)
    return (28, 48, 28, 1, True)


def _render_paper_row(
    raw_row: dict[str, Any],
    *,
    title_cap: int,
    facet_total_cap: int,
    note_cap: int,
    tag_cap: int,
    compact_optional: bool,
    shared_tags_low: frozenset[str] = frozenset(),
    ultra_dense: bool = False,
) -> dict[str, Any]:
    facets = extract_abstract_facets(
        raw_row["facets_source_abstract"], max_total_chars=facet_total_cap
    )
    facets_out = {k: v for k, v in facets.items() if v} if compact_optional else facets

    identifiers: dict[str, Any] = {"has_pdf": raw_row["has_pdf"]}
    if raw_row["doi"] or not compact_optional:
        identifiers["doi"] = raw_row["doi"]
    if (raw_row["arxiv_id"] and (not ultra_dense or not raw_row["doi"])) or not compact_optional:
        identifiers["arxiv_id"] = raw_row["arxiv_id"]

    note_digest = truncate_clean(raw_row["note_digest_full"], note_cap)
    has_active_state = bool(
        raw_row["notes_count"] > 0
        or note_digest
        or (not ultra_dense and raw_row["read_status"] and raw_row["read_status"] != "unread")
    )
    reading_state: dict[str, Any] = {"notes_count": raw_row["notes_count"]}
    if not ultra_dense and (not compact_optional or raw_row["read_status"] not in ("", "unread")):
        reading_state["read_status"] = raw_row["read_status"]
    if note_digest or not compact_optional:
        reading_state["note_digest"] = note_digest

    row_tags = (
        [t for t in raw_row["tags"] if t.lower() not in shared_tags_low][:tag_cap]
        if compact_optional and shared_tags_low
        else raw_row["tags"][:tag_cap]
    )
    venue_cap = 28 if ultra_dense else (36 if compact_optional else 64)
    row: dict[str, Any] = {
        "item_id": raw_row["item_id"],
        "short_citation": raw_row["short_citation"],
        "title": truncate_clean(raw_row["title"], title_cap),
        "year": raw_row["year"],
        "venue": truncate_clean(raw_row["venue"], venue_cap),
        "identifiers": identifiers,
        "abstract_facets": facets_out,
    }
    if has_active_state or not ultra_dense:
        row["reading_state"] = reading_state
    if row_tags or not compact_optional:
        row["tags"] = row_tags
    if not ultra_dense:
        if raw_row["cite_key"] or not compact_optional:
            row["cite_key"] = raw_row["cite_key"]
        if raw_row["item_type"] or not compact_optional:
            row["item_type"] = raw_row["item_type"]
    return row


def build_literature_comparison_matrix(
    items: Sequence[ItemDetail | ItemSummary | Mapping[str, Any]],
    notes_by_item: Mapping[str, Sequence[NoteSummary | Mapping[str, Any] | str]] | None = None,
) -> dict[str, Any]:
    """Project `items` in O(N) into a spill-safe M-papers x 7-axes Literature Comparison Matrix."""
    intermediate: list[dict[str, Any]] = []
    years: list[int] = []
    venue_counts: dict[str, int] = {}
    tag_doc_freq: dict[str, int] = {}
    tag_canonical: dict[str, str] = {}
    pdf_ready_count = 0
    with_notes_count = 0
    missing_doi_ids: list[str] = []

    for idx, item in enumerate(items):
        item_id = str(
            _get_attr_or_key(item, "id", "item_id", "itemId") or f"item-{idx + 1}"
        ).strip()
        title = str(_get_attr_or_key(item, "title") or "Untitled").strip() or "Untitled"
        authors = _extract_authors_list(item)
        year = parse_item_year(_get_attr_or_key(item, "year"))
        venue = str(
            _get_attr_or_key(item, "venue", "publicationTitle", "journal", "proceedingsTitle") or ""
        ).strip()
        raw_type = str(_get_attr_or_key(item, "item_type", "itemType", "type") or "").strip()
        item_type = _TYPE_ALIASES.get(raw_type.lower(), raw_type)
        cite_key = str(
            _get_attr_or_key(item, "citation_key", "cite_key", "citationKey", "citeKey") or ""
        ).strip()
        doi = str(_get_attr_or_key(item, "doi") or "").strip() or None
        arxiv_id = str(_get_attr_or_key(item, "arxiv_id", "arxivId") or "").strip() or None
        has_pdf = detect_has_pdf(item)
        read_status = str(_get_attr_or_key(item, "read_status", "readStatus") or "").strip()
        abstract = str(_get_attr_or_key(item, "abstract", "abstractNote") or "").strip()
        tags = extract_label_values(_get_attr_or_key(item, "tags"), nested_key="tag")

        override_notes = notes_by_item.get(item_id) if notes_by_item is not None else None
        embedded_notes = _get_attr_or_key(item, "notes") if override_notes is None else None
        notes_seq: Sequence[NoteSummary | Mapping[str, Any] | str] = (
            override_notes
            if override_notes is not None
            else (
                embedded_notes
                if isinstance(embedded_notes, Sequence)
                and not isinstance(embedded_notes, str | bytes)
                else ()
            )
        )
        notes_count_raw = _get_attr_or_key(item, "notes_count", "notesCount")
        notes_count, note_digest_full = _extract_note_digest(
            notes_seq, max_chars=_MAX_NOTE_DIGEST_CHARS
        )
        if (
            notes_count == 0
            and isinstance(notes_count_raw, int)
            and not isinstance(notes_count_raw, bool)
            and notes_count_raw > 0
        ):
            notes_count = notes_count_raw

        if year is not None:
            years.append(year)
        if venue:
            venue_counts[venue] = venue_counts.get(venue, 0) + 1
        if has_pdf:
            pdf_ready_count += 1
        if notes_count > 0:
            with_notes_count += 1
        if doi is None:
            missing_doi_ids.append(item_id)
        for tag in tags:
            low = tag.lower()
            tag_canonical.setdefault(low, tag)
            tag_doc_freq[low] = tag_doc_freq.get(low, 0) + 1

        intermediate.append(
            {
                "item_id": item_id,
                "cite_key": cite_key,
                "short_citation": _format_short_citation(authors, year),
                "title": title,
                "year": year,
                "venue": venue,
                "item_type": item_type,
                "doi": doi,
                "arxiv_id": arxiv_id,
                "has_pdf": has_pdf,
                "read_status": read_status,
                "notes_count": notes_count,
                "note_digest_full": note_digest_full,
                "facets_source_abstract": abstract,
                "tags": tags,
            }
        )

    total_compared = len(intermediate)
    year_span: dict[str, int | float | None] = (
        {"min": min(years), "max": max(years), "median": median(years)}
        if years
        else {"min": None, "max": None, "median": None}
    )
    sorted_venues = dict(sorted(venue_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    shared_tags = (
        [
            tag_canonical[low]
            for low, freq in sorted(tag_doc_freq.items(), key=lambda kv: (-kv[1], kv[0]))
            if freq >= 2
        ]
        if total_compared >= 2
        else []
    )

    shared_tags_low = frozenset(t.lower() for t in shared_tags)
    title_cap, facet_cap, note_cap, tag_cap, compact_opt = _budget_caps_for_corpus(total_compared)
    matrix: dict[str, Any] = {
        "total_compared": total_compared,
        "year_span": year_span,
        "venue_counts": sorted_venues,
        "pdf_ready_count": pdf_ready_count,
        "with_notes_count": with_notes_count,
        "missing_doi_ids": missing_doi_ids,
        "shared_tags": shared_tags,
        "papers": [
            _render_paper_row(
                r,
                title_cap=title_cap,
                facet_total_cap=facet_cap,
                note_cap=note_cap,
                tag_cap=tag_cap,
                compact_optional=compact_opt,
                shared_tags_low=shared_tags_low,
            )
            for r in intermediate
        ],
    }

    target_chars = _TARGET_MATRIX_20_CHARS if total_compared <= 20 else _MAX_NO_SPILL_CHARS
    if total_compared > 8 and len(json.dumps(matrix, ensure_ascii=False)) > target_chars:
        for tighter_title, tighter_facet, tighter_note, tighter_tags in (
            (32, 54, 32, 1),
            (24, 42, 28, 0),
            (18, 33, 28, 0),
        ):
            matrix["papers"] = [
                _render_paper_row(
                    r,
                    title_cap=tighter_title,
                    facet_total_cap=tighter_facet,
                    note_cap=tighter_note,
                    tag_cap=tighter_tags,
                    compact_optional=True,
                    shared_tags_low=shared_tags_low,
                    ultra_dense=True,
                )
                for r in intermediate
            ]
            if len(json.dumps(matrix, ensure_ascii=False)) <= target_chars:
                break

    return matrix


__all__ = ["build_literature_comparison_matrix"]
