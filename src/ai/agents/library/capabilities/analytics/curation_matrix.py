"""Deterministic Duplicate Survivorship & Quality Matrix projector (`CurationAuditMatrix`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _as_list(val: Any) -> list[Any] | None:
    if isinstance(val, Sequence) and not isinstance(val, str | bytes):
        return list(val)
    return None


def parse_item_year(val: Any) -> int | None:
    """Parse a plausible 4-digit publication year from int or numeric string."""
    if isinstance(val, int) and not isinstance(val, bool) and 1000 <= val <= 2999:
        return val
    if isinstance(val, str) and val.strip().isdigit():
        parsed = int(val.strip())
        if 1000 <= parsed <= 2999:
            return parsed
    return None


def extract_label_values(raw_entries: Any, *, nested_key: str) -> list[str]:
    """Extract deduplicated string labels from strings or nested Backend tag/collection dicts."""
    if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, str | bytes):
        return []
    seen: dict[str, str] = {}
    for entry in raw_entries:
        label = ""
        if isinstance(entry, str):
            label = entry.strip()
        elif isinstance(entry, Mapping):
            nested = entry.get(nested_key)
            if isinstance(nested, Mapping) and str(nested.get("name") or "").strip():
                label = str(nested["name"]).strip()
            else:
                label = str(entry.get("name") or entry.get("title") or "").strip()
        if label:
            seen.setdefault(label.lower(), label)
    return list(seen.values())


def detect_has_pdf(item: Any) -> bool:
    """Return True when an item or candidate record carries a PDF/file attachment."""
    for flag_name in ("has_pdf", "hasPdf", "hasFile"):
        val = item.get(flag_name) if isinstance(item, Mapping) else getattr(item, flag_name, None)
        if isinstance(val, bool):
            return val
    for count_name in ("attachment_count", "attachmentCount"):
        cnt = item.get(count_name) if isinstance(item, Mapping) else getattr(item, count_name, None)
        if isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0:
            return True
    attachments = (
        item.get("attachments") if isinstance(item, Mapping) else getattr(item, "attachments", None)
    )
    return bool(
        isinstance(attachments, Sequence)
        and not isinstance(attachments, str | bytes)
        and len(attachments) > 0
    )


def _is_candidate_retracted(
    cand: Mapping[str, Any],
    *,
    retracted_ids: set[str],
    retracted_dois: set[str],
) -> bool:
    cid = str(cand.get("id") or cand.get("item_id") or cand.get("itemId") or "").strip()
    if cid and cid in retracted_ids:
        return True
    doi = str(cand.get("doi") or "").strip().lower()
    if doi and doi in retracted_dois:
        return True
    for flag in ("is_retracted", "isRetracted", "retracted"):
        val = cand.get(flag)
        if isinstance(val, bool) and val:
            return True
    status = (
        str(cand.get("retractionStatus") or cand.get("retraction_status") or "").strip().lower()
    )
    if status == "retracted":
        return True
    meta = cand.get("metadata")
    return bool(isinstance(meta, Mapping) and (meta.get("isRetracted") or meta.get("is_retracted")))


def _candidate_notes_count(cand: Mapping[str, Any]) -> int:
    for key in ("notes_count", "notesCount"):
        val = cand.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return max(0, val)
    notes = cand.get("notes")
    if isinstance(notes, Sequence) and not isinstance(notes, str | bytes):
        return len(notes)
    return 0


def _score_cluster_candidate(
    cand: Mapping[str, Any],
    *,
    retracted_ids: set[str],
    retracted_dois: set[str],
) -> dict[str, Any]:
    cid = str(cand.get("id") or cand.get("item_id") or cand.get("itemId") or "").strip()
    doi = str(cand.get("doi") or "").strip()
    arxiv_id = str(cand.get("arxiv_id") or cand.get("arxivId") or "").strip()
    has_pdf = detect_has_pdf(cand)
    notes_count = _candidate_notes_count(cand)
    abstract = str(cand.get("abstract") or cand.get("abstractNote") or "").strip()
    year = parse_item_year(cand.get("year"))
    venue = str(
        cand.get("venue")
        or cand.get("publicationTitle")
        or cand.get("journal")
        or cand.get("proceedingsTitle")
        or cand.get("publisher")
        or ""
    ).strip()
    tags = extract_label_values(cand.get("tags"), nested_key="tag")
    collections = extract_label_values(
        cand.get("collections") or cand.get("collectionItems"), nested_key="collection"
    )
    cite_key = str(
        cand.get("citation_key") or cand.get("cite_key") or cand.get("citationKey") or ""
    ).strip()
    is_retracted = _is_candidate_retracted(
        cand, retracted_ids=retracted_ids, retracted_dois=retracted_dois
    )

    survivor_score = (
        3 * int(bool(doi))
        + 3 * int(bool(has_pdf))
        + 2 * min(notes_count, 2)
        + 1 * int(bool(abstract))
        + 1 * int(bool(year and venue))
        + 1 * int(bool(tags))
        - 10 * int(bool(is_retracted))
    )
    return {
        "item_id": cid,
        "title": str(cand.get("title") or "Untitled").strip() or "Untitled",
        "doi": doi or None,
        "arxiv_id": arxiv_id or None,
        "has_pdf": has_pdf,
        "notes_count": notes_count,
        "has_abstract": bool(abstract),
        "year": year,
        "venue": venue,
        "tags": tags,
        "collections": collections,
        "cite_key": cite_key,
        "is_retracted": is_retracted,
        "survivor_score": survivor_score,
    }


def _compute_fields_only_on_duplicates(
    primary: dict[str, Any],
    duplicates: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    for scalar in ("doi", "arxiv_id", "year", "venue", "cite_key"):
        if not primary[scalar]:
            for dup in duplicates:
                if dup[scalar]:
                    diff[scalar] = dup[scalar]
                    break
    if not primary["has_pdf"] and any(d["has_pdf"] for d in duplicates):
        diff["has_pdf"] = True
    if not primary["has_abstract"] and any(d["has_abstract"] for d in duplicates):
        diff["abstract"] = True
    if primary["notes_count"] == 0 and any(d["notes_count"] > 0 for d in duplicates):
        diff["notes_count"] = sum(d["notes_count"] for d in duplicates)

    primary_tags_low = {t.lower() for t in primary["tags"]}
    unique_tags: dict[str, str] = {}
    for dup in duplicates:
        for tag in dup["tags"]:
            if tag.lower() not in primary_tags_low:
                unique_tags.setdefault(tag.lower(), tag)
    if unique_tags:
        diff["tags"] = list(unique_tags.values())

    primary_cols_low = {c.lower() for c in primary["collections"]}
    unique_cols: dict[str, str] = {}
    for dup in duplicates:
        for col in dup["collections"]:
            if col.lower() not in primary_cols_low:
                unique_cols.setdefault(col.lower(), col)
    if unique_cols:
        diff["collections"] = list(unique_cols.values())

    return diff


def _extract_retraction_sets(raw_retractions: Any) -> tuple[set[str], set[str], int]:
    ids: set[str] = set()
    dois: set[str] = set()
    explicit_count: int | None = None

    items_list: Sequence[Any] = ()
    if isinstance(raw_retractions, Mapping):
        for count_key in ("retracted_count", "retractedCount", "count", "total"):
            val = raw_retractions.get(count_key)
            if isinstance(val, int) and not isinstance(val, bool):
                explicit_count = max(0, val)
                break
        nested = raw_retractions.get("items") or raw_retractions.get("retractions")
        if isinstance(nested, Sequence) and not isinstance(nested, str | bytes):
            items_list = nested
    elif isinstance(raw_retractions, Sequence) and not isinstance(raw_retractions, str | bytes):
        items_list = raw_retractions

    for entry in items_list:
        if isinstance(entry, str) and entry.strip():
            ids.add(entry.strip())
        elif isinstance(entry, Mapping):
            if entry.get("isRetracted") is False or entry.get("is_retracted") is False:
                continue
            eid = str(entry.get("itemId") or entry.get("item_id") or entry.get("id") or "").strip()
            if eid:
                ids.add(eid)
            edoi = str(entry.get("doi") or "").strip().lower()
            if edoi:
                dois.add(edoi)

    return ids, dois, (explicit_count if explicit_count is not None else len(ids))


def _extract_quality_defects(raw_quality: Any) -> tuple[int, int, int]:
    if isinstance(raw_quality, Mapping):
        health = raw_quality.get("healthReport")
        health_map = health if isinstance(health, Mapping) else {}

        def _pick_int(*keys: str, health_key: str = "") -> int | None:
            for k in keys:
                val = raw_quality.get(k)
                if isinstance(val, int) and not isinstance(val, bool):
                    return max(0, val)
            if health_key:
                hval = health_map.get(health_key)
                if isinstance(hval, int) and not isinstance(hval, bool):
                    return max(0, hval)
            return None

        m_doi = _pick_int("missing_doi", "missingDoiCount", "missingDoi", health_key="missingDoi")
        m_year = _pick_int(
            "missing_year", "missingYearCount", "missingYear", health_key="missingYear"
        )
        m_pdf = _pick_int("missing_pdf", "missingPdfCount", "missingPdf", health_key="missingPdf")

        flagged = raw_quality.get("flaggedItems") or raw_quality.get("items")
        if (
            (m_doi is None or m_year is None or m_pdf is None)
            and isinstance(flagged, Sequence)
            and not isinstance(flagged, str | bytes)
        ):
            c_doi = c_year = c_pdf = 0
            for entry in flagged:
                if not isinstance(entry, Mapping):
                    continue
                issues_text = " ".join(str(x).lower() for x in (entry.get("issues") or ()))
                if "doi" in issues_text or entry.get("missing_doi"):
                    c_doi += 1
                if "year" in issues_text or entry.get("missing_year"):
                    c_year += 1
                if "pdf" in issues_text or "attachment" in issues_text or entry.get("missing_pdf"):
                    c_pdf += 1
            return (
                m_doi if m_doi is not None else c_doi,
                m_year if m_year is not None else c_year,
                m_pdf if m_pdf is not None else c_pdf,
            )
        return (m_doi or 0, m_year or 0, m_pdf or 0)

    if isinstance(raw_quality, Sequence) and not isinstance(raw_quality, str | bytes):
        c_doi = c_year = c_pdf = 0
        for entry in raw_quality:
            if not isinstance(entry, Mapping):
                continue
            issues_text = " ".join(str(x).lower() for x in (entry.get("issues") or ()))
            if "doi" in issues_text or ("doi" in entry and not entry.get("doi")):
                c_doi += 1
            if "year" in issues_text or ("year" in entry and not entry.get("year")):
                c_year += 1
            if (
                "pdf" in issues_text
                or entry.get("has_pdf") is False
                or entry.get("hasFile") is False
            ):
                c_pdf += 1
        return (c_doi, c_year, c_pdf)

    return (0, 0, 0)


def build_curation_audit_matrix(raw_audit: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministically score duplicate clusters and summarize quality/retraction defects."""
    retracted_ids, retracted_dois, base_retracted_count = _extract_retraction_sets(
        raw_audit.get("retractions")
    )
    missing_doi, missing_year, missing_pdf = _extract_quality_defects(raw_audit.get("quality"))

    raw_dups = raw_audit.get("duplicates")
    if isinstance(raw_dups, Mapping):
        nested_dups = raw_dups.get("clusters") or raw_dups.get("groups") or raw_dups.get("items")
        raw_clusters = _as_list(nested_dups) or []
    else:
        raw_clusters = _as_list(raw_dups) or []

    clusters_out: list[dict[str, Any]] = []
    inline_retracted_ids: set[str] = set()

    for idx, cluster in enumerate(raw_clusters):
        if not isinstance(cluster, Mapping):
            continue
        cluster_id = str(
            cluster.get("cluster_id") or cluster.get("clusterId") or f"cluster-{idx + 1}"
        ).strip()
        match_reason = str(
            cluster.get("match_reason") or cluster.get("matchReason") or "DUPLICATE_MATCH"
        ).strip()
        backend_hint_id = str(
            cluster.get("recommendedMasterId")
            or cluster.get("recommended_primary_id")
            or cluster.get("primaryItemId")
            or ""
        ).strip()

        seq_candidates = _as_list(cluster.get("items") or cluster.get("candidates"))
        candidates_list: list[Mapping[str, Any]] = []
        if seq_candidates is not None:
            candidates_list = [c for c in seq_candidates if isinstance(c, Mapping)]
        elif backend_hint_id:
            dup_ids = _as_list(cluster.get("duplicateItemIds") or cluster.get("duplicate_item_ids"))
            candidates_list = [{"id": backend_hint_id}]
            if dup_ids is not None:
                candidates_list.extend(
                    {"id": str(did).strip()} for did in dup_ids if str(did).strip()
                )

        scored = [
            _score_cluster_candidate(
                cand, retracted_ids=retracted_ids, retracted_dois=retracted_dois
            )
            for cand in candidates_list
            if str(cand.get("id") or cand.get("item_id") or cand.get("itemId") or "").strip()
        ]
        if not scored:
            continue

        for sc in scored:
            if sc["is_retracted"]:
                inline_retracted_ids.add(sc["item_id"])

        ranked = sorted(
            enumerate(scored),
            key=lambda pair: (
                -pair[1]["survivor_score"],
                pair[1]["is_retracted"],
                -pair[1]["notes_count"],
                -(1 if pair[1]["item_id"] == backend_hint_id else 0),
                pair[0],
                pair[1]["item_id"],
            ),
        )
        winner = ranked[0][1]
        winner_id = winner["item_id"]
        loser_entries = [sc for sc in scored if sc["item_id"] != winner_id]
        duplicate_ids = list(dict.fromkeys(sc["item_id"] for sc in loser_entries))

        completeness_vector = {
            sc["item_id"]: {
                "survivor_score": sc["survivor_score"],
                "doi": bool(sc["doi"]),
                "has_pdf": sc["has_pdf"],
                "notes_count": sc["notes_count"],
                "abstract": sc["has_abstract"],
                "year_and_venue": bool(sc["year"] and sc["venue"]),
                "tags": bool(sc["tags"]),
                "is_retracted": sc["is_retracted"],
            }
            for sc in scored
        }

        clusters_out.append(
            {
                "cluster_id": cluster_id,
                "match_reason": match_reason,
                "recommended_primary_id": winner_id,
                "recommended_duplicate_ids": duplicate_ids,
                "survivor_score": winner["survivor_score"],
                "completeness_vector": completeness_vector,
                "fields_only_on_duplicates": _compute_fields_only_on_duplicates(
                    winner, loser_entries
                ),
            }
        )

    all_retracted_ids = retracted_ids | inline_retracted_ids
    return {
        "cluster_count": len(clusters_out),
        "duplicate_clusters": clusters_out,
        "defect_counts": {
            "missing_doi": missing_doi,
            "missing_year": missing_year,
            "missing_pdf": missing_pdf,
            "retracted_count": max(base_retracted_count, len(all_retracted_ids)),
        },
        "retracted_item_ids": sorted(all_retracted_ids),
    }
