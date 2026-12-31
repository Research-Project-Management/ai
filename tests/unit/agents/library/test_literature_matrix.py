"""Unit tests for LiteratureComparisonMatrix, CurationAuditMatrix, and `compare_items` tool."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any, Literal

import pytest

from ai.agents.library.adapters.gateway.contracts import (
    ItemDetail,
    LibraryOverview,
    LibraryScope,
    NoteSummary,
)
from ai.agents.library.capabilities.analytics import (
    literature_matrix as literature_matrix_mod,
)
from ai.agents.library.capabilities.analytics.curation_matrix import (
    build_curation_audit_matrix,
)
from ai.agents.library.capabilities.analytics.facet_extractor import (
    extract_abstract_facets,
)
from ai.agents.library.capabilities.analytics.literature_matrix import (
    build_literature_comparison_matrix,
)
from ai.agents.library.capabilities.tools.compare import (
    CompareItemsArgs,
    _handle_compare_items,
)
from ai.agents.library.capabilities.tools.read import (
    AuditLibraryArgs,
    _handle_audit_library,
)
from ai.agents.library.prompting.prompts import build_planner_prompt
from ai.shared.contracts.hooks import HookContext
from ai.shared.persistence.spill import MemorySpillStore
from ai.shared.resilience.spill import spill_hook


class _BoundedConcurrencyFakeGateway:
    """Typed fake gateway tracking concurrent `get_item` hydration and auxiliary flags."""

    def __init__(self, items: Sequence[ItemDetail], *, delay_seconds: float = 0.01) -> None:
        self._items = {it.id: it for it in items}
        self._delay = delay_seconds
        self.in_flight = 0
        self.peak_in_flight = 0
        self.get_item_calls: list[dict[str, Any]] = []
        self.search_calls: list[dict[str, Any]] = []
        self.audit_payload: dict[str, Any] = {}

    @property
    def read(self) -> _BoundedConcurrencyFakeGateway:
        return self

    @property
    def write(self) -> _BoundedConcurrencyFakeGateway:
        return self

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
        del scope, year_from, year_to, item_type, read_status
        self.search_calls.append(
            {"query": query, "collection_id": collection_id, "tag": tag, "limit": limit}
        )
        matched = [
            it.model_dump(mode="json")
            for it in self._items.values()
            if (not tag or tag in it.tags)
            and (not collection_id or collection_id in it.collections)
            and (not query or query.lower() in it.title.lower())
        ][:limit]
        return {"items": matched, "returned_count": len(matched), "total_count": len(matched)}

    async def get_overview(self, scope: LibraryScope) -> LibraryOverview:
        del scope
        return LibraryOverview(counts={"total": len(self._items)})

    async def get_item(
        self,
        scope: LibraryScope,
        item_id: str,
        *,
        include_notes: bool = True,
        include_relations: bool = True,
        include_annotations: bool = True,
    ) -> ItemDetail:
        del scope
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        self.get_item_calls.append(
            {
                "item_id": item_id,
                "include_notes": include_notes,
                "include_relations": include_relations,
                "include_annotations": include_annotations,
            }
        )
        try:
            await asyncio.sleep(self._delay)
            return self._items[item_id]
        finally:
            self.in_flight -= 1

    async def audit_health(
        self,
        scope: LibraryScope,
        *,
        check: Literal["all", "duplicates", "quality", "retractions"] = "all",
    ) -> dict[str, Any]:
        del scope, check
        return dict(self.audit_payload)

    async def cite_items(
        self,
        scope: LibraryScope,
        *,
        item_ids: Sequence[str] = (),
        style: str = "apa-7th",
        export_format: str | None = None,
    ) -> dict[str, Any]:
        del scope, item_ids, style, export_format
        return {"citations": []}

    async def add_paper(
        self,
        scope: LibraryScope,
        *,
        source: Literal["doi", "arxiv", "pmid", "isbn", "url"],
        identifier: str = "",
        url: str | None = None,
        collection_id: str | None = None,
    ) -> dict[str, Any]:
        del scope, source, identifier, url, collection_id
        return {}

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
        del scope, action, collection_id, name, parent_id, item_ids, source_collection_id
        return {}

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
        del (
            scope,
            item_id,
            tags,
            read_status,
            is_starred,
            link_item_ids,
            unlink_item_id,
            expected_version,
        )
        return {}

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
        del scope, note_id, item_id, title, content_md, tags
        return {}

    async def trash_items(
        self,
        scope: LibraryScope,
        *,
        item_ids: Sequence[str],
    ) -> dict[str, Any]:
        del scope, item_ids
        return {}

    async def merge_duplicates(
        self,
        scope: LibraryScope,
        *,
        primary_item_id: str,
        duplicate_item_ids: Sequence[str],
    ) -> dict[str, Any]:
        del scope, primary_item_id, duplicate_item_ids
        return {}


def _build_synthetic_papers(count: int = 20) -> list[ItemDetail]:
    venues = ("NeurIPS", "ICML", "ICLR", "ACL")
    papers: list[ItemDetail] = []
    for idx in range(count):
        year = 2015 + idx  # 2015..2034 for 20 papers -> min=2015, max=2034, median=2024.5
        has_pdf = idx < 13  # exact 13 PDF-ready papers
        has_doi = idx % 5 != 0  # missing DOI at idx 0, 5, 10, 15
        has_notes = idx % 4 == 0
        papers.append(
            ItemDetail(
                id=f"paper-{idx + 1:02d}",
                title=f"Scaling Retrieval-Augmented Transformers for Scientific Synthesis Part {idx + 1}",
                authors=(f"Alice Researcher{idx + 1}", "Bob Collaborator"),
                year=year,
                venue=venues[idx % len(venues)],
                item_type="journalArticle",
                citation_key=f"researcher{year}",
                doi=f"10.1000/flux.{idx + 1}" if has_doi else None,
                arxiv_id=f"2401.{10000 + idx}" if idx % 3 == 0 else None,
                read_status="completed" if idx % 3 == 0 else "unread",
                tags=("rag", "transformers", f"unique-{idx}"),
                collections=("col-core",),
                attachment_count=1 if has_pdf else 0,
                notes=(
                    (
                        NoteSummary(
                            id=f"n-{idx}",
                            title="Key takeaway",
                            content="Strong empirical baseline on multi-document reasoning benchmarks with low latency.",
                        ),
                    )
                    if has_notes
                    else ()
                ),
                abstract=(
                    "In this paper, we investigate context window fragmentation across multi-paper literature reviews. "
                    "We propose a deterministic single-pass O(N) matrix projector over structured bibliographic records. "
                    "Experiments demonstrate 98.4% citation recall while reducing token consumption by 74%."
                ),
            )
        )
    return papers


@pytest.mark.asyncio
async def test_20_paper_literature_comparison_matrix_fits_under_spill_threshold_with_exact_denominators() -> (
    None
):
    papers = _build_synthetic_papers(20)
    matrix = build_literature_comparison_matrix(papers)
    serialized = json.dumps(matrix, ensure_ascii=False)

    # Must stay comfortably under the 8,192-char `spill_hook` threshold (zero middle pruning).
    assert len(serialized) < 7_200
    assert len(serialized) < 8_192

    hook = spill_hook(MemorySpillStore())
    obs = {"tool": "compare_items", "status": "ok", "data": matrix}
    patch = await hook(
        HookContext(
            tool="compare_items",
            args={"limit": 20},
            result=obs,
            observation=obs,
            prior_observations=(),
            config={"configurable": {"space_id": "sp-1", "space_type": "personal"}},
        )
    )
    assert patch is None

    assert matrix["total_compared"] == 20
    assert matrix["year_span"] == {"min": 2015, "max": 2034, "median": 2024.5}
    assert matrix["pdf_ready_count"] == 13
    assert matrix["with_notes_count"] == 5
    assert matrix["missing_doi_ids"] == ["paper-01", "paper-06", "paper-11", "paper-16"]
    assert matrix["venue_counts"] == {"ACL": 5, "ICLR": 5, "ICML": 5, "NeurIPS": 5}
    assert matrix["shared_tags"] == ["rag", "transformers"]

    first_row = matrix["papers"][0]
    assert first_row["short_citation"] == "Researcher1 et al., 2015"
    assert first_row["identifiers"]["has_pdf"] is True
    assert first_row["reading_state"]["notes_count"] == 1
    assert len(first_row["reading_state"]["note_digest"]) <= 160

    # Check single-paper full-budget facet extraction preserves decimal numbers like 98.4% intact.
    facets_full = extract_abstract_facets(papers[0].abstract)
    assert "fragmentation" in facets_full["goal"]
    assert "projector" in facets_full["method"]
    assert "98.4%" in facets_full["finding"]
    assert sum(len(v) for v in facets_full.values()) <= 240

    # Row-level facets inside the 20-paper matrix also populate goal/method/finding cleanly.
    row_facets = first_row["abstract_facets"]
    assert set(row_facets.keys()) == {"goal", "method", "finding"}
    assert sum(len(v) for v in row_facets.values()) <= 240


def test_25_paper_max_batch_also_avoids_spill_pruning_and_supports_notes_override() -> None:
    assert "build_curation_audit_matrix" not in literature_matrix_mod.__all__
    papers = _build_synthetic_papers(25)
    override = {"paper-02": ["Custom override note highlighting ablation weakness."]}
    matrix = build_literature_comparison_matrix(papers, notes_by_item=override)
    serialized = json.dumps(matrix, ensure_ascii=False)
    assert len(serialized) < 8_192
    row_two = matrix["papers"][1]
    assert row_two["reading_state"]["notes_count"] == 1
    assert "Custom override" in row_two["reading_state"]["note_digest"]


@pytest.mark.asyncio
async def test_curation_audit_matrix_elects_non_retracted_complete_primary_and_flags_duplicate_tags() -> (
    None
):
    raw_audit: dict[str, Any] = {
        "duplicates": [
            {
                "clusterId": "dup-cluster-1",
                "matchReason": "EXACT_DOI",
                "recommendedMasterId": "copy-retracted",
                "items": [
                    {
                        "id": "copy-retracted",
                        "title": "Attention Variant (Retracted Preprint)",
                        "doi": "10.1000/retracted.1",
                        "year": 2023,
                        "publicationTitle": "ICLR",
                        "abstract": "Full abstract text.",
                        "attachments": [{"id": "att-1"}],
                        "notes": [{"id": "n1"}, {"id": "n2"}],
                        "tags": ["transformers"],
                        "isRetracted": True,
                    },
                    {
                        "id": "copy-incomplete-tagged",
                        "title": "Attention Variant (Imported BibTeX)",
                        "year": 2023,
                        "tags": ["transformers", "graph-rag", "must-read"],
                        "collections": ["Survey Reading"],
                    },
                    {
                        "id": "copy-best-survivor",
                        "title": "Attention Variant",
                        "doi": "10.1000/clean.1",
                        "year": 2023,
                        "publicationTitle": "ICLR",
                        "abstract": "Verified camera-ready abstract.",
                        "attachments": [{"id": "att-clean"}],
                        "notes": [{"id": "note-a"}, {"id": "note-b"}],
                        "tags": ["transformers"],
                        "isRetracted": False,
                    },
                ],
            }
        ],
        "quality": {
            "totalItems": 40,
            "missingDoiCount": 4,
            "missingYearCount": 2,
            "missingPdfCount": 9,
        },
        "retractions": [{"itemId": "copy-retracted", "doi": "10.1000/retracted.1"}],
    }

    curation = build_curation_audit_matrix(raw_audit)
    assert curation["cluster_count"] == 1
    cluster = curation["duplicate_clusters"][0]

    # copy-best-survivor: 3(doi) + 3(pdf) + 4(2 notes) + 1(abstract) + 1(year&venue) + 1(tags) = 13
    # copy-retracted:     13 - 10(retracted) = 3
    # copy-incomplete:    1(tags) = 1
    assert cluster["recommended_primary_id"] == "copy-best-survivor"
    assert cluster["recommended_duplicate_ids"] == ["copy-retracted", "copy-incomplete-tagged"]
    assert cluster["completeness_vector"]["copy-best-survivor"]["survivor_score"] == 13
    assert cluster["completeness_vector"]["copy-retracted"]["survivor_score"] == 3
    assert cluster["completeness_vector"]["copy-incomplete-tagged"]["survivor_score"] == 1
    assert cluster["fields_only_on_duplicates"]["tags"] == ["graph-rag", "must-read"]
    assert cluster["fields_only_on_duplicates"]["collections"] == ["Survey Reading"]

    assert curation["defect_counts"] == {
        "missing_doi": 4,
        "missing_year": 2,
        "missing_pdf": 9,
        "retracted_count": 1,
    }

    # Verify `audit_library` tool enriches report while preserving stable top-level keys.
    gw = _BoundedConcurrencyFakeGateway(())
    gw.audit_payload = raw_audit
    res = await _handle_audit_library(
        gw,
            LibraryScope(space_id="sp-1", space_type="personal"),
        AuditLibraryArgs(check="all"),
    )
    assert res.status == "ok"
    assert "duplicates" in res.data
    assert "quality" in res.data
    assert res.data["curation_matrix"]["duplicate_clusters"][0]["recommended_primary_id"] == (
        "copy-best-survivor"
    )


@pytest.mark.asyncio
async def test_compare_items_tool_bounds_parallel_hydration_and_emits_matrix() -> None:
    papers = _build_synthetic_papers(15)
    gw = _BoundedConcurrencyFakeGateway(papers, delay_seconds=0.015)
    scope = LibraryScope(space_id="proj-42", space_type="project")

    res = await _handle_compare_items(
        gw,
        scope,
        CompareItemsArgs(collection_id="col-core", tag="rag", limit=15),
    )

    assert res.status == "ok"
    assert res.tool == "compare_items"
    assert len(gw.search_calls) == 1
    assert len(gw.get_item_calls) == 15
    assert 2 <= gw.peak_in_flight <= 6
    assert all(
        call["include_notes"] is True
        and call["include_relations"] is False
        and call["include_annotations"] is False
        for call in gw.get_item_calls
    )
    assert res.data["total_compared"] == 15
    assert len(res.citations) == 15

    prompt_text = build_planner_prompt("catalog", step=1, max_steps=5)
    assert "compare_items" in prompt_text
