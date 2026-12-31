"""Client Reader OfflineDB & Active Viewport context parser and hot-cache hydrator."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage
from ai.agents.rag.capabilities.retrieval.hot_cache import SourceChunkCache
from ai.shared.contracts.knowledge import KnowledgeHit
from ai.shared.contracts.sources import AttachedSource

_MAX_TABS = 8
_MAX_VISIBLE_PAGES = 4
_MAX_HIGHLIGHTS = 10
_MAX_PAGE_CHARS = 3_500
_MAX_HIGHLIGHT_CHARS = 600
_MAX_PREEXTRACTED_PAGES = 64

_VIEWPORT_CUE_RE = re.compile(
    r"(?:trang\s+(?:này|đang\s+(?:mở|đọc|xem)|hiện\s+tại)|đang\s+(?:xem|đọc)|"
    r"\b(?:this\s+page|current\s+page|visible\s+page|open\s+tab|my\s+highlights?|"
    r"my\s+notes?|chỗ\s+tô|đoạn\s+highlight|ghi\s+chú\s+này)\b)",
    re.IGNORECASE,
)
_QUOTE_BLOCK_RE = re.compile(r'>\s*".*?"(?:\s*\(p\.\s*\d+\))?', re.DOTALL)
_BROAD_READER_TERMS = frozenset(
    {
        "summarize",
        "summary",
        "methodology",
        "architecture",
        "contribution",
        "contributions",
        "limitations",
        "compare",
        "comparison",
        "experiment",
        "experiments",
        "dataset",
        "baselines",
        "toàn bài",
        "toan bai",
        "phương pháp",
        "phuong phap",
        "đóng góp",
        "dong gop",
        "hạn chế",
        "han che",
    }
)


@dataclass(frozen=True)
class ReaderContextHydration:
    """Grounded viewport anchor and warm source IDs derived from client `reader_context`."""

    warm_source_ids: tuple[str, ...] = ()
    viewport_passages: tuple[RankedPassage, ...] = ()
    has_viewport_intent: bool = False


def has_viewport_intent(query: str) -> bool:
    """Return True when query refers deictically to the active Reader page or highlights."""
    return bool(_VIEWPORT_CUE_RE.search(query))


def is_local_reader_question(query: str) -> bool:
    """Return True for short questions answerable from the quoted/visible passage."""
    without_quote = _QUOTE_BLOCK_RE.sub(" ", query).strip().lower()
    if not without_quote or len(without_quote) > 180:
        return False
    return not any(term in without_quote for term in _BROAD_READER_TERMS)


def _resolve_canonical_source_id(
    tab: Mapping[str, Any],
    attached: Sequence[AttachedSource],
) -> tuple[str, str]:
    item_id = str(tab.get("item_id") or tab.get("paper_id") or "").strip()
    file_id = str(tab.get("file_id") or "").strip()
    source_id = str(tab.get("source_id") or "").strip()

    for src in attached:
        if item_id and src.item_id == item_id:
            resolved = src.effective_source_id or file_id or source_id or item_id
            resolved_type = src.source_type or "file"
            return resolved, resolved_type
        if file_id and src.file_id == file_id:
            resolved = src.effective_source_id or file_id
            return resolved, src.source_type or "file"

    fallback_id = source_id or file_id or item_id
    return fallback_id, ("upload" if source_id and not file_id else "file")


def _extract_page_hits(
    raw_pages: Any,
    *,
    source_id: str,
    source_type: str,
    title: str,
) -> list[KnowledgeHit]:
    if not isinstance(raw_pages, Sequence) or isinstance(raw_pages, (str, bytes)):
        return []
    hits: list[KnowledgeHit] = []
    for idx, entry in enumerate(raw_pages):
        if len(hits) >= _MAX_PREEXTRACTED_PAGES:
            break
        if not isinstance(entry, Mapping):
            continue
        raw_text = str(entry.get("text") or "").strip()
        if not raw_text:
            continue
        raw_page = entry.get("page")
        page_num = (
            raw_page
            if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page >= 1
            else idx + 1
        )
        section = str(entry.get("section") or f"Page {page_num}").strip()
        hits.append(
            KnowledgeHit(
                source_id=source_id,
                source_type=source_type,
                title=title or source_id,
                content=raw_text[:_MAX_PAGE_CHARS],
                score=0.65,
                chunk_index=idx,
                page=page_num,
                metadata={"section": section, "source": "client_offline_db"},
            )
        )
    return hits


def _build_viewport_passage(
    tab: Mapping[str, Any],
    *,
    source_id: str,
    source_type: str,
    is_active_tab: bool,
    score: float,
) -> RankedPassage | None:
    title = str(tab.get("title") or source_id).strip() or source_id
    current_page = tab.get("current_page")
    page_num = (
        current_page
        if isinstance(current_page, int)
        and not isinstance(current_page, bool)
        and current_page >= 1
        else None
    )

    lines: list[str] = []
    header = f"[Active Reader Tab: {title}" if is_active_tab else f"[Open Reader Tab: {title}"
    if page_num is not None:
        header += f" | Viewing Page {page_num}"
    header += "]"
    lines.append(header)

    raw_visible = tab.get("visible_pages")
    if isinstance(raw_visible, Sequence) and not isinstance(raw_visible, (str, bytes)):
        for page_item in raw_visible[:_MAX_VISIBLE_PAGES]:
            if not isinstance(page_item, Mapping):
                continue
            p_num = page_item.get("page")
            p_sec = str(page_item.get("section") or "").strip()
            p_txt = str(page_item.get("text") or "").strip()[:_MAX_PAGE_CHARS]
            if not p_txt:
                continue
            label = f"Page {p_num}" if isinstance(p_num, int) and p_num >= 1 else "Page"
            sec_part = f" ({p_sec})" if p_sec else ""
            lines.append(f"{label}{sec_part}:\n{p_txt}")

    raw_highlights = tab.get("highlights")
    if isinstance(raw_highlights, Sequence) and not isinstance(raw_highlights, (str, bytes)):
        hl_lines: list[str] = []
        for hl in raw_highlights[:_MAX_HIGHLIGHTS]:
            if not isinstance(hl, Mapping):
                continue
            quote = str(hl.get("text") or hl.get("quote") or "").strip()[:_MAX_HIGHLIGHT_CHARS]
            note = str(hl.get("note") or hl.get("comment") or "").strip()[:_MAX_HIGHLIGHT_CHARS]
            hl_page = hl.get("page")
            tag = str(hl.get("color_label") or hl.get("label") or "").strip()
            if not quote and not note:
                continue
            prefix = f"p.{hl_page}" if isinstance(hl_page, int) and hl_page >= 1 else "note"
            if tag:
                prefix = f"{prefix}, {tag}"
            part = f'- [{prefix}] "{quote}"' if quote else f"- [{prefix}]"
            if note:
                part += f" -> Note: {note}"
            hl_lines.append(part)
        if hl_lines:
            lines.append("User highlights & notes on this tab:\n" + "\n".join(hl_lines))

    if len(lines) <= 1:
        return None

    content = "\n\n".join(lines)
    return RankedPassage(
        source_id=source_id,
        source_type=source_type,
        title=title,
        content=content,
        rerank_score=score,
        retrieval_score=score,
        chunk_index=100_000 + (page_num or 0),
        page=page_num,
        metadata={
            "reader_viewport": True,
            "full_context_bypass": is_active_tab and len(lines) > 1,
            "raw_content": content,
        },
    )


async def hydrate_and_extract_reader_context(
    request_context: Mapping[str, Any],
    *,
    space_id: str,
    query: str,
    attached_sources: Sequence[AttachedSource] = (),
    source_chunk_cache: SourceChunkCache | None = None,
) -> ReaderContextHydration:
    """Hydrate `SourceChunkCache` from client pre-extracted pages and build viewport anchors."""
    raw_rc = request_context.get("reader_context")
    if not isinstance(raw_rc, Mapping):
        return ReaderContextHydration()

    raw_tabs = raw_rc.get("tabs")
    if not isinstance(raw_tabs, Sequence) or isinstance(raw_tabs, (str, bytes)):
        return ReaderContextHydration()

    active_id = str(raw_rc.get("active_paper_id") or "").strip()
    viewport_intent = has_viewport_intent(query)
    warm_ids: list[str] = []
    passages: list[RankedPassage] = []

    for tab in raw_tabs[:_MAX_TABS]:
        if not isinstance(tab, Mapping):
            continue
        source_id, source_type = _resolve_canonical_source_id(tab, attached_sources)
        if not source_id:
            continue
        item_id = str(tab.get("item_id") or tab.get("paper_id") or "").strip()
        is_active = bool(active_id and active_id in {source_id, item_id})
        title = str(tab.get("title") or source_id).strip() or source_id

        if source_chunk_cache is not None and space_id.strip():
            raw_pages = tab.get("pages") or tab.get("visible_pages")
            if raw_pages and not await source_chunk_cache.has_hot_source(
                space_id=space_id, source_id=source_id
            ):
                page_hits = _extract_page_hits(
                    raw_pages,
                    source_id=source_id,
                    source_type=source_type,
                    title=title,
                )
                # Only populate full-source hot cache when full `pages` were sent; keep partial visible_pages in viewport passage only.
                if page_hits and tab.get("pages"):
                    await source_chunk_cache.put_source_chunks(
                        space_id=space_id,
                        source_id=source_id,
                        hits=page_hits,
                        ephemeral=bool(tab.get("ephemeral")),
                    )
                    if source_id not in warm_ids:
                        warm_ids.append(source_id)

        score = 0.92 if (viewport_intent and is_active) else (0.72 if viewport_intent else 0.52)
        vp = _build_viewport_passage(
            tab,
            source_id=source_id,
            source_type=source_type,
            is_active_tab=is_active,
            score=score,
        )
        if vp is not None:
            passages.append(vp)

    passages.sort(key=lambda p: p.rerank_score, reverse=True)
    return ReaderContextHydration(
        warm_source_ids=tuple(warm_ids),
        viewport_passages=tuple(passages),
        has_viewport_intent=viewport_intent,
    )


__all__ = [
    "ReaderContextHydration",
    "has_viewport_intent",
    "is_local_reader_question",
    "hydrate_and_extract_reader_context",
]
