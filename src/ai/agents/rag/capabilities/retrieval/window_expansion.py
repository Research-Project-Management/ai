"""Contiguous neighbor chunk window expansion preserving section boundaries and citation anchors."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage
from ai.shared.contracts.history.session import estimate_tokens
from ai.shared.contracts.knowledge import (
    KnowledgeHit,
    KnowledgeStore,
    NeighborChunkProvider,
)
from ai.shared.resilience.tool_runner import execute_tool_safely

logger = logging.getLogger(__name__)

_CONTEXTUAL_HEADER_RE: Final[re.Pattern[str]] = re.compile(r"^\[(?:Document|Section):[^\n]*\]\n")


def _extract_header_and_body(content: str, metadata: Mapping[str, Any]) -> tuple[str, str]:
    match = _CONTEXTUAL_HEADER_RE.match(content)
    header = match.group(0) if match else ""
    raw_meta_body = metadata.get("raw_content")
    if isinstance(raw_meta_body, str) and raw_meta_body.strip():
        return header, raw_meta_body.strip()
    body = content[len(header) :].strip() if header else content.strip()
    return header, body


def _are_sections_compatible(anchor_section: str, neighbor_section: str) -> bool:
    a_sec = anchor_section.strip().lower()
    n_sec = neighbor_section.strip().lower()
    if not a_sec or not n_sec:
        return True
    if a_sec == n_sec:
        return True
    return n_sec.startswith(f"{a_sec} > ") or a_sec.startswith(f"{n_sec} > ")


def _stitch_bodies(ordered_bodies: Sequence[str]) -> str:
    """Join contiguous chunk bodies while deduplicating single-line heading overlaps."""
    stitched: list[str] = []
    for body in ordered_bodies:
        clean = body.strip()
        if not clean:
            continue
        if stitched:
            prev_lines = stitched[-1].splitlines()
            curr_lines = clean.splitlines()
            if (
                prev_lines
                and curr_lines
                and curr_lines[0].startswith("#")
                and prev_lines[-1].strip() == curr_lines[0].strip()
            ):
                clean = "\n".join(curr_lines[1:]).strip()
                if not clean:
                    continue
        stitched.append(clean)
    return "\n\n".join(stitched)


def _priority_deltas(window: int) -> list[int]:
    deltas: list[int] = []
    for step in range(1, window + 1):
        deltas.append(-step)
        deltas.append(step)
    return deltas


async def expand_neighbor_windows(
    ranked_desc: Sequence[RankedPassage],
    *,
    knowledge_store: KnowledgeStore,
    space_id: str,
    window: int = 1,
    max_anchors: int = 4,
    max_tokens: int = 900,
    hot_hits: Sequence[KnowledgeHit] = (),
) -> tuple[RankedPassage, ...]:
    """Expand top anchor passages with contiguous `chunk_index +- window` chunks within section bounds."""
    if window <= 0 or max_anchors <= 0 or not ranked_desc or not space_id.strip():
        return tuple(ranked_desc)
    if not hot_hits and not isinstance(knowledge_store, NeighborChunkProvider):
        return tuple(ranked_desc)

    claimed_keys: set[tuple[str, str, int]] = {
        (p.source_type, p.source_id, p.chunk_index) for p in ranked_desc
    }
    anchors = list(ranked_desc[: min(len(ranked_desc), max_anchors)])
    deltas = _priority_deltas(window)

    hot_lookup: dict[tuple[str, str, int], KnowledgeHit] = {
        (h.source_type, h.source_id, h.chunk_index): h for h in hot_hits
    }
    neighbor_hits: list[KnowledgeHit] = []
    requested_by_source: dict[tuple[str, str], set[int]] = {}
    for anchor in anchors:
        for delta in deltas:
            cand_idx = anchor.chunk_index + delta
            key = (anchor.source_type, anchor.source_id, cand_idx)
            if cand_idx < 0 or key in claimed_keys:
                continue
            if (hot_hit := hot_lookup.get(key)) is not None:
                neighbor_hits.append(hot_hit)
            elif not hot_hits:
                requested_by_source.setdefault((anchor.source_type, anchor.source_id), set()).add(
                    cand_idx
                )

    if requested_by_source and isinstance(knowledge_store, NeighborChunkProvider):
        fetch_requests = [
            (st, sid, tuple(sorted(indices))) for (st, sid), indices in requested_by_source.items()
        ]
        try:
            fetched = await execute_tool_safely(
                knowledge_store.fetch_neighbor_chunks,
                space_id=space_id,
                requests=fetch_requests,
            )
            neighbor_hits.extend(fetched)
        except (RuntimeError, OSError, TimeoutError, ValueError, TypeError) as exc:
            logger.warning("Neighbor chunk expansion skipped (%s)", type(exc).__name__)
            if not neighbor_hits:
                return tuple(ranked_desc)

    if not neighbor_hits:
        return tuple(ranked_desc)

    hit_by_key: dict[tuple[str, str, int], KnowledgeHit] = {
        (h.source_type, h.source_id, h.chunk_index): h for h in neighbor_hits
    }

    expanded: list[RankedPassage] = []
    for idx, passage in enumerate(ranked_desc):
        if idx >= max_anchors:
            expanded.append(passage)
            continue

        header, anchor_body = _extract_header_and_body(passage.content, passage.metadata)
        anchor_sec = str(passage.metadata.get("section") or "")
        accepted: dict[int, str] = {passage.chunk_index: anchor_body}

        for delta in deltas:
            # Require contiguous growth: +-2 is only considered if +-1 was accepted.
            if abs(delta) > 1:
                step_toward_zero = delta + 1 if delta < 0 else delta - 1
                if (passage.chunk_index + step_toward_zero) not in accepted:
                    continue
            cand_idx = passage.chunk_index + delta
            cand_key = (passage.source_type, passage.source_id, cand_idx)
            if cand_idx < 0 or cand_key in claimed_keys:
                continue
            nb_hit = hit_by_key.get(cand_key)
            if nb_hit is None:
                continue
            nb_sec = str(nb_hit.metadata.get("section") or "")
            if not _are_sections_compatible(anchor_sec, nb_sec):
                continue

            _, nb_body = _extract_header_and_body(nb_hit.content, nb_hit.metadata)
            if not nb_body:
                continue

            trial_map = {**accepted, cand_idx: nb_body}
            trial_bodies = [trial_map[k] for k in sorted(trial_map)]
            trial_text = (
                f"{header}{_stitch_bodies(trial_bodies)}"
                if header
                else _stitch_bodies(trial_bodies)
            )
            if estimate_tokens(trial_text) <= max_tokens:
                accepted[cand_idx] = nb_body
                claimed_keys.add(cand_key)

        if len(accepted) == 1:
            expanded.append(passage)
            continue

        ordered_indices = sorted(accepted)
        stitched_body = _stitch_bodies([accepted[i] for i in ordered_indices])
        merged_content = f"{header}{stitched_body}" if header else stitched_body
        updated_meta = {
            **passage.metadata,
            "raw_content": str(passage.metadata.get("raw_content") or anchor_body),
            "expanded_chunk_indices": ordered_indices,
        }
        expanded.append(
            passage.model_copy(
                update={
                    "content": merged_content,
                    "metadata": updated_meta,
                }
            )
        )

    return tuple(expanded)


__all__ = ["expand_neighbor_windows"]
