"""Temporal query-intent detection and Bi-Temporal recency/lifecycle scoring math."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Final

from ai.agents.rag.capabilities.retrieval.contracts import RankedPassage
from ai.shared.contracts.knowledge import KnowledgeHit

_TIMELINE_DIGEST_BOOST: Final[float] = 1.35
_SUPERSEDED_DECAY: Final[float] = 0.65
_ACTIVE_BASE_BOOST: Final[float] = 1.20
_RECENCY_MAX_BONUS: Final[float] = 0.15
_POLICY_SOURCE_BONUS: Final[float] = 0.10

_CURRENT_STATE_CUES: tuple[str, ...] = (
    "hiện tại",
    "mới nhất",
    "đang áp dụng",
    "hiện hành",
    "tính đến",
    "hiện nay",
    "bây giờ",
    "latest",
    "current",
    "currently",
    "as of now",
)
_TIMELINE_CUES: tuple[str, ...] = (
    "trình tự",
    "lịch sử",
    "trước khi",
    "so sánh",
    "từ tháng",
    "qua các",
    "tiến hóa",
    "ban đầu",
    "timeline",
    "history",
    "progression",
    "evolution",
)
_SYNTHESIS_TIMELINE_CUES: tuple[str, ...] = (
    *_TIMELINE_CUES,
    "xu hướng",
    "tổng hợp",
    "diễn biến",
    "các mốc",
    "trend",
    "across",
    "quarter",
)
_OVERVIEW_CUES: tuple[str, ...] = (
    "tóm tắt",
    "tổng quan",
    "đóng góp chính",
    "cấu trúc bài",
    "nội dung chính",
    "ý chính",
    "summarize",
    "summary",
    "overview",
    "main contributions",
    "key takeaways",
    "paper structure",
    "outline",
)


def _compile_cue_pattern(cues: Sequence[str]) -> re.Pattern[str]:
    return re.compile(
        r"\b(?:" + "|".join(re.escape(cue) for cue in cues) + r")\b",
        re.IGNORECASE,
    )


_CURRENT_STATE_CUE_RE: Final[re.Pattern[str]] = _compile_cue_pattern(_CURRENT_STATE_CUES)
_TIMELINE_CUE_RE: Final[re.Pattern[str]] = _compile_cue_pattern(_TIMELINE_CUES)
_SYNTHESIS_TIMELINE_CUE_RE: Final[re.Pattern[str]] = _compile_cue_pattern(_SYNTHESIS_TIMELINE_CUES)
_OVERVIEW_CUE_RE: Final[re.Pattern[str]] = _compile_cue_pattern(_OVERVIEW_CUES)


def _is_overview_query(query: str) -> bool:
    """Return True when query requests a full-document summary, outline, or main contributions."""
    return bool(_OVERVIEW_CUE_RE.search(query))


def _is_current_state_query(query: str) -> bool:
    """Return True when query asks for latest active truth rather than full timeline history."""
    has_current = bool(_CURRENT_STATE_CUE_RE.search(query))
    has_timeline = bool(_TIMELINE_CUE_RE.search(query))
    return has_current and not has_timeline


def _is_timeline_query(query: str) -> bool:
    """Return True when query synthesizes trends, sequences, or cross-quarter evolution."""
    return bool(_SYNTHESIS_TIMELINE_CUE_RE.search(query))


def _parse_valid_ts(metadata: Mapping[str, Any]) -> float | None:
    raw = metadata.get("valid_from") or metadata.get("effective_at")
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        text = f"{text}T00:00:00+00:00"
    elif text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        # Malformed ISO-8601 date string in metadata; treat timestamp as absent.
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _temporal_bounds(items: Sequence[KnowledgeHit | RankedPassage]) -> tuple[float, float]:
    timestamps = [ts for item in items if (ts := _parse_valid_ts(item.metadata)) is not None]
    if not timestamps:
        return 0.0, 0.0
    return min(timestamps), max(timestamps)


def _temporal_multiplier(
    *,
    metadata: Mapping[str, Any],
    source_type: str,
    min_ts: float,
    max_ts: float,
    is_current_query: bool = True,
    is_timeline_query: bool = False,
) -> float:
    if not is_current_query:
        if is_timeline_query and source_type == "timeline_digest":
            return _TIMELINE_DIGEST_BOOST
        return 1.0

    lifecycle = str(metadata.get("lifecycle_status") or "active").lower()
    if lifecycle in {"superseded", "archived"}:
        return _SUPERSEDED_DECAY

    recency_bonus = 0.0
    ts = _parse_valid_ts(metadata)
    if ts is not None and max_ts > min_ts:
        recency_bonus = _RECENCY_MAX_BONUS * ((ts - min_ts) / (max_ts - min_ts))
    policy_bonus = _POLICY_SOURCE_BONUS if source_type == "policy" else 0.0
    return _ACTIVE_BASE_BOOST + recency_bonus + policy_bonus


def _apply_temporal_adjustment(
    items: Sequence[RankedPassage],
    *,
    is_current_query: bool,
    is_timeline_query: bool = False,
) -> list[RankedPassage]:
    """Adjust reranked passage scores for current-state superseding or timeline digests."""
    if (not is_current_query and not is_timeline_query) or not items:
        return list(items)
    min_ts, max_ts = _temporal_bounds(items)
    adjusted: list[RankedPassage] = [
        item.model_copy(
            update={
                "rerank_score": round(
                    item.rerank_score
                    * _temporal_multiplier(
                        metadata=item.metadata,
                        source_type=item.source_type,
                        min_ts=min_ts,
                        max_ts=max_ts,
                        is_current_query=is_current_query,
                        is_timeline_query=is_timeline_query,
                    ),
                    6,
                )
            }
        )
        for item in items
    ]
    adjusted.sort(key=lambda item: item.rerank_score, reverse=True)
    return adjusted


__all__ = [
    "_apply_temporal_adjustment",
    "_is_current_state_query",
    "_is_overview_query",
    "_is_timeline_query",
]
