"""Text chunking and Okapi BM25 sparse vector helpers for Qdrant hybrid search (with native IDF)."""

from __future__ import annotations

import re
import zlib
from collections import Counter
from typing import Final

from qdrant_client import models

from ai.shared.contracts.knowledge import KnowledgeChunkInput

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\w+")
_SPARSE_BUCKETS: Final[int] = 2_000_003
_BM25_K1: Final[float] = 1.2
_BM25_B: Final[float] = 0.75
_BM25_AVG_DOC_LEN: Final[float] = 180.0
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
        "là",
        "và",
        "của",
        "trong",
        "cho",
        "các",
        "những",
        "một",
        "được",
        "có",
    }
)


def chunk_text(
    text: str,
    *,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[KnowledgeChunkInput]:
    """Split text into bounded overlapping chunks along natural boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [KnowledgeChunkInput(chunk_index=0, content=cleaned)]

    chunks: list[KnowledgeChunkInput] = []
    start = 0
    idx = 0
    total = len(cleaned)
    while start < total:
        end = min(total, start + max_chars)
        if end < total:
            split_newline = cleaned.rfind("\n", start + max_chars // 2, end)
            split_space = cleaned.rfind(" ", start + max_chars // 2, end)
            boundary = max(split_newline, split_space)
            if boundary > start:
                end = boundary

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(KnowledgeChunkInput(chunk_index=idx, content=piece))
            idx += 1

        if end >= total:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _filter_bm25_tokens(raw_tokens: list[str]) -> list[str]:
    filtered = [
        tok for tok in raw_tokens if tok not in _STOPWORDS and (len(tok) > 1 or tok.isdigit())
    ]
    return filtered if filtered else raw_tokens


def compute_sparse_vector(
    text: str,
    *,
    is_query: bool = False,
    k1: float = _BM25_K1,
    b: float = _BM25_B,
    avg_doc_len: float = _BM25_AVG_DOC_LEN,
) -> models.SparseVector:
    """Compute a hashed Okapi BM25 sparse vector paired with Qdrant `Modifier.IDF`.

    Documents receive length-normalized BM25 saturation weights:
        `tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))`
    Queries receive unit-saturated query term weights so Qdrant's native `Modifier.IDF`
    multiplies exact corpus IDF at query time (`sum(IDF(t) * TF_bm25(t, d))`).
    """
    raw_tokens = _TOKEN_RE.findall(text.lower())
    if not raw_tokens:
        return models.SparseVector(indices=[], values=[])

    tokens = _filter_bm25_tokens(raw_tokens)
    counts = Counter(tokens)
    doc_len = float(len(tokens))
    norm_denom = k1 * (1.0 - b + b * (doc_len / max(1.0, avg_doc_len)))

    buckets: dict[int, float] = {}
    for token, count in counts.items():
        bucket = zlib.crc32(token.encode("utf-8")) % _SPARSE_BUCKETS
        if is_query:
            weight = 1.0
        else:
            tf = float(count)
            weight = (tf * (k1 + 1.0)) / (tf + norm_denom)
        buckets[bucket] = buckets.get(bucket, 0.0) + round(weight, 6)

    ordered_indices = sorted(buckets.keys())
    return models.SparseVector(
        indices=ordered_indices,
        values=[buckets[idx] for idx in ordered_indices],
    )


__all__ = ["chunk_text", "compute_sparse_vector"]
