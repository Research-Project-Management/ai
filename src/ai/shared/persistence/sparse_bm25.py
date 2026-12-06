"""Text chunking and hashed sublinear-TF BM25 sparse vector helpers for Qdrant hybrid search."""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter

from qdrant_client import models

from ai.shared.contracts.knowledge import KnowledgeChunkInput

_TOKEN_RE = re.compile(r"\w+")
_SPARSE_BUCKETS = 2_000_003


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


def compute_sparse_vector(text: str) -> models.SparseVector:
    """Compute a hashed BM25-style sublinear TF sparse vector."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return models.SparseVector(indices=[], values=[])

    counts = Counter(tokens)
    buckets: dict[int, float] = {}
    for token, count in counts.items():
        bucket = zlib.crc32(token.encode("utf-8")) % _SPARSE_BUCKETS
        buckets[bucket] = buckets.get(bucket, 0.0) + (1.0 + math.log(count))

    ordered_indices = sorted(buckets.keys())
    return models.SparseVector(
        indices=ordered_indices,
        values=[buckets[idx] for idx in ordered_indices],
    )


__all__ = ["chunk_text", "compute_sparse_vector"]
