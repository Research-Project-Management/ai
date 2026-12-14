"""RAG-specific Redis versioning re-exports backed by shared corpus SSOT."""

from __future__ import annotations

from ai.shared.resilience.corpus import (
    CORPUS_VERSION_PREFIX,
    bump_corpus_version,
    corpus_version_key,
    read_corpus_version,
)

__all__ = [
    "CORPUS_VERSION_PREFIX",
    "bump_corpus_version",
    "corpus_version_key",
    "read_corpus_version",
]
