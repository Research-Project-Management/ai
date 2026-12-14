"""In-RAM Okapi BM25 scorer for hot-cached document chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Final

from ai.shared.contracts.knowledge import KnowledgeHit

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\w+")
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
        "do",
        "for",
        "from",
        "how",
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
        "what",
        "when",
        "which",
        "who",
        "why",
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


def _tokenize_bm25(text: str) -> list[str]:
    raw = _TOKEN_RE.findall(text.lower())
    if not raw:
        return []
    filtered = [tok for tok in raw if tok not in _STOPWORDS and (len(tok) > 1 or tok.isdigit())]
    return filtered if filtered else raw


def score_hot_chunks_bm25(
    queries: Sequence[str],
    hits: Sequence[KnowledgeHit],
    *,
    limit: int = 48,
    k1: float = 1.2,
    b: float = 0.75,
) -> list[list[KnowledgeHit]]:
    """Score in-memory hot chunks using true intra-working-set Okapi BM25 in < 5ms."""
    if not queries or not hits:
        return [[] for _ in queries]

    num_docs = len(hits)
    doc_tfs: list[Counter[str]] = []
    doc_lens: list[int] = []
    df: Counter[str] = Counter()

    for hit in hits:
        section = str(hit.metadata.get("section") or "")
        tokens = _tokenize_bm25(f"{hit.title} {section} {hit.content}")
        counts = Counter(tokens)
        doc_tfs.append(counts)
        doc_lens.append(len(tokens))
        for term in counts:
            df[term] += 1

    avg_dl = max(1.0, sum(doc_lens) / max(1, num_docs))
    batches: list[list[KnowledgeHit]] = []

    for query in queries:
        q_terms = list(dict.fromkeys(_tokenize_bm25(query)))
        scored: list[tuple[float, KnowledgeHit]] = []
        for idx, hit in enumerate(hits):
            tf_map = doc_tfs[idx]
            dl = max(1, doc_lens[idx])
            raw_score = 0.0
            for term in q_terms:
                tf = tf_map.get(term, 0)
                if tf <= 0:
                    continue
                n_qi = df.get(term, 0)
                idf = math.log(1.0 + (num_docs - n_qi + 0.5) / (n_qi + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                raw_score += idf * ((tf * (k1 + 1.0)) / max(1e-6, denom))
            if raw_score > 0.0:
                norm_score = min(0.99, raw_score / (raw_score + 2.0))
                scored.append((norm_score, hit.model_copy(update={"score": norm_score})))

        if scored:
            scored.sort(key=lambda item: item[0], reverse=True)
            batches.append([item[1] for item in scored[:limit]])
        else:
            # Preserve candidates when query terms differ lexically (e.g. Vietnamese query -> English PDF).
            batches.append([h.model_copy(update={"score": 0.15}) for h in hits[:limit]])

    return batches


__all__ = ["score_hot_chunks_bm25"]
