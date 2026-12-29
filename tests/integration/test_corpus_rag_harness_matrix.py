"""Integration invariant for the corpus-backed RAG harness matrix."""

from __future__ import annotations

import pytest
from evals.ablation.corpus_rag_matrix import run_matrix


@pytest.mark.asyncio
async def test_corpus_matrix_separates_harness_sensitive_failure_modes() -> None:
    rows = await run_matrix(trials=1)

    assert len(rows) == 10
    bare = [row for row in rows if row["profile"] == "bare"]
    full = [row for row in rows if row["profile"] == "full"]
    assert {row["case"] for row in bare} == {
        "handoff",
        "provenance",
        "airgap",
        "recovery",
        "completion",
    }
    assert all(row["passed"] is False for row in bare)
    assert all(row["passed"] is True for row in full)
    assert all(row["source_available"] is True for row in rows)
    assert all(row["retrieval_hit"] is True for row in full)
