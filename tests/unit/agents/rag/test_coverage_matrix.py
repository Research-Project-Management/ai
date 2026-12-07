"""Unit tests for M x Q retrieval coverage matrix, stratified RRF, 2D quota, and verifier citations."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda

from ai.agents.rag.retrieval.contracts import RankedPassage, RetrievalQuery
from ai.agents.rag.retrieval.coverage_matrix import (
    RetrievalCoverageMatrix,
    select_quota_stratified_passages,
)
from ai.agents.rag.retrieval.engine import RetrievalEngine
from ai.agents.rag.retrieval.fusion import _fuse_rrf
from ai.agents.rag.workflow.contracts import RagAgentConfig
from ai.agents.rag.workflow.nodes import _merge_passages, build_rag_nodes
from ai.agents.rag.workflow.verifier import build_verifier
from ai.shared.contracts.knowledge import KnowledgeDocumentInput, KnowledgeHit


class _OrderedKnowledgeStore:
    def __init__(self, hits: Sequence[KnowledgeHit]) -> None:
        self._hits = list(hits)

    async def upsert(self, doc: KnowledgeDocumentInput) -> int:
        del doc
        return 0

    async def has_source(self, *, space_id: str, source_id: str) -> bool:
        del space_id, source_id
        return True

    async def search(
        self,
        *,
        space_id: str,
        query: str,
        limit: int = 5,
        source_types: Sequence[str] = (),
        source_ids: Sequence[str] = (),
    ) -> list[KnowledgeHit]:
        del space_id, query, source_types
        allowed = set(source_ids)
        filtered = [h for h in self._hits if not allowed or h.source_id in allowed]
        return filtered[:limit]

    async def delete_source(self, *, space_id: str, source_type: str, source_id: str) -> bool:
        del space_id, source_type, source_id
        return True

    async def delete_space(self, *, space_id: str) -> bool:
        del space_id
        return True


class _ScoreFromHitReranker:
    def __init__(self, score_by_key: dict[tuple[str, int], float]) -> None:
        self._score_by_key = score_by_key

    async def rerank(
        self,
        query: str,
        candidates: Sequence[KnowledgeHit],
        *,
        top_k: int,
    ) -> list[RankedPassage]:
        del query
        ranked = [
            RankedPassage.from_hit(
                hit,
                rerank_score=self._score_by_key[(hit.source_id, hit.chunk_index)],
            )
            for hit in candidates
        ]
        ranked.sort(key=lambda item: item.rerank_score, reverse=True)
        return ranked[:top_k]


def _make_passage(
    source_id: str,
    chunk_index: int,
    content: str,
    *,
    score: float,
    page: int | None = None,
    section: str = "",
) -> RankedPassage:
    meta = {"section": section} if section else {}
    return RankedPassage(
        source_id=source_id,
        source_type="file",
        title=source_id,
        content=content,
        rerank_score=score,
        retrieval_score=score,
        chunk_index=chunk_index,
        page=page,
        metadata=meta,
    )


def test_coverage_matrix_projects_covered_thin_and_missing_sources() -> None:
    passages = [
        _make_passage(
            "doc-a",
            0,
            "Sparse transformer routing architecture reduces FLOPs.",
            score=0.92,
            section="Architecture",
        ),
        _make_passage(
            "doc-a",
            1,
            "H100 latency benchmark reaches 3.8ms p99 throughput.",
            score=0.88,
            section="Experiments",
        ),
        _make_passage(
            "doc-b",
            0,
            "Quantized KV cache memory compression baseline.",
            score=0.76,
            section="Methods",
        ),
    ]
    matrix = RetrievalCoverageMatrix.from_passages(
        passages,
        scoped_source_ids=("doc-a", "doc-b", "doc-c"),
        sub_queries=(
            "sparse transformer architecture",
            "H100 latency benchmark",
            "quantized KV cache memory",
        ),
        min_chunks_per_scoped_doc=2,
    )

    assert matrix.covered_sources == ("doc-a",)
    assert matrix.thin_sources == ("doc-b",)
    assert matrix.missing_sources == ("doc-c",)
    row_by_id = {row.source_id: row for row in matrix.rows}
    assert row_by_id["doc-a"].covered_query_indices == (0, 1)
    assert row_by_id["doc-b"].covered_query_indices == (2,)
    assert row_by_id["doc-c"].chunk_count == 0


def test_quota_selector_diversifies_sections_and_sub_queries() -> None:
    candidates = [
        _make_passage(
            "doc-a",
            0,
            "Intro summary of sparse attention architecture.",
            score=0.95,
            page=1,
            section="Introduction",
        ),
        _make_passage(
            "doc-a",
            1,
            "Extended intro background on sparse attention architecture.",
            score=0.94,
            page=1,
            section="Introduction",
        ),
        _make_passage(
            "doc-a",
            2,
            "Ablation table showing H100 latency benchmark 4.1ms.",
            score=0.82,
            page=7,
            section="Experiments",
        ),
        _make_passage(
            "doc-b",
            0,
            "Short paper method overview.",
            score=0.60,
            page=1,
            section="Method",
        ),
        _make_passage(
            "doc-b",
            1,
            "Short paper latency evaluation results.",
            score=0.55,
            page=2,
            section="Results",
        ),
    ]
    selected = select_quota_stratified_passages(
        candidates,
        ("doc-a", "doc-b"),
        sub_queries=("sparse attention architecture", "H100 latency benchmark"),
        min_score=0.1,
        top_k=4,
        min_chunks_per_scoped_doc=2,
    )
    assert len(selected) == 4
    by_src = {
        src: [p.chunk_index for p in selected if p.source_id == src] for src in ("doc-a", "doc-b")
    }
    assert by_src["doc-b"] == [0, 1]
    assert 2 in by_src["doc-a"]


async def test_long_and_short_pdf_stratified_rrf_and_merge_preserve_short_pdf_quota() -> None:
    long_hits = [
        KnowledgeHit(
            source_id="long-pdf",
            source_type="file",
            title="60-Page Survey PDF",
            content=f"Long PDF detailed section chunk {idx} covering transformer scaling.",
            score=round(0.99 - idx * 0.008, 4),
            chunk_index=idx,
            page=(idx % 50) + 1,
            metadata={"section": f"Section {idx // 2}"},
        )
        for idx in range(50)
    ]
    short_hits = [
        KnowledgeHit(
            source_id="short-pdf",
            source_type="file",
            title="8-Page Short Paper PDF",
            content="Short PDF core method introducing dual-stage adapter.",
            score=0.32,
            chunk_index=0,
            page=2,
            metadata={"section": "Method"},
        ),
        KnowledgeHit(
            source_id="short-pdf",
            source_type="file",
            title="8-Page Short Paper PDF",
            content="Short PDF benchmark reporting 93.4% accuracy on test split.",
            score=0.30,
            chunk_index=1,
            page=6,
            metadata={"section": "Experiments"},
        ),
    ]
    all_hits = [*long_hits, *short_hits]

    unstratified = _fuse_rrf([all_hits], stratified=False)
    stratified = _fuse_rrf([all_hits], stratified=True)
    short_ranks_unstrat = [
        idx for idx, h in enumerate(unstratified, start=1) if h.source_id == "short-pdf"
    ]
    short_ranks_strat = [
        idx for idx, h in enumerate(stratified, start=1) if h.source_id == "short-pdf"
    ]
    assert short_ranks_unstrat == [51, 52]
    assert max(short_ranks_strat) <= 25

    score_map = {(h.source_id, h.chunk_index): h.score for h in all_hits}
    engine = RetrievalEngine(
        knowledge_store=_OrderedKnowledgeStore(all_hits),
        reranker=_ScoreFromHitReranker(score_map),
        candidate_pool_size=48,
        default_top_k=6,
        default_min_score=0.05,
        min_chunks_per_scoped_doc=2,
    )

    batch = await engine.retrieve(
        RetrievalQuery(
            space_id="sp-matrix",
            primary_query="compare transformer scaling with dual-stage adapter",
            expanded_queries=(
                "transformer scaling survey",
                "dual-stage adapter 93.4% accuracy",
            ),
            source_ids=("long-pdf", "short-pdf"),
        )
    )

    short_initial = [p for p in batch.ranked_desc if p.source_id == "short-pdf"]
    assert len(short_initial) >= 2
    assert len([p for p in batch.passages if p.source_id == "short-pdf"]) >= 2

    # Simulate CRAG Round 2 returning 10 high-scoring chunks exclusively from long-pdf
    round2_long = [
        _make_passage(
            "long-pdf",
            100 + idx,
            f"Round 2 follow-up chunk {idx} from long PDF.",
            score=0.995 - idx * 0.002,
            page=idx + 10,
            section=f"Followup {idx}",
        )
        for idx in range(10)
    ]
    merged = _merge_passages(
        list(batch.ranked_desc),
        round2_long,
        limit=8,
        source_ids=("long-pdf", "short-pdf"),
        sub_queries=("transformer scaling survey", "dual-stage adapter 93.4% accuracy"),
        min_chunks_per_scoped_doc=2,
    )
    assert len(merged) == 8
    assert len([p for p in merged if p.source_id == "short-pdf"]) >= 2

    # Also verify workflow `retrieve_passages` node preserves >= 2 short-pdf chunks on hop 2
    nodes = build_rag_nodes(
        llm=RunnableLambda(lambda _: AIMessage(content="{}")),
        retrieval_engine=engine,
        agent_config=RagAgentConfig(max_merged_passages=8),
    )
    hop2_state = await nodes["retrieve_passages"](
        {
            "query": "compare both PDFs",
            "standalone_query": "compare both PDFs",
            "space_id": "sp-matrix",
            "attempt": 2,
            "search_queries": ["transformer scaling survey"],
            "source_ids": ("long-pdf", "short-pdf"),
            "seen_passages": [*round2_long, *short_initial],
            "total_candidates": 52,
        },
        {},
    )
    hop2_short = [p for p in hop2_state["ranked_desc"] if p.source_id == "short-pdf"]
    assert len(hop2_short) >= 2


async def test_faithfulness_verifier_includes_cited_passage_beyond_max_grade_passages() -> None:
    passages = [
        _make_passage(
            f"doc-{idx}",
            idx,
            (
                "Short PDF Table 3 proves 96.7% exact-match accuracy on test set."
                if idx == 12
                else f"Background passage {idx} discussing unrelated baseline setup."
            ),
            score=round(0.98 - idx * 0.03, 4),
        )
        for idx in range(1, 16)
    ]
    captured_prompts: list[str] = []

    def _verifier_llm(inp: LanguageModelInput) -> AIMessage:
        user_text = ""
        if isinstance(inp, Sequence) and not isinstance(inp, str) and inp:
            last = inp[-1]
            user_text = str(last.content) if isinstance(last, BaseMessage) else str(last)
        captured_prompts.append(user_text)
        has_p12 = "[12]" in user_text and "96.7% exact-match accuracy" in user_text
        if has_p12:
            return AIMessage(content='{"faithful": true, "issues": [], "revised_answer": ""}')
        return AIMessage(
            content=(
                '{"faithful": false, "issues": ["Missing evidence for [[cite:12]]"], '
                '"revised_answer": "Cannot verify claim."}'
            )
        )

    verifier = build_verifier(
        RunnableLambda(_verifier_llm),
        RagAgentConfig(enable_faithfulness_check=True, max_grade_passages=5),
    )
    draft = (
        "Background setup is standard [[cite:1]], and Table 3 achieves 96.7% accuracy [[cite:12]]."
    )
    result = await verifier.verify(
        query="What accuracy does Table 3 achieve?",
        answer=draft,
        passages=passages,
        config={},
    )

    assert result.faithful is True
    assert result.answer == draft
    assert len(captured_prompts) == 1
    assert "[12] Short PDF Table 3 proves 96.7% exact-match accuracy" in captured_prompts[0]
