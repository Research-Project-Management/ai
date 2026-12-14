"""Unit tests for multi-query lexical triage matrix, OpenAlex citation impact, and diversity."""

from __future__ import annotations

from collections import Counter
from urllib.parse import urlparse

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from ai.agents.web_search.capabilities.fetch.ladder import UrlFetchLadder
from ai.agents.web_search.capabilities.ranking.deduplicator import deduplicate_hits
from ai.agents.web_search.capabilities.ranking.scorer import score_search_hit, score_search_hits
from ai.agents.web_search.capabilities.ranking.triage import curate_evidence_batch
from ai.agents.web_search.capabilities.search.contracts import (
    ProviderCategory,
    SearchHit,
    SearchQuery,
)
from ai.agents.web_search.capabilities.search.registry import SearchProviderRegistry
from ai.agents.web_search.capabilities.search.scholar import OpenAlexSearchProvider
from ai.agents.web_search.workflow.contracts import WebSearchAgentConfig
from ai.agents.web_search.workflow.nodes import WebSearchNodes


async def test_openalex_cited_by_count_projected_and_bounded_impact_bonus_applied() -> None:
    observed_select: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        observed_select.append(str(req.url.params.get("select") or ""))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W100",
                        "doi": "https://doi.org/10.1000/high-impact",
                        "title": "Sparse Attention Scaling Laws",
                        "publication_year": 2024,
                        "cited_by_count": 9999,
                        "authorships": [{"author": {"display_name": "Tri Dao"}}],
                        "primary_location": {
                            "landing_page_url": "https://proceedings.neurips.cc/paper/100"
                        },
                        "open_access": {"oa_url": "https://arxiv.org/pdf/2401.00100.pdf"},
                        "abstract_inverted_index": {
                            "Sparse": [0],
                            "attention": [1],
                            "scaling": [2],
                            "laws.": [3],
                        },
                        "ids": {},
                    },
                    {
                        "id": "https://openalex.org/W101",
                        "doi": "https://doi.org/10.1000/zero-impact",
                        "title": "Sparse Attention Scaling Laws",
                        "publication_year": 2024,
                        "cited_by_count": 0,
                        "authorships": [{"author": {"display_name": "Author B"}}],
                        "primary_location": {
                            "landing_page_url": "https://proceedings.neurips.cc/paper/101"
                        },
                        "open_access": {},
                        "abstract_inverted_index": {
                            "Sparse": [0],
                            "attention": [1],
                            "scaling": [2],
                            "laws.": [3],
                        },
                        "ids": {},
                    },
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        provider = OpenAlexSearchProvider(http_client=client)
        hits = await provider.search(
            SearchQuery(query="sparse attention scaling", category="scholar")
        )

    assert observed_select and "cited_by_count" in observed_select[0]
    assert len(hits) == 2
    assert hits[0].citation_count == 9999
    assert hits[1].citation_count == 0

    partial_query = "sparse attention transformer inference latency"
    high_score = score_search_hit(partial_query, hits[0])
    zero_score = score_search_hit(partial_query, hits[1])
    assert zero_score < 0.90
    assert round(high_score - zero_score, 4) == pytest.approx(0.08, abs=1e-3)

    # Bound check: 1,000,000 citations must still cap impact bonus at +0.08
    mega_cited = hits[0].model_copy(update={"citation_count": 1_000_000})
    assert score_search_hit(partial_query, mega_cited) == high_score

    # Deduplicator preserves citation_count when merging web + OpenAlex duplicate
    web_dup = SearchHit(
        provider="tavily",
        category="web",
        title="Sparse Attention",
        url="https://doi.org/10.1000/high-impact",
        snippet="Short web snippet",
        score=0.7,
    )
    merged = deduplicate_hits([web_dup, hits[0]])
    assert len(merged) == 1
    assert merged[0].citation_count == 9999


def test_bilingual_vietnamese_standalone_and_english_sub_queries_retain_scholar_papers() -> None:
    standalone_vi = (
        "So sánh cơ chế chú ý thưa và lượng tử hóa bộ nhớ đệm trong mô hình ngôn ngữ lớn"
    )
    sub_queries_en = (
        "sparse attention transformer inference latency",
        "KV cache quantization memory compression LLM",
    )
    active_queries = [standalone_vi, *sub_queries_en]

    oa_sparse = SearchHit(
        provider="openalex",
        category="scholar",
        title="Fast Sparse Attention for Long-Context Transformer Inference",
        url="https://doi.org/10.1145/sparse-2025",
        doi="10.1145/sparse-2025",
        snippet="Sparse attention cuts transformer inference latency by 3.2x.",
        content="We present a sparse attention kernel reducing transformer inference latency.",
        published_year=2025,
        citation_count=420,
        score=0.75,
    )
    oa_quant = SearchHit(
        provider="openalex",
        category="scholar",
        title="Sub-4-Bit KV Cache Quantization for Memory-Efficient LLM Serving",
        url="https://arxiv.org/abs/2501.04444",
        arxiv_id="2501.04444",
        snippet="KV cache quantization achieves 4x memory compression in LLM serving.",
        content="KV cache quantization enables large batch LLM memory compression with <0.2 perplexity loss.",
        published_year=2025,
        citation_count=185,
        score=0.75,
    )
    seo_farm_hits = [
        SearchHit(
            provider="searxng",
            category="web",
            title=f"Tổng hợp mô hình ngôn ngữ lớn phần {idx}",
            url=f"https://seo-farm.example.com/bai-viet-{idx}",
            snippet="Giới thiệu chung về mô hình ngôn ngữ lớn và bộ nhớ đệm cơ bản.",
            content="Bài viết tổng quan ngắn gọn về mô hình ngôn ngữ lớn và cơ chế chú ý thưa.",
            score=0.92 - idx * 0.01,
        )
        for idx in range(4)
    ]

    all_hits = [*seo_farm_hits, oa_sparse, oa_quant]
    vi_only_scores = dict(
        (h.url, sc) for h, sc in score_search_hits(standalone_vi, [oa_sparse, oa_quant])
    )
    matrix_scores = dict(
        (h.url, sc) for h, sc in score_search_hits(active_queries, [oa_sparse, oa_quant])
    )
    assert matrix_scores[oa_sparse.url] > vi_only_scores[oa_sparse.url] + 0.30
    assert matrix_scores[oa_quant.url] > vi_only_scores[oa_quant.url] + 0.30

    batch = curate_evidence_batch(
        query=standalone_vi,
        queries=active_queries,
        hits=all_hits,
        fetch_results=[],
        top_k=4,
        min_score=0.35,
    )

    curated_urls = {item.url for item in batch.ranked_desc}
    assert oa_sparse.url in curated_urls
    assert oa_quant.url in curated_urls

    domain_counts = Counter(
        (urlparse(item.url).hostname or "").lower() for item in batch.ranked_desc
    )
    assert domain_counts["seo-farm.example.com"] <= 2


def test_allowed_domains_and_seed_urls_exempt_from_max_per_domain_cap() -> None:
    docs_hits = [
        SearchHit(
            provider="tavily",
            category="web",
            title=f"PyTorch Inductor Guide {idx}",
            url=f"https://docs.pytorch.org/guide-{idx}",
            snippet="PyTorch compiler inductor fusion optimization.",
            content="Detailed PyTorch compiler inductor fusion optimization reference.",
            score=0.9 - idx * 0.05,
        )
        for idx in range(4)
    ]

    capped = curate_evidence_batch(
        query="PyTorch compiler inductor fusion",
        hits=docs_hits,
        fetch_results=[],
        top_k=4,
        min_score=0.1,
    )
    assert len(capped.ranked_desc) == 2

    allowed_exempt = curate_evidence_batch(
        query="PyTorch compiler inductor fusion",
        hits=docs_hits,
        fetch_results=[],
        allowed_domains=("pytorch.org",),
        top_k=4,
        min_score=0.1,
    )
    assert len(allowed_exempt.ranked_desc) == 4

    seed_exempt = curate_evidence_batch(
        query="PyTorch compiler inductor fusion",
        hits=docs_hits,
        fetch_results=[],
        seed_urls=("https://docs.pytorch.org/guide-0",),
        top_k=4,
        min_score=0.1,
    )
    assert len(seed_exempt.ranked_desc) == 4


async def test_web_search_nodes_execute_passes_bilingual_queries_and_enforces_diversity() -> None:
    class _BilingualStubProvider:
        @property
        def name(self) -> str:
            return "openalex"

        @property
        def category(self) -> ProviderCategory:
            return "scholar"

        async def search(self, query: SearchQuery) -> tuple[SearchHit, ...]:
            if "flashattention" in query.query.lower():
                return (
                    SearchHit(
                        provider="openalex",
                        category="scholar",
                        title="FlashAttention-2: Faster Attention with Better Parallelism",
                        url="https://arxiv.org/abs/2307.08691",
                        arxiv_id="2307.08691",
                        snippet="FlashAttention-2 reaches 72% model FLOPs utilization on A100.",
                        content="FlashAttention-2 partitions work across warps to cut shared memory traffic."
                        * 6,
                        published_year=2024,
                        citation_count=1450,
                        score=0.80,
                    ),
                )
            return tuple(
                SearchHit(
                    provider="searxng",
                    category="web",
                    title=f"Blog AI tổng hợp {idx}",
                    url=f"https://aggregator-blog.org/p-{idx}",
                    snippet="Tổng hợp kiến thức chú ý nhanh trong mô hình ngôn ngữ.",
                    content="Nội dung blog tổng hợp kiến thức chú ý nhanh trong mô hình ngôn ngữ."
                    * 6,
                    score=0.90 - idx * 0.02,
                )
                for idx in range(4)
            )

    nodes = WebSearchNodes(
        llm=RunnableLambda(lambda _: AIMessage(content="{}")),
        search_registry=SearchProviderRegistry([_BilingualStubProvider()]),
        fetch_ladder=UrlFetchLadder(),
        agent_config=WebSearchAgentConfig(top_k_evidence=4, min_relevance_score=0.40),
    )

    out = await nodes.execute_search_and_fetch(
        {
            "query": "Cơ chế chú ý nhanh đạt hiệu suất bao nhiêu trên A100?",
            "standalone_query": "Cơ chế chú ý nhanh hiệu suất A100",
            "planned_mode": "hybrid",
            "sub_queries": [
                "FlashAttention-2 A100 FLOPs utilization",
                "chú ý nhanh mô hình ngôn ngữ",
            ],
        },
        {},
    )

    urls = [item.url for item in out["ranked_desc"]]
    assert "https://arxiv.org/abs/2307.08691" in urls
    blog_count = sum(1 for u in urls if "aggregator-blog.org" in u)
    assert blog_count <= 2
