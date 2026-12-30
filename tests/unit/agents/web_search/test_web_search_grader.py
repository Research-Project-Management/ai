"""Unit tests for web_search CoverageGrader strategies and citation bounds sanitizer."""

from __future__ import annotations

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from ai.agents.web_search.capabilities.ranking.contracts import RankedWebEvidence
from ai.agents.web_search.workflow.contracts import CoverageVerdict, WebSearchAgentConfig
from ai.agents.web_search.workflow.grader import (
    HeuristicCoverageGrader,
    LlmCoverageGrader,
    build_coverage_grader,
)
from ai.agents.web_search.workflow.nodes.grade import run_grade
from ai.shared.citations.markers import sanitize_citation_markers


def _evidence(url: str, title: str, content: str) -> RankedWebEvidence:
    return RankedWebEvidence(
        source_id=url,
        canonical_id=url,
        url=url,
        title=title,
        content=content,
        snippet=content,
        score=0.9,
        channel="web",
        provider="test",
    )


def test_sanitize_citation_markers_strips_out_of_range_and_preserves_formatting() -> None:
    text, valid_count, phantom_count = sanitize_citation_markers(
        "Valid [[cite:1]] and bad [[cite:5]].",
        valid_indices=frozenset({1, 2}),
    )
    assert valid_count == 1
    assert phantom_count == 1
    assert "[[cite:1]]" in text

    assert "[[cite:5]]" not in text

    clean_text, clean_valid, clean_phantom = sanitize_citation_markers(
        "Only valid [[cite:1]].",
        valid_indices=frozenset({1}),
    )
    assert clean_valid == 1
    assert clean_phantom == 0
    assert clean_text == "Only valid [[cite:1]]."


async def test_provider_unavailable_with_no_evidence_abstains_without_llm_grader() -> None:
    class _ExplodingGrader:
        async def grade(self, **_: object) -> CoverageVerdict:
            raise AssertionError("grader must not run when every search provider failed")

    result = await run_grade(
        {
            "ranked_desc": [],
            "round_index": 1,
            "search_status": "provider_unavailable",
        },
        {},
        grader=_ExplodingGrader(),
        agent_config=WebSearchAgentConfig(),
    )

    assert result["abstain"] is True
    assert result["next_route"] == "synthesize"


async def test_coverage_grader_factory_and_fallback() -> None:
    dummy = RunnableLambda(lambda _: AIMessage(content="{}"))
    h = build_coverage_grader(dummy, WebSearchAgentConfig(enable_semantic_grading=False))
    assert isinstance(h, HeuristicCoverageGrader)

    s = build_coverage_grader(dummy, WebSearchAgentConfig(enable_semantic_grading=True))
    assert isinstance(s, LlmCoverageGrader)

    def _gap_llm(inp: LanguageModelInput) -> AIMessage:
        del inp
        return AIMessage(
            content=(
                '{"sufficient": false, "missing": "Need benchmark table from arXiv paper", '
                '"follow_up_queries": ["arXiv 2401.15884 table 1 results"]}'
            )
        )

    grader = LlmCoverageGrader(llm=RunnableLambda(_gap_llm), max_queries=2)
    ev = [_evidence("https://arxiv.org/abs/2401.15884", "CRAG", "Only abstract shown.")]
    verdict = await grader.grade(
        query="CRAG Table 1 accuracy", evidence=ev, round_index=1, config={}
    )
    assert verdict.sufficient is False
    assert "table" in verdict.missing.lower()
    assert verdict.follow_up_queries == ("arXiv 2401.15884 table 1 results",)

    def _err_llm(inp: LanguageModelInput) -> AIMessage:
        del inp
        raise RuntimeError("upstream timeout")

    fb_grader = LlmCoverageGrader(
        llm=RunnableLambda(_err_llm),
        fallback=HeuristicCoverageGrader(min_evidence_count=1),
    )
    fb_r1 = await fb_grader.grade(query="Any", evidence=ev, round_index=1, config={})
    assert fb_r1.sufficient is True
    fb_r2 = await fb_grader.grade(query="Any", evidence=ev, round_index=2, config={})
    assert fb_r2.sufficient is True

    bad_json_grader = LlmCoverageGrader(
        llm=RunnableLambda(lambda _: AIMessage(content="not-valid-json")),
        fallback=HeuristicCoverageGrader(min_evidence_count=1),
    )
    bad_r1 = await bad_json_grader.grade(query="Any", evidence=ev, round_index=1, config={})
    assert bad_r1.sufficient is True

    strict_fb_grader = LlmCoverageGrader(
        llm=RunnableLambda(_err_llm),
        fallback=HeuristicCoverageGrader(min_evidence_count=2),
    )
    strict_r1 = await strict_fb_grader.grade(query="Any", evidence=ev, round_index=1, config={})
    assert strict_r1.sufficient is False


async def test_partial_coverage_after_max_rounds_synthesizes_with_caveats_instead_of_abstaining() -> (
    None
):
    from langchain_core.messages import BaseMessage

    from ai.agents.web_search.capabilities.fetch.ladder import UrlFetchLadder
    from ai.agents.web_search.capabilities.search.registry import SearchProviderRegistry
    from ai.agents.web_search.workflow.nodes.suite import WebSearchNodes

    captured_sys: list[str] = []
    captured_user: list[str] = []

    def _llm(inp: LanguageModelInput) -> AIMessage:
        msgs: list[BaseMessage] = list(inp)
        sys_text = str(msgs[0].content)
        user_text = str(msgs[-1].content)
        if "strict web evidence coverage grader" in sys_text:
            return AIMessage(
                content=(
                    '{"sufficient": false, "missing": "Exact H200 FP8 throughput metric missing", '
                    '"follow_up_queries": ["H200 FP8 throughput"]}'
                )
            )
        captured_sys.append(sys_text)
        captured_user.append(user_text)
        return AIMessage(
            content=(
                "FlashAttention-3 reaches high H100 utilization [[cite:1]], though exact H200 "
                "FP8 throughput remains unverified."
            )
        )

    ev = [
        _evidence(
            "https://arxiv.org/abs/2407.08608",
            "FlashAttention-3",
            "FlashAttention-3 achieves 75% H100 utilization.",
        )
    ]
    nodes = WebSearchNodes(
        llm=RunnableLambda(_llm),
        search_registry=SearchProviderRegistry(),
        fetch_ladder=UrlFetchLadder(),
        agent_config=WebSearchAgentConfig(max_rounds=2, enable_semantic_grading=True),
    )

    eval_partial = await nodes.grade(
        {
            "query": "Compare FlashAttention-3 on H100 and H200",
            "round_index": 2,
            "ranked_desc": ev,
        },
        {},
    )
    assert eval_partial["abstain"] is False
    assert eval_partial["next_route"] == "synthesize"
    assert "H200" in eval_partial["missing_info"]

    synth_partial = await nodes.synthesize(
        {
            "query": "Compare FlashAttention-3 on H100 and H200",
            "repacked_evidence": ev,
            "ranked_desc": ev,
            "abstain": eval_partial["abstain"],
            "missing_info": eval_partial["missing_info"],
        },
        {},
    )
    assert synth_partial["abstain"] is False
    assert len(synth_partial["citations"]) == 1
    assert "Partial Coverage Caveat" in captured_sys[0]
    assert "Exact H200 FP8 throughput metric missing" in captured_user[0]

    eval_empty = await nodes.grade(
        {
            "query": "Obscure unindexed topic",
            "round_index": 2,
            "ranked_desc": [],
        },
        {},
    )
    assert eval_empty["abstain"] is True


def test_extract_relevant_spans_keeps_late_matching_paragraph() -> None:
    from ai.agents.web_search.capabilities.ranking.sanitizer import (
        extract_relevant_spans,
    )

    lead = "Intro overview of the benchmark suite."
    filler = "\n\n".join(f"Unrelated boilerplate paragraph number {i}." * 8 for i in range(12))
    target = "Final Table: TitanEngine achieves 4.2ms p99 latency on H100 GPUs."
    long_doc = f"{lead}\n\n{filler}\n\n{target}"

    selected = extract_relevant_spans(
        long_doc,
        "TitanEngine p99 latency H100",
        max_chars=500,
    )
    assert "Intro overview" in selected
    assert "4.2ms p99 latency" in selected
    assert len(selected) <= 503


async def test_reader_api_fetch_stage_blocks_ssrf_and_fetches_public_url() -> None:
    import httpx

    from ai.agents.web_search.capabilities.fetch.contracts import FetchRequest
    from ai.agents.web_search.capabilities.fetch.reader_stage import ReaderApiFetchStage

    def _fake_dns(_host: str) -> list[str]:
        return ["93.184.216.34"]

    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, text=f"# Rendered\nFetched {req.url}")
    )
    async with httpx.AsyncClient(transport=transport) as client:
        stage = ReaderApiFetchStage(
            base_url="https://r.jina.ai",
            dns_resolver=_fake_dns,
            http_client=client,
        )
        blocked = await stage.try_fetch(FetchRequest(url="http://127.0.0.1/secret"))
        assert blocked is not None
        assert blocked.is_blocked is True

        ok = await stage.try_fetch(FetchRequest(url="https://example.com/spa-page"))
        assert ok is not None
        assert ok.is_blocked is False
        assert ok.stage_resolved == "reader_api"
        assert "# Rendered" in ok.markdown


def test_extract_urls_promotes_bare_arxiv_and_doi_to_canonical_seed_urls() -> None:
    from ai.agents.web_search.capabilities.fetch.extractor import extract_urls_from_text

    urls = extract_urls_from_text(
        "Read arXiv:1706.03762 and DOI 10.1145/1571941.1572114 for background."
    )
    assert "https://arxiv.org/abs/1706.03762" in urls
    assert "https://doi.org/10.1145/1571941.1572114" in urls
