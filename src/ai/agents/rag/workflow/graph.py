"""Subgraph compiler and Root Orchestrator AgentSpec adapter for `rag_agent`."""

from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ai.agents.rag.ingestion.lazy_indexer import LazyPdfIndexer
from ai.agents.rag.retrieval.engine import RetrievalEngine
from ai.agents.rag.retrieval.reader_context import hydrate_and_extract_reader_context
from ai.agents.rag.workflow.contracts import RagAgentConfig
from ai.agents.rag.workflow.grader import EvidenceGrader
from ai.agents.rag.workflow.nodes import build_rag_nodes
from ai.agents.rag.workflow.response_cache import RagResponseCache
from ai.agents.rag.workflow.state import RagState
from ai.agents.rag.workflow.verifier import AnswerVerifier
from ai.shared.contracts.agent_spec import AgentOutput, AgentSpec, RootState
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.sources import collect_rag_source_ids, parse_attached_sources
from ai.shared.llm.factory import ChatRunnable
from ai.shared.workflow.turn import latest_query, recent_tail


def build_rag_subgraph(
    llm: ChatRunnable,
    retrieval_engine: RetrievalEngine,
    *,
    config: RagAgentConfig | None = None,
    grader: EvidenceGrader | None = None,
    verifier: AnswerVerifier | None = None,
) -> CompiledStateGraph:
    """Compile the 4-node Corrective Hybrid RAG StateGraph."""
    cfg = config or RagAgentConfig()
    nodes = build_rag_nodes(
        llm=llm,
        retrieval_engine=retrieval_engine,
        agent_config=cfg,
        grader=grader,
        verifier=verifier,
    )

    def _route_after_eval(state: RagState) -> str:
        return state.get("next_route", "answer")

    builder = StateGraph(RagState)
    builder.add_node("transform_query", nodes["transform_query"])
    builder.add_node("retrieve_passages", nodes["retrieve_passages"])
    builder.add_node("evaluate_crag", nodes["evaluate_crag"])
    builder.add_node("generate_answer", nodes["generate_answer"])

    builder.add_edge(START, "transform_query")
    builder.add_edge("transform_query", "retrieve_passages")
    builder.add_edge("retrieve_passages", "evaluate_crag")
    builder.add_conditional_edges(
        "evaluate_crag",
        _route_after_eval,
        {"retry": "transform_query", "answer": "generate_answer"},
    )
    builder.add_edge("generate_answer", END)
    return builder.compile()


async def _resolve_source_scope(
    *,
    space_id: str,
    context: dict[str, Any],
    configurable: dict[str, Any],
    lazy_indexer: LazyPdfIndexer | None,
) -> tuple[tuple[str, ...], dict[str, Any], bool]:
    """Resolve scoped source IDs, running lazy PDF indexing for attached sources when configured."""
    raw_doc_ids = tuple(
        str(item).strip()
        for item in (configurable.get("document_ids") or context.get("document_ids") or ())
        if str(item).strip()
    )
    attached = parse_attached_sources(context.get("attached_sources"))
    if not attached:
        return raw_doc_ids, {}, False

    lazy_report_artifacts: dict[str, Any] = {}
    if lazy_indexer is not None:
        report = await lazy_indexer.ensure_indexed(space_id=space_id, sources=attached)
        source_ids = report.resolve_source_ids(attached, raw_doc_ids)
        lazy_report_artifacts = report.to_artifacts()
    else:
        source_ids = collect_rag_source_ids(attached, raw_doc_ids)

    return source_ids, lazy_report_artifacts, not bool(source_ids)


def _extract_raw_user_query(state: RootState, fallback: str) -> str:
    """Extract the latest raw HumanMessage text so router paraphrasing does not defeat L2 cache."""
    for msg in reversed(list(state.get("messages") or ())):
        if isinstance(msg, HumanMessage):
            raw = msg.content
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return fallback


def build_rag_agent_spec(
    llm: ChatRunnable,
    retrieval_engine: RetrievalEngine,
    *,
    config: RagAgentConfig | None = None,
    lazy_indexer: LazyPdfIndexer | None = None,
    grader: EvidenceGrader | None = None,
    verifier: AnswerVerifier | None = None,
    response_cache: RagResponseCache | None = None,
) -> AgentSpec:
    """Build the pluggable `rag_agent` AgentSpec backed by its isolated CRAG subgraph."""
    cfg = config or RagAgentConfig()
    subgraph = build_rag_subgraph(
        llm,
        retrieval_engine,
        config=cfg,
        grader=grader,
        verifier=verifier,
    )

    async def _run_rag_agent(state: RootState, run_config: RunnableConfig) -> AgentOutput:
        configurable: dict[str, Any] = dict(run_config.get("configurable") or {})
        context: dict[str, Any] = dict(state.get("context") or {})

        space_id = str(configurable.get("space_id") or context.get("space_id") or "").strip()
        if not space_id:
            raise ValueError(
                "rag_agent requires a non-empty space_id in RunnableConfig.configurable"
            )

        query = latest_query(state)
        if not query:
            return AgentOutput(
                agent="rag_agent",
                content="Câu hỏi trống, không thể truy xuất tài liệu.",
                status="error",
                error="empty query",
            )

        attached = parse_attached_sources(context.get("attached_sources"))
        hydration = await hydrate_and_extract_reader_context(
            context,
            space_id=space_id,
            query=query,
            attached_sources=attached,
            source_chunk_cache=retrieval_engine.source_chunk_cache,
        )

        slice_sources = tuple(
            str(s).strip() for s in (state.get("active_source_ids") or ()) if str(s).strip()
        )
        source_ids, lazy_report_artifacts, attached_empty = await _resolve_source_scope(
            space_id=space_id,
            context=context,
            configurable=configurable,
            lazy_indexer=lazy_indexer,
        )
        if hydration.warm_source_ids:
            source_ids = tuple(dict.fromkeys((*source_ids, *hydration.warm_source_ids)))
            attached_empty = False
        if slice_sources:
            source_ids = slice_sources
            attached_empty = False
        if attached_empty and not hydration.viewport_passages:
            return AgentOutput(
                agent="rag_agent",
                content=(
                    "Các tài liệu được đính kèm hiện chưa có toàn văn PDF được index trong kho tri thức "
                    "(hoặc chỉ có metadata/ghi chú). Hãy thử hỏi về thông tin thư mục, trích dẫn hoặc ghi chú."
                ),
                status="ok",
                artifacts={"abstained": True, **lazy_report_artifacts},
                is_final=True,
            )

        raw_source_types = context.get("source_types") or ()
        source_types = tuple(str(item).strip() for item in raw_source_types if str(item).strip())

        tail = recent_tail(list(state.get("messages") or ()))
        cache_query = _extract_raw_user_query(state, query)
        if response_cache is not None and not tail and not hydration.viewport_passages:
            cached = await response_cache.get(
                space_id=space_id,
                query=cache_query,
                source_ids=source_ids,
                source_types=source_types,
            )
            if cached is not None:
                return cached

        scoped_source_titles = tuple(
            src.title.strip() for src in attached if src.title and src.title.strip()
        )
        source_title_map = {
            sid: src.title.strip()
            for src in attached
            if (sid := src.effective_source_id) and src.title and src.title.strip()
        }
        sub_input: RagState = {
            "query": query,
            "conversation_tail": tail,
            "space_id": space_id,
            "source_ids": source_ids,
            "source_types": source_types,
            "scoped_source_titles": scoped_source_titles,
            "source_title_map": source_title_map,
            "viewport_passages": list(hydration.viewport_passages),
            "supervisor_delegated": bool(state.get("supervisor_delegated")),
            "attempt": 0,
        }
        result = await subgraph.ainvoke(sub_input, config=run_config)
        raw_usage = result.get("usage")
        abstained = bool(result.get("abstain", False))
        crag_verdict = str(result.get("crag_verdict") or ("incorrect" if abstained else "correct"))
        faithfulness_issues = list(result.get("faithfulness_issues") or ())
        missing_info = str(result.get("missing_info") or "")
        unresolved = (missing_info,) if (abstained and missing_info) else ()
        escalate_to_web = abstained or crag_verdict == "incorrect"
        output = AgentOutput(
            agent="rag_agent",
            task_id=str(state.get("active_task_id") or ""),
            content=str(result.get("final_answer") or ""),
            status="ok",
            citations=tuple(result.get("citations") or ()),
            artifacts={
                "abstained": abstained,
                "crag_verdict": crag_verdict,
                "escalate_to_web": escalate_to_web,
                "low_evidence": abstained or crag_verdict == "incorrect",
                "missing_info": missing_info,
                "unresolved_questions": unresolved,
                "complexity": str(result.get("complexity") or "simple"),
                "verified": bool(result.get("verified", True)),
                **({"faithfulness_issues": faithfulness_issues} if faithfulness_issues else {}),
                "attempts": int(result.get("attempt", 1)),
                "total_candidates": int(result.get("total_candidates", 0)),
                **lazy_report_artifacts,
            },
            usage=raw_usage if isinstance(raw_usage, RunUsage) else RunUsage(),
            is_final=not bool(unresolved),
        )
        if response_cache is not None and not tail and not hydration.viewport_passages:
            await response_cache.set(
                space_id=space_id,
                query=cache_query,
                source_ids=source_ids,
                source_types=source_types,
                output=output,
            )
        return output

    return AgentSpec(
        name="rag_agent",
        description=(
            "Searches and answers questions grounded in uploaded documents, PDFs, DOCX files, "
            "and Markdown notes inside the current Space with inline citations."
        ),
        handler=_run_rag_agent,
        capabilities=("hybrid_search", "rerank", "crag", "grounded_citations"),
        timeout_seconds=cfg.timeout_seconds,
    )
