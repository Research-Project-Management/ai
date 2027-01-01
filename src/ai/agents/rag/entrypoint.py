"""External adapter exposing the RAG workflow as a shared agent definition."""

import asyncio
import logging
from typing import Any, cast

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ai.agent_runtime.workflow.turn import latest_query, recent_tail
from ai.agents.rag.cache.port import ResponseCache
from ai.agents.rag.capabilities.ingestion.lazy_indexer import LazyPdfIndexer
from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine
from ai.agents.rag.capabilities.retrieval.reader_context import (
    hydrate_and_extract_reader_context,
    is_local_reader_question,
)
from ai.agents.rag.manifest import AGENT_CAPABILITIES, AGENT_DESCRIPTION, AGENT_NAME
from ai.agents.rag.workflow.contracts import ABSTENTION_RESPONSE, RagAgentConfig
from ai.agents.rag.workflow.graph import build_rag_graph
from ai.agents.rag.workflow.policies.grading import EvidenceGrader
from ai.agents.rag.workflow.policies.verification import AnswerVerifier
from ai.agents.rag.workflow.state import RagState
from ai.orchestrator.governance.grounding_policy import (
    GroundingStatus,
    resolve_answer_outcome,
    resolve_release_decision,
)
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.identity.space import resolve_agent_space
from ai.shared.contracts.research import Evidence, EvidenceSet, Finding
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.sources import collect_rag_source_ids, parse_attached_sources
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.factory import ChatRunnable
from ai.shared.resilience.timeout.propagation import attach_budget, remaining_seconds

_LOGGER = logging.getLogger(__name__)


async def resolve_source_scope(
    *,
    space_id: str,
    context: dict[str, Any],
    configurable: dict[str, Any],
    lazy_indexer: LazyPdfIndexer | None,
) -> tuple[tuple[str, ...], dict[str, Any], bool]:
    """Resolve scoped source IDs and lazily index attached sources when configured."""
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


def extract_raw_user_query(state: WorkflowState, fallback: str) -> str:
    """Extract the raw user query so preparation does not defeat response caching."""
    for msg in reversed(list(state.get("messages") or ())):
        if isinstance(msg, HumanMessage):
            raw = msg.content
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return fallback


def build_rag_agent_definition(
    llm: ChatRunnable,
    retrieval_engine: RetrievalEngine,
    *,
    config: RagAgentConfig | None = None,
    lazy_indexer: LazyPdfIndexer | None = None,
    grader: EvidenceGrader | None = None,
    verifier: AnswerVerifier | None = None,
    response_cache: ResponseCache | None = None,
) -> AgentDefinition:
    """Build the shared agent adapter backed by the isolated RAG graph."""
    cfg = config or RagAgentConfig()
    graph = build_rag_graph(
        llm,
        retrieval_engine,
        config=cfg,
        grader=grader,
        verifier=verifier,
    )

    async def run_rag_agent(state: WorkflowState, run_config: RunnableConfig) -> AgentResult:
        configurable: dict[str, Any] = dict(run_config.get("configurable") or {})
        context: dict[str, Any] = dict(state.get("context") or {})
        scope = resolve_agent_space(configurable, context)
        space_id = scope.space_id

        query = latest_query(state)
        if not query:
            return AgentResult(
                agent=AGENT_NAME,
                content="Câu hỏi trống, không thể truy xuất tài liệu.",
                status="error",
                stop_reason="error",
                error_source="internal",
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
        local_reader_fast_path = bool(
            hydration.viewport_passages and is_local_reader_question(query)
        )
        source_ids, lazy_report_artifacts, attached_empty = await resolve_source_scope(
            space_id=space_id,
            context=context,
            configurable=configurable,
            lazy_indexer=lazy_indexer,
        )
        if hydration.warm_source_ids:
            source_ids = tuple(dict.fromkeys((*source_ids, *hydration.warm_source_ids)))
            attached_empty = False
        active_source_ids = tuple(
            str(item).strip()
            for item in (state.get("active_source_ids") or ())
            if str(item).strip()
        )
        if active_source_ids:
            source_ids = active_source_ids
            attached_empty = False
        if (
            context.get("corpus_ready") is False
            and not source_ids
            and not hydration.viewport_passages
        ):
            missing = "Space corpus is empty or has not been indexed"
            return AgentResult(
                agent=AGENT_NAME,
                content=ABSTENTION_RESPONSE,
                status="ok",
                artifacts={
                    "abstained": True,
                    "answer_outcome": "insufficient",
                    "evidence_verdict": "insufficient",
                    "release_decision": "abstain",
                    "corpus_ready": False,
                    "missing_info": missing,
                },
                evidence_set=EvidenceSet(
                    task_id=str(state.get("active_task_id") or "rag:turn"),
                    status="insufficient",
                    items=(),
                    missing=(missing,),
                ),
                is_final=True,
            )
        if attached_empty and not hydration.viewport_passages:
            return AgentResult(
                agent=AGENT_NAME,
                content=(
                    "Các tài liệu được đính kèm hiện chưa có toàn văn PDF được index trong kho tri thức "
                    "(hoặc chỉ có metadata/ghi chú). Hãy thử hỏi về thông tin thư mục, trích dẫn hoặc ghi chú."
                ),
                status="ok",
                artifacts={
                    "abstained": True,
                    "answer_outcome": "insufficient",
                    **lazy_report_artifacts,
                },
                is_final=True,
            )

        source_types = tuple(
            str(item).strip() for item in (context.get("source_types") or ()) if str(item).strip()
        )
        tail = recent_tail(list(state.get("messages") or ()))
        cache_query = extract_raw_user_query(state, query)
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
            source.title.strip() for source in attached if source.title and source.title.strip()
        )
        source_title_map = {
            source_id: source.title.strip()
            for source in attached
            if (source_id := source.effective_source_id) and source.title and source.title.strip()
        }
        graph_input: RagState = {
            "query": query,
            "conversation_tail": tail,
            "space_id": space_id,
            "space_type": scope.space_type,
            "source_ids": source_ids,
            "source_types": source_types,
            "scoped_source_titles": scoped_source_titles,
            "source_title_map": source_title_map,
            "viewport_passages": list(hydration.viewport_passages),
            "query_prepared": bool(state.get("planner_delegated")) or local_reader_fast_path,
            "local_reader_fast_path": local_reader_fast_path,
            "attempt": 0,
        }
        workflow_timeout = cfg.timeout_seconds
        try:
            parent_remaining = remaining_seconds(run_config)
            if parent_remaining is not None:
                workflow_timeout = min(workflow_timeout, parent_remaining)
            graph_config = attach_budget(run_config, workflow_timeout)
            result = await asyncio.wait_for(
                graph.ainvoke(graph_input, config=graph_config),
                timeout=workflow_timeout,
            )
        except TimeoutError:
            _LOGGER.warning(
                "RAG workflow deadline exceeded for space=%s after %.1fs",
                space_id,
                workflow_timeout,
            )
            return AgentResult(
                agent=AGENT_NAME,
                task_id=str(state.get("active_task_id") or ""),
                content=ABSTENTION_RESPONSE,
                status="ok",
                artifacts={
                    "abstained": True,
                    "answer_outcome": "insufficient",
                    "evidence_verdict": "insufficient",
                    "release_decision": "abstain",
                    "timeout": True,
                    "missing_info": "RAG workflow deadline exceeded",
                },
                evidence_set=EvidenceSet(
                    task_id=str(state.get("active_task_id") or "rag:turn"),
                    status="insufficient",
                    items=(),
                    missing=("RAG workflow deadline exceeded",),
                ),
                is_final=True,
            )
        raw_usage = result.get("usage")
        abstained = bool(result.get("abstain", False))
        evidence_verdict = str(
            result.get("evidence_verdict") or ("insufficient" if abstained else "sufficient")
        )
        missing_info = str(result.get("missing_info") or "")
        unresolved = (missing_info,) if abstained and missing_info else ()
        verified = bool(result.get("verified", True))
        raw_grounding_status = str(result.get("grounding_status") or "not_assessed")
        grounding_status = cast(
            GroundingStatus,
            raw_grounding_status
            if raw_grounding_status in {"grounded", "partial", "unsupported", "not_assessed"}
            else "not_assessed",
        )
        answer_outcome = resolve_answer_outcome(
            abstained=abstained,
            evidence_verdict=evidence_verdict,
            grounding_status=grounding_status,
            verified=verified,
        )
        release_decision = resolve_release_decision(
            answer_outcome=answer_outcome,
            abstained=abstained,
            verified=verified,
            provider_failed=bool(result.get("generation_error")),
        )
        research_task = state.get("research_task")
        task_id = str(
            getattr(research_task, "task_id", None) or state.get("active_task_id") or "rag:turn"
        )
        request_id = str(getattr(research_task, "request_id", None) or task_id)
        evidence_items = tuple(
            Evidence(
                evidence_id=str(item.evidence_id or item.source_id),
                source_id=str(item.source_id),
                source_kind="library" if item.source_id else "upload",
                excerpt=str(item.snippet or item.title or "Source reference"),
                locator=item.locator or (f"page:{item.page}" if item.page else None),
            )
            for item in (result.get("citations") or ())
            if getattr(item, "source_id", None)
        )
        evidence_set = EvidenceSet(
            task_id=task_id,
            status="insufficient" if abstained else ("sufficient" if evidence_items else "partial"),
            items=evidence_items,
            missing=unresolved,
        )
        finding = (
            Finding(
                finding_id=f"{task_id}:finding",
                request_id=request_id,
                statement=str(result.get("final_answer") or ""),
                evidence_ids=tuple(item.evidence_id for item in evidence_items),
            )
            if result.get("final_answer") and evidence_items
            else None
        )
        output = AgentResult(
            agent=AGENT_NAME,
            task_id=str(state.get("active_task_id") or ""),
            content=str(result.get("final_answer") or ""),
            status="ok",
            citations=tuple(result.get("citations") or ()),
            evidence_set=evidence_set,
            finding=finding,
            artifacts={
                "abstained": abstained,
                "evidence_verdict": evidence_verdict,
                "escalate_to_web": abstained or evidence_verdict == "insufficient",
                "missing_info": missing_info,
                "unresolved_questions": unresolved,
                "complexity": str(result.get("complexity") or "simple"),
                "verified": verified,
                "grounding_status": grounding_status,
                "grounding_counts": dict(result.get("grounding_counts") or {}),
                "answer_outcome": answer_outcome,
                "release_decision": release_decision,
                "attempts": int(result.get("attempt", 1)),
                "total_candidates": int(result.get("total_candidates", 0)),
                "citation_markers_requested": int(result.get("citation_markers_requested", 0)),
                "citation_markers_emitted": int(result.get("citation_markers_emitted", 0)),
                "citation_markers_removed": int(result.get("citation_markers_removed", 0)),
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

    return AgentDefinition(
        name=AGENT_NAME,
        description=AGENT_DESCRIPTION,
        handler=run_rag_agent,
        capabilities=AGENT_CAPABILITIES,
        timeout_seconds=cfg.timeout_seconds,
        retry_max_attempts=1,
    )


__all__ = ["build_rag_agent_definition"]
