"""External entrypoint for `web_search_agent`."""

import logging
from collections.abc import Sequence
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from ai.agent_runtime.workflow.turn import latest_query, recent_tail
from ai.agents.web_search.capabilities.fetch.contracts import ClientSourcePayload
from ai.agents.web_search.capabilities.fetch.extractor import extract_urls_from_text
from ai.agents.web_search.capabilities.fetch.ladder import UrlFetchLadder
from ai.agents.web_search.capabilities.search.contracts import normalize_domain_entry
from ai.agents.web_search.capabilities.search.registry import SearchProviderRegistry
from ai.agents.web_search.manifest import (
    AGENT_CAPABILITIES,
    AGENT_DESCRIPTION,
    AGENT_NAME,
)
from ai.agents.web_search.workflow.contracts import (
    VALID_MODES,
    SearchMode,
    WebSearchAgentConfig,
)
from ai.agents.web_search.workflow.graph import build_web_search_subgraph
from ai.agents.web_search.workflow.state import WebSearchState
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.research import Evidence, EvidenceSet, Finding, SourceProposal
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.factory import ChatRunnable

logger = logging.getLogger(__name__)
_WILDCARD_DOMAINS = frozenset({"*", "*.*"})


def _extract_string_list(primary: Any, secondary: Any = None) -> list[str]:
    source = primary if primary else secondary
    if isinstance(source, str):
        return [s.strip() for s in source.split(",") if s.strip()]
    if isinstance(source, Sequence):
        return [str(item).strip() for item in source if str(item or "").strip()]
    return []


def _parse_client_sources(raw: Any) -> list[ClientSourcePayload]:
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        return []
    parsed: list[ClientSourcePayload] = []
    for item in raw:
        if isinstance(item, ClientSourcePayload):
            parsed.append(item)
        elif isinstance(item, dict):
            parsed.append(ClientSourcePayload.model_validate(item))
    return parsed


def build_web_search_agent_definition(
    llm: ChatRunnable,
    search_registry: SearchProviderRegistry,
    fetch_ladder: UrlFetchLadder,
    *,
    config: WebSearchAgentConfig | None = None,
) -> AgentDefinition:
    """Build the pluggable `web_search_agent` definition isolated from internal Space docs."""
    cfg = config or WebSearchAgentConfig()
    subgraph = build_web_search_subgraph(llm, search_registry, fetch_ladder, config=cfg)

    async def _run_web_search_agent(
        state: WorkflowState, run_config: RunnableConfig
    ) -> AgentResult:
        configurable: dict[str, Any] = dict(run_config.get("configurable") or {})
        context: dict[str, Any] = dict(state.get("context") or {})

        query = latest_query(state)
        if not query:
            return AgentResult(
                agent=AGENT_NAME,
                content="Truy vấn tìm kiếm bên ngoài đang trống.",
                status="error",
                stop_reason="error",
                error_source="internal",
                error="empty query",
            )

        raw_allowed = _extract_string_list(
            context.get("allowed_domains") or context.get("include_domains"),
            configurable.get("allowed_domains") or configurable.get("include_domains"),
        )
        raw_blocked = _extract_string_list(
            context.get("blocked_domains") or context.get("exclude_domains"),
            configurable.get("blocked_domains") or configurable.get("exclude_domains"),
        )
        filtered_allowed = [d for d in raw_allowed if d.strip() not in _WILDCARD_DOMAINS]
        try:
            allowed_domains = [normalize_domain_entry(d) for d in filtered_allowed]
            blocked_domains = [normalize_domain_entry(d) for d in raw_blocked]
            if allowed_domains and blocked_domains:
                raise ValueError(
                    "Cannot specify both allowed_domains and blocked_domains simultaneously"
                )
            client_sources = _parse_client_sources(
                context.get("external_sources") or context.get("client_sources")
            )
        except (ValueError, ValidationError) as exc:
            # Invalid caller-supplied domain scope or external_sources payload; return error output.
            logger.debug("Invalid web_search scope or external_sources payload: %s", exc)
            return AgentResult(
                agent=AGENT_NAME,
                content=f"Tham số phạm vi nguồn ngoài không hợp lệ: {exc}",
                status="error",
                stop_reason="error",
                error_source="internal",
                error=str(exc),
            )

        slice_urls = [
            str(u).strip() for u in (state.get("active_target_urls") or ()) if str(u).strip()
        ]
        explicit_urls = _extract_string_list(
            context.get("target_urls") or context.get("urls"),
            configurable.get("target_urls") or configurable.get("urls"),
        )
        inline_urls = list(extract_urls_from_text(query))
        seen_urls: set[str] = set()
        seed_urls: list[str] = []
        for url in [*slice_urls, *explicit_urls, *inline_urls]:
            if url not in seen_urls:
                seen_urls.add(url)
                seed_urls.append(url)

        raw_mode = (
            str(context.get("search_mode") or configurable.get("search_mode") or "").strip().lower()
        )
        mode_override: SearchMode | None = (
            cast(SearchMode, raw_mode) if raw_mode in VALID_MODES else None
        )

        # Air-Gap guarantee: pass ONLY recent user/assistant prompt turns & explicit external context,
        # never private Qdrant passages or Space document payloads.
        sub_input: WebSearchState = {
            "query": query,
            "conversation_tail": recent_tail(list(state.get("messages") or ())),
            "seed_urls": seed_urls,
            "allowed_domains": allowed_domains,
            "blocked_domains": blocked_domains,
            "client_sources": client_sources,
            "search_mode_override": mode_override,
            "round_index": 0,
        }
        result = await subgraph.ainvoke(sub_input, config=run_config)
        blocked_items = [item.model_dump() for item in (result.get("blocked_sources") or ())]
        raw_usage = result.get("usage")
        abstained = bool(result.get("abstain", False))
        missing_info = str(result.get("missing_info") or "")
        unresolved = (missing_info,) if (abstained and missing_info) else ()
        research_task = state.get("research_task")
        task_id = str(
            getattr(research_task, "task_id", None)
            or state.get("active_task_id")
            or "web_search:turn"
        )
        request_id = str(getattr(research_task, "request_id", None) or task_id)
        evidence_items = tuple(
            Evidence(
                evidence_id=str(item.evidence_id or item.source_id),
                source_id=str(item.source_id),
                source_kind="scholar"
                if str(getattr(item, "evidence_type", "")).lower() == "scholar"
                else "web",
                excerpt=str(item.snippet or item.title or "Source reference"),
                locator=item.locator or item.url,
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
        proposals = tuple(
            SourceProposal(
                proposal_id=f"{task_id}:source:{index}",
                request_id=request_id,
                url=str(item.url),
                title=str(item.title or ""),
                source_kind="scholar"
                if str(getattr(item, "evidence_type", "")).lower() == "scholar"
                else "web",
                evidence_ids=(str(item.evidence_id or item.source_id),),
                reason="Discovered by external research.",
            )
            for index, item in enumerate((result.get("citations") or ()), start=1)
            if getattr(item, "url", None) and getattr(item, "source_id", None)
        )
        return AgentResult(
            agent=AGENT_NAME,
            task_id=str(state.get("active_task_id") or ""),
            content=str(result.get("final_answer") or ""),
            status="ok",
            citations=tuple(result.get("citations") or ()),
            evidence_set=evidence_set,
            finding=finding,
            source_proposals=proposals,
            artifacts={
                "abstained": abstained,
                "missing_info": missing_info,
                "unresolved_questions": unresolved,
                "verified": bool(result.get("verified", True)),
                "grounding_status": str(result.get("grounding_status") or "not_assessed"),
                "grounding_counts": dict(result.get("grounding_counts") or {}),
                "answer_outcome": str(result.get("answer_outcome") or "insufficient"),
                "release_decision": str(result.get("release_decision") or "abstain"),
                "citation_markers_requested": int(result.get("citation_markers_requested", 0)),
                "citation_markers_emitted": int(result.get("citation_markers_emitted", 0)),
                "citation_markers_removed": int(result.get("citation_markers_removed", 0)),
                "rounds": int(result.get("round_index", 1)),
                "mode": str(result.get("planned_mode") or "hybrid"),
                "total_raw_hits": len(result.get("raw_hits") or ()),
                "blocked_sources": blocked_items,
                "search_status": str(result.get("search_status") or "not_applicable"),
                "search_provider_failures": list(result.get("search_provider_failures") or ()),
            },
            usage=raw_usage if isinstance(raw_usage, RunUsage) else RunUsage(),
            is_final=not bool(unresolved)
            and str(result.get("release_decision") or "abstain") != "operational_error",
        )

    return AgentDefinition(
        name=AGENT_NAME,
        description=AGENT_DESCRIPTION,
        handler=_run_web_search_agent,
        capabilities=AGENT_CAPABILITIES,
        timeout_seconds=cfg.agent_timeout_seconds,
        # The web-search subgraph already owns query retry/deepening. Retrying
        # the entire specialist would duplicate that budget and can double the
        # wall-clock deadline after an upstream LLM timeout.
        retry_max_attempts=1,
        air_gapped=True,
    )
