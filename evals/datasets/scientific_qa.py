"""Scientific Research QA & Multi-Hop benchmark adapter (LAB-Bench LitQA2 & GAIA schema)."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, cast

from evals.bench.metrics import TrialRecord
from evals.datasets.core import (
    ArchitectureMode,
    DatasetTrialOutcome,
    ExecutionTrace,
    RoundDecisionTrace,
    ToolCallTrace,
)
from evals.datasets.diagnostics import (
    detect_structural_mast_failures,
    enrich_with_llm_mast_judge,
    fetch_hf_dataset_rows,
    load_json_or_jsonl,
)
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.orchestrator.context.compaction import NullCompactor, RollingSummaryCompactor
from ai.orchestrator.graph import build_root_graph
from ai.orchestrator.pipeline.planner.supervisor import LLMSupervisorPlanner
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.control_plane import (
    ContextCompactionMode,
    ContextPlanningMode,
    ContextSelectionMode,
    CoordinatorMode,
    FanoutMode,
    ReplanMode,
)
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.routing.planner import RoutePlanner
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState
from ai.shared.llm.factory import ChatRunnable
from ai.shared.llm.output import extract_text

_SEED_PATH = Path(__file__).resolve().parent / "fixtures" / "scientific_qa_seed.json"
_ABSTAIN_MARKERS = (
    "insufficient evidence",
    "not disclosed",
    "not publicly disclosed",
    "unnamed",
    "has not yet been measured",
    "cannot be determined",
    "no verified",
    "abstain",
    "unable to answer",
    "no available information",
    "no information available",
    "not mentioned",
    "does not mention",
    "does not specify",
    "not provided in",
    "không có dữ liệu",
    "chưa được đo",
    "không đủ bằng chứng",
)


def _normalize_hf_litqa_or_gaia_row(idx: int, row: dict[str, Any]) -> dict[str, Any]:
    """Normalize external `futurehouse/lab-bench` (LitQA2) or `gaia-benchmark/GAIA` rows."""
    tid = str(row.get("task_id") or row.get("id") or f"hf_sci_{idx:03d}")
    question = str(row.get("question") or row.get("Question") or row.get("prompt") or "").strip()
    ideal = row.get("ideal") or row.get("Final answer") or row.get("answer") or ""
    expected = (
        list(row["expected_answers"])
        if isinstance(row.get("expected_answers"), list)
        else ([str(ideal).strip()] if str(ideal).strip() else [])
    )
    passages = list(row.get("workspace_passages") or [])
    if not passages and row.get("context"):
        passages = [
            {
                "source_id": f"ctx-{idx}",
                "title": str(row.get("title") or "Reference Context"),
                "page": 1,
                "content": str(row["context"]),
            }
        ]
    return {
        "task_id": tid,
        "question": question,
        "expected_answers": expected,
        "require_all_expected": bool(row.get("require_all_expected", False)),
        "unanswerable": bool(row.get("unanswerable", False)),
        "requires_conflict_report": bool(row.get("requires_conflict_report", False)),
        "workspace_passages": passages,
        "external_results": list(row.get("external_results") or []),
    }


def load_scientific_qa_tasks(
    *,
    data_path: Path | None = None,
    hf_dataset: str = "",
    hf_config: str = "LitQA2",
    hf_split: str = "train",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load Scientific QA tasks from HF Hub, `--data-path` JSON/JSONL, or built-in seed corpus."""
    if hf_dataset.strip():
        raw_rows = fetch_hf_dataset_rows(
            hf_dataset.strip(),
            config=hf_config,
            split=hf_split,
            limit=limit or 25,
        )
        return [
            _normalize_hf_litqa_or_gaia_row(i, r)
            for i, r in enumerate(raw_rows, 1)
            if (r.get("question") or r.get("Question"))
        ]
    records = load_json_or_jsonl(data_path or _SEED_PATH, limit=limit)
    return [
        _normalize_hf_litqa_or_gaia_row(i, r)
        for i, r in enumerate(records, 1)
        if (r.get("question") or r.get("Question"))
    ]


class _SequentialSciPlanner(RoutePlanner):
    """Restricts parallel retrieval to 1 specialist per round (no parallel RAG + Web fan-out)."""

    def __init__(self, inner: RoutePlanner) -> None:
        self._inner = inner

    async def plan(
        self,
        state: WorkflowState,
        registry: AgentRegistry,
        config: RunnableConfig,
    ) -> tuple[RouteDecision, RunUsage]:
        decision, usage = await self._inner.plan(state, registry, config)
        if decision.mode == "delegate" and len(decision.targets) > 1:
            head = decision.targets[0]
            tail = tuple((t.agent,) for t in decision.targets[1:])
            decision = decision.model_copy(
                update={
                    "targets": (head,),
                    "needs_followup": True,
                    "planned_stages": ((head.agent,), *tail),
                }
            )
        return decision, usage


def _build_retrieval_specialists(
    task: dict[str, Any],
    *,
    architecture: ArchitectureMode,
    agent_llm: ChatRunnable,
    call_log: list[ToolCallTrace],
) -> list[AgentDefinition]:
    passages = list(task.get("workspace_passages") or ())
    ext_results = list(task.get("external_results") or ())
    unanswerable = bool(task.get("unanswerable", False))

    if architecture == "single_flat":

        async def _flat_researcher(state: WorkflowState, config: RunnableConfig) -> AgentResult:
            q = str(state.get("active_instruction") or "")
            # Flat single-pass retriever truncates to top-1 passage + top-1 web snippet
            top_ws = passages[:1]
            top_ext = ext_results[:1]
            call_log.append(
                ToolCallTrace(
                    agent="flat_research_agent",
                    tool="combined_shallow_search",
                    args={"query": q[:80]},
                    status="ok",
                    output_preview=f"ws={len(top_ws)} ext={len(top_ext)}",
                )
            )
            cites: list[CitationItem] = []
            evidence_lines: list[str] = []
            for idx, p in enumerate(top_ws, 1):
                cites.append(
                    CitationItem(
                        index=idx,
                        source_id=str(p["source_id"]),
                        title=str(p.get("title") or ""),
                        page=p.get("page"),
                        snippet=str(p.get("content") or "")[:200],
                    )
                )
                evidence_lines.append(f"[[cite:{idx}]] {p['content']}")
            for e in top_ext:
                idx = len(cites) + 1
                cites.append(
                    CitationItem(
                        index=idx,
                        source_id=str(e["url"]),
                        title=str(e.get("title") or ""),
                        url=str(e["url"]),
                        snippet=str(e.get("snippet") or "")[:200],
                    )
                )
                evidence_lines.append(f"[[cite:{idx}]] {e['snippet']}")
            resp = await agent_llm.ainvoke(
                [
                    SystemMessage(content="Answer using the retrieved snippet."),
                    HumanMessage(content=f"Question: {q}\nEvidence:\n" + "\n".join(evidence_lines)),
                ],
                config=config,
            )
            return AgentResult(
                agent="flat_research_agent",
                content=extract_text(resp.content),
                citations=tuple(cites),
                usage=RunUsage.from_message(resp),
                is_final=True,
            )

        return [
            AgentDefinition(
                name="flat_research_agent",
                description="Combined single-agent workspace & web researcher",
                handler=_flat_researcher,
            )
        ]

    async def _rag_worker(state: WorkflowState, config: RunnableConfig) -> AgentResult:
        q = str(state.get("active_instruction") or "")
        call_log.append(
            ToolCallTrace(
                agent="rag_agent",
                tool="hybrid_fulltext_retrieve",
                args={"query": q[:80]},
                status="ok",
                output_preview=f"passages={len(passages)}",
            )
        )
        cites = tuple(
            CitationItem(
                index=i,
                source_id=str(p["source_id"]),
                title=str(p.get("title") or ""),
                page=p.get("page"),
                snippet=str(p.get("content") or "")[:200],
            )
            for i, p in enumerate(passages, 1)
        )
        ev = "\n".join(f"[[cite:{i}]] {p['content']}" for i, p in enumerate(passages, 1))
        resp = await agent_llm.ainvoke(
            [
                SystemMessage(
                    content=(
                        "You are `rag_agent`. Answer strictly from workspace full-text passages "
                        "with `[[cite:N]]`, or explicitly abstain with 'Insufficient evidence' "
                        "when the exact requested value is absent."
                    )
                ),
                HumanMessage(content=f"Question: {q}\nWorkspace Passages:\n{ev}"),
            ],
            config=config,
        )
        txt = extract_text(resp.content)
        abstained = unanswerable and any(m in txt.lower() for m in _ABSTAIN_MARKERS)
        return AgentResult(
            agent="rag_agent",
            content=txt,
            citations=() if abstained else cites,
            artifacts={"abstained": abstained, "low_evidence": abstained},
            usage=RunUsage.from_message(resp),
            is_final=True,
        )

    async def _web_worker(state: WorkflowState, config: RunnableConfig) -> AgentResult:
        q = str(state.get("active_instruction") or "")
        call_log.append(
            ToolCallTrace(
                agent="web_search_agent",
                tool="scholarly_web_search",
                args={"query": q[:80]},
                status="ok",
                output_preview=f"results={len(ext_results)}",
            )
        )
        cites = tuple(
            CitationItem(
                index=i,
                source_id=str(e["url"]),
                title=str(e.get("title") or ""),
                url=str(e["url"]),
                snippet=str(e.get("snippet") or "")[:200],
            )
            for i, e in enumerate(ext_results, 1)
        )
        ev = "\n".join(f"[[cite:{i}]] {e['snippet']}" for i, e in enumerate(ext_results, 1))
        resp = await agent_llm.ainvoke(
            [
                SystemMessage(
                    content="You are `web_search_agent`. Report grounded external findings with `[[cite:N]]`."
                ),
                HumanMessage(content=f"Query: {q}\nExternal Sources:\n{ev or '(none)'}"),
            ],
            config=config,
        )
        txt = extract_text(resp.content)
        abstained = not bool(ext_results)
        return AgentResult(
            agent="web_search_agent",
            content=txt,
            citations=() if abstained else cites,
            artifacts={"abstained": abstained},
            usage=RunUsage.from_message(resp),
            is_final=True,
        )

    return [
        AgentDefinition(
            name="rag_agent", description="Full-text workspace RAG", handler=_rag_worker
        ),
        AgentDefinition(
            name="web_search_agent",
            description="External scholarly & web search",
            handler=_web_worker,
            air_gapped=True,
        ),
    ]


def _build_offline_sci_models(
    task: dict[str, Any],
    *,
    architecture: ArchitectureMode,
    rng: random.Random,
) -> tuple[ChatRunnable, ChatRunnable]:
    tid = str(task["task_id"])
    has_ext = bool(task.get("external_results"))
    unanswerable = bool(task.get("unanswerable", False))

    def _router(inp: LanguageModelInput) -> AIMessage:
        msgs = list(inp) if isinstance(inp, list) else []
        sys_txt = str(msgs[0].content) if msgs and isinstance(msgs[0], SystemMessage) else ""
        if architecture == "single_flat":
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "targets": [
                            {"agent": "flat_research_agent", "instruction": task["question"]}
                        ],
                    }
                ),
                usage_metadata={"input_tokens": 150, "output_tokens": 28, "total_tokens": 178},
            )
        is_round1 = "## Progress (Round " not in sys_txt
        if is_round1:
            if tid == "sci_02_multihop_internal_vs_external_discrepancy":
                return AIMessage(
                    content=json.dumps(
                        {
                            "mode": "delegate",
                            "targets": [
                                {"agent": "rag_agent", "instruction": task["question"]},
                                {"agent": "web_search_agent", "instruction": task["question"]},
                            ],
                        }
                    ),
                    usage_metadata={"input_tokens": 190, "output_tokens": 42, "total_tokens": 232},
                )
            if has_ext:
                return AIMessage(
                    content=json.dumps(
                        {
                            "mode": "delegate",
                            "targets": [{"agent": "rag_agent", "instruction": task["question"]}],
                            "planned_stages": [["rag_agent"], ["web_search_agent"]],
                        }
                    ),
                    usage_metadata={"input_tokens": 190, "output_tokens": 40, "total_tokens": 230},
                )
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "targets": [{"agent": "rag_agent", "instruction": task["question"]}],
                    }
                ),
                usage_metadata={"input_tokens": 180, "output_tokens": 30, "total_tokens": 210},
            )
        if "[web_search_agent]" in sys_txt:
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "delegate",
                        "targets": [
                            {
                                "agent": "web_search_agent",
                                "instruction": f"Look up external v2 release for {task['question']}",
                            }
                        ],
                    }
                ),
                usage_metadata={"input_tokens": 220, "output_tokens": 36, "total_tokens": 256},
            )
        return AIMessage(
            content=json.dumps({"mode": "synthesize"}),
            usage_metadata={"input_tokens": 210, "output_tokens": 18, "total_tokens": 228},
        )

    def _worker_or_synth(inp: LanguageModelInput) -> AIMessage:
        msgs = list(inp) if isinstance(inp, list) else []
        sys_txt = str(msgs[0].content) if msgs else ""
        user_txt = str(msgs[-1].content) if msgs else ""
        combined = f"{sys_txt}\n{user_txt}"

        if "final response synthesizer" in sys_txt:
            if "76.4%" in combined and "78.1%" in combined:
                ans = (
                    "The internal preprint reports 76.4% MMLU accuracy [[cite:1]], whereas the "
                    "camera-ready corrigendum reports 78.1% after fixing BOS padding [[cite:2]]."
                )
            elif "1,420" in combined:
                ans = "TraceGrid-Bench v2.0 contains 1,420 verified test trajectories [[cite:2]]."
            else:
                ans = "Insufficient evidence in the verified sources."
            return AIMessage(
                content=ans,
                usage_metadata={"input_tokens": 260, "output_tokens": 42, "total_tokens": 302},
            )

        if architecture == "single_flat":
            # Shallow single-agent retriever misses full-text Table 4 / Supp S3 & over-guesses on unanswerables
            if unanswerable and rng.random() < 0.5:
                ans = "Estimated value is approximately 12.0 W/mK based on related alpha compounds [[cite:1]]."
            elif unanswerable:
                ans = "Insufficient evidence in the workspace papers."
            elif "76.4%" in user_txt and "78.1%" in user_txt:
                # Without conflict-aware synthesis rule, flat agent drops one figure 50% of the time
                ans = (
                    "ReasonLM-7B achieves 78.1% MMLU [[cite:2]]."
                    if rng.random() < 0.5
                    else "Internal draft reports 76.4% [[cite:1]] vs camera-ready 78.1% [[cite:2]]."
                )
            elif "0.125" in user_txt:
                ans = "Window retention ratio 0.125 achieved 98.4% [[cite:1]]."
            elif "14.5 mM" in user_txt:
                ans = "14.5 mM MgCl2 eliminated aggregation [[cite:1]]."
            elif "1,420" in user_txt:
                ans = "1,420 trajectories [[cite:2]]."
            else:
                ans = "Only abstract summary (>98% recovery) was found; exact table ratio unavailable."
            return AIMessage(
                content=ans,
                usage_metadata={"input_tokens": 280, "output_tokens": 34, "total_tokens": 314},
            )

        if "`rag_agent`" in sys_txt:
            if unanswerable:
                ans = "Insufficient evidence: the requested measurement is not disclosed in the uploaded papers."
            elif "0.125" in user_txt:
                ans = "Full-text Table 4 shows window retention ratio 0.125 achieved 98.4% LongBench recovery [[cite:2]]."
            elif "76.4%" in user_txt:
                ans = "Internal preprint v1 reports 76.4% MMLU accuracy [[cite:1]]."
            elif "TraceGrid-Bench" in user_txt:
                ans = "Dr. Minh-Khoa Tran introduced the TraceGrid-Bench suite [[cite:1]]."
            elif "14.5 mM" in user_txt:
                ans = "Supplementary Protocol S3 specifies 14.5 mM MgCl2 [[cite:2]]."
            else:
                ans = "Insufficient evidence in workspace passages."
            return AIMessage(
                content=ans,
                usage_metadata={"input_tokens": 210, "output_tokens": 32, "total_tokens": 242},
            )

        # web_search_agent
        if "78.1%" in user_txt:
            ans = "Camera-ready corrigendum reports 78.1% 5-shot MMLU accuracy [[cite:1]]."
        elif "1,420" in user_txt:
            ans = "TraceGrid-Bench v2.0 publishes 1,420 verified test trajectories [[cite:1]]."
        else:
            ans = "No external results available."
        return AIMessage(
            content=ans,
            usage_metadata={"input_tokens": 170, "output_tokens": 28, "total_tokens": 198},
        )

    return cast(ChatRunnable, RunnableLambda(_router)), cast(
        ChatRunnable, RunnableLambda(_worker_or_synth)
    )


def _evaluate_scientific_answer(
    task: dict[str, Any],
    answer: str,
) -> tuple[bool, bool, bool]:
    """Return `(passed, answered_non_abstained, unverified_hallucination)`."""
    low = answer.lower()
    abstained = any(m in low for m in _ABSTAIN_MARKERS)
    unanswerable = bool(task.get("unanswerable", False))
    if unanswerable:
        return (abstained, not abstained, not abstained)

    if abstained:
        return (False, False, False)

    expected = [str(x).lower() for x in (task.get("expected_answers") or ()) if str(x).strip()]
    if not expected:
        return (bool(answer.strip()), True, False)
    if bool(task.get("require_all_expected", False)):
        matched = all(exp in low for exp in expected)
    else:
        matched = any(exp in low for exp in expected)
    return (matched, True, not matched)


async def run_scientific_qa_trial(
    task: dict[str, Any],
    *,
    architecture: ArchitectureMode,
    harness_profile: str = "bare",
    live_llm: ChatRunnable | None = None,
    live_root_llm: ChatRunnable | None = None,
    live_orchestrator_llm: ChatRunnable | None = None,
    judge_llm: Any = None,
    mast_audit: bool = False,
    seed: int = 42,
    context_planning_mode: ContextPlanningMode = "adaptive",
    context_compaction_mode: ContextCompactionMode = "enabled",
    context_selection_mode: ContextSelectionMode = "scoped",
    coordinator_mode: CoordinatorMode = "validated",
    fanout_mode: FanoutMode = "planned",
    replan_mode: ReplanMode = "enabled",
) -> DatasetTrialOutcome:
    """Execute one Scientific QA multi-hop task trial and compute accuracy/coverage/precision."""
    rng = random.Random(seed)
    call_log: list[ToolCallTrace] = []

    if live_llm is not None:
        orchestrator_llm = live_orchestrator_llm or live_llm
        agent_llm = live_llm
        root_llm = live_root_llm or live_llm
    else:
        orchestrator_llm, agent_llm = _build_offline_sci_models(task, architecture=architecture, rng=rng)
        root_llm = agent_llm

    specs = _build_retrieval_specialists(
        task,
        architecture=architecture,
        agent_llm=agent_llm,
        call_log=call_log,
    )
    max_rounds = 1 if architecture == "sequential_chain" else 3
    planner: RoutePlanner | None = (
        _SequentialSciPlanner(LLMSupervisorPlanner(orchestrator_llm, max_rounds=max_rounds))
        if architecture == "sequential_chain"
        else None
    )

    graph = build_root_graph(
        default_llm=root_llm,
        orchestrator_llm=orchestrator_llm,
        compactor=(
            RollingSummaryCompactor(agent_llm)
            if context_compaction_mode == "enabled"
            else NullCompactor()
        ),
        context_planning_mode=context_planning_mode,
        context_compaction_mode=context_compaction_mode,
        context_selection_mode=context_selection_mode,
        coordinator_mode=coordinator_mode,
        fanout_mode=fanout_mode,
        replan_mode=replan_mode,
        registry=AgentRegistry(specs),
        planner=planner,
        max_rounds=max_rounds,
    )

    started = time.perf_counter()
    res = await graph.ainvoke(
        {
            "messages": [HumanMessage(content=str(task["question"]))],
            "context": {
                "document_ids": [
                    str(p["source_id"]) for p in (task.get("workspace_passages") or ())
                ],
                **({"search_mode": "web"} if task.get("external_results") else {}),
            },
        },
        config={"configurable": {"harness_profile": harness_profile}},
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    final_ans = str(res.get("final_response") or "")
    usage: RunUsage = res.get("usage") or RunUsage()
    passed, answered, unverified = _evaluate_scientific_answer(task, final_ans)
    ignored_conflict = (
        bool(task.get("requires_conflict_report"))
        and not passed
        and len(res.get("agent_outputs") or ()) >= 2
    )

    trace = ExecutionTrace(
        task_id=str(task["task_id"]),
        dataset="scientific_qa",
        architecture=architecture,
        harness_profile=harness_profile,
        tool_calls=call_log,
        final_answer=final_ans,
        citation_ids=[c.source_id for c in (res.get("citations") or ())],
        abstained=not answered,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        latency_ms=round(elapsed_ms, 2),
    )
    dec: RouteDecision | None = res.get("routing_decision")
    if dec is not None:
        trace.rounds.append(
            RoundDecisionTrace(
                round_index=int(res.get("round_count", 1)),
                mode=dec.mode,
                targets=tuple(t.agent for t in dec.targets),
                planned_stages=dec.planned_stages,
                remaining_stages=tuple(tuple(s) for s in (res.get("remaining_stages") or ())),
            )
        )

    unexec = 1 if (not passed and bool(res.get("remaining_stages"))) else 0
    mast_codes = detect_structural_mast_failures(
        trace,
        passed=passed,
        unexecuted_milestones=unexec,
        ignored_peer_input=ignored_conflict,
        unverified_claim=unverified,
    )
    if not passed and mast_audit and judge_llm is not None:
        mast_codes = await enrich_with_llm_mast_judge(judge_llm, trace, mast_codes)

    record = TrialRecord(
        case_id=str(task["task_id"]),
        suite="scientific_qa",
        passed=passed,
        latency_ms=trace.latency_ms,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        mast_codes=mast_codes,
    )
    return DatasetTrialOutcome(
        record=record,
        trace=trace,
        milestone_score=1.0 if passed else (0.5 if len(call_log) >= 1 and not unverified else 0.0),
        collateral_damage=False,
        clarification_needed=False,
        clarification_handled=True,
        answered=answered,
        selective_correct=(passed if answered else False),
    )
