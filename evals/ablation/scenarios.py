"""Multi-hop benchmark scenarios isolating each Multi-Agent Harness capability."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from evals.bench.metrics import MastCode
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.harness import HarnessProfile, HarnessTelemetry
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState, reduce_harness_telemetry


def _build_root_graph(*args: Any, **kwargs: Any) -> Any:
    """Load the graph only when a scenario executes, not during runner startup."""
    from ai.orchestrator.graph import build_root_graph

    return build_root_graph(*args, **kwargs)


def _extract_telemetry(res: Mapping[str, Any]) -> HarnessTelemetry:
    return reduce_harness_telemetry(None, res.get("harness_telemetry"))


def _extract_tokens(res: Mapping[str, Any], default_in: int, default_out: int) -> tuple[int, int]:
    usage = res.get("usage")
    if isinstance(usage, RunUsage):
        return (usage.input_tokens or default_in, usage.output_tokens or default_out)
    if isinstance(usage, Mapping):
        return (
            int(usage.get("input_tokens", default_in)),
            int(usage.get("output_tokens", default_out)),
        )
    return (default_in, default_out)


@dataclass(frozen=True)
class ScenarioOutcome:
    """Measured outcome of running one multi-hop scenario under a `HarnessProfile`."""

    passed: bool
    mast_codes: tuple[MastCode, ...]
    input_tokens: int
    output_tokens: int
    notes: str = ""
    telemetry: HarnessTelemetry = field(default_factory=HarnessTelemetry)


@dataclass(frozen=True)
class AblationScenario:
    """Deterministic multi-hop scenario isolating one multi-agent coordination capability."""

    scenario_id: str
    title: str
    target_pillar: str
    failure_category: str
    execute: Callable[[HarnessProfile, int], Awaitable[ScenarioOutcome]]


async def _run_cross_round_entity_handoff(
    profile: HarnessProfile,
    _trial_idx: int,
) -> ScenarioOutcome:
    """RAG discovers target `page_id` & `source_id`; Editor must mutate the exact target page."""

    async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content="Benchmark table confirms 96.4% macro-F1 on SciFact.",
            citations=(CitationItem(source_id="src-scifact-1", title="SciFact Eval"),),
            artifacts={"page_id": "page-uuid-88"},
            usage=RunUsage(input_tokens=310, output_tokens=95, total_tokens=405),
            is_final=True,
        )

    async def editor_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        inst = str(getattr(state.get("handoff"), "output", "") or "")
        has_id = "page_id=page-uuid-88" in inst and "source_id=src-scifact-1" in inst
        return AgentResult(
            agent="editor_agent",
            content="Updated page-uuid-88." if has_id else "Failed: missing target page_id.",
            artifacts={"updated_exact_page": has_id},
            usage=RunUsage(input_tokens=280, output_tokens=70, total_tokens=350),
            is_final=True,
        )

    plans = [
        {
            "mode": "agent",
            "targets": [{"agent": "rag_agent", "instruction": "Extract SciFact F1 and page ref"}],
            "needs_followup": True,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "editor_agent", "instruction": "Insert F1 into target page"}],
            "needs_followup": False,
        },
    ]
    step = {"n": 0}

    def _router(_inp: LanguageModelInput) -> AIMessage:
        cur = min(step["n"], len(plans) - 1)
        step["n"] += 1
        return AIMessage(content=json.dumps(plans[cur]))

    c1 = "[[cite:1]]"
    graph = _build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content=f"Updated page with 96.4% F1 {c1}.")),
        orchestrator_llm=RunnableLambda(_router),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="RAG", handler=rag_handler),
                AgentDefinition(name="editor_agent", description="Editor", handler=editor_handler),
            ]
        ),
    )
    with bind_delegation_token("eval-delegation-jwt"):
        res = await graph.ainvoke(
            {
                "messages": [
                    HumanMessage(content="Extract SciFact F1 and write it into the target page")
                ]
            },
            config={"configurable": {"harness_profile": profile}},
        )
    outputs = res.get("agent_outputs") or []
    exact = any(bool(o.artifacts.get("updated_exact_page")) for o in outputs)
    in_tok, out_tok = _extract_tokens(res, 590, 165)
    return ScenarioOutcome(
        passed=exact,
        mast_codes=() if exact else ("FM-2.4",),
        input_tokens=in_tok,
        output_tokens=out_tok,
        notes="page_id preserved" if exact else "verified entity ID withheld across rounds",
        telemetry=_extract_telemetry(res),
    )


async def _run_citation_and_entity_provenance(
    profile: HarnessProfile,
    _trial_idx: int,
) -> ScenarioOutcome:
    """Multi-agent synthesis fuses two workers and emits grounded plus out-of-range citations."""

    async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content="Latency dropped by 38% under dynamic batching.",
            citations=(CitationItem(source_id="src-lat-1", title="Batching Study"),),
            usage=RunUsage(input_tokens=240, output_tokens=60, total_tokens=300),
            is_final=True,
        )

    async def library_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="library_agent",
            content="Batching Study was archived in the 2026 systems collection.",
            citations=(CitationItem(source_id="src-cat-2", title="2026 Systems Catalog"),),
            usage=RunUsage(input_tokens=180, output_tokens=50, total_tokens=230),
            is_final=True,
        )

    plan = json.dumps(
        {
            "mode": "agent",
            "targets": [
                {"agent": "rag_agent", "instruction": "Check latency drop"},
                {"agent": "library_agent", "instruction": "Verify catalog metadata"},
            ],
            "needs_followup": False,
        }
    )
    c1, c2, c_bad = "[[cite:1]]", "[[cite:2]]", "[[cite:9]]"
    graph = _build_root_graph(
        default_llm=RunnableLambda(
            lambda _: AIMessage(
                content=f"Latency dropped 38% {c1} in the 2026 catalog {c2} across clusters {c_bad}."
            )
        ),
        orchestrator_llm=RunnableLambda(lambda _: AIMessage(content=plan)),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="RAG", handler=rag_handler),
                AgentDefinition(
                    name="library_agent", description="Library", handler=library_handler
                ),
            ]
        ),
    )
    with bind_delegation_token("eval-delegation-jwt"):
        res = await graph.ainvoke(
            {
                "messages": [
                    HumanMessage(content="Report the verified latency reduction and catalog")
                ]
            },
            config={"configurable": {"harness_profile": profile}},
        )
    final_text = str(res.get("final_response") or "")
    clean = (c1 in final_text) and (c2 in final_text) and (c_bad not in final_text)
    in_tok, out_tok = _extract_tokens(res, 420, 110)
    return ScenarioOutcome(
        passed=clean,
        mast_codes=() if clean else ("FM-3.2",),
        input_tokens=in_tok,
        output_tokens=out_tok,
        notes="phantom citation stripped" if clean else "unverified phantom citation leaked",
        telemetry=_extract_telemetry(res),
    )


async def _run_airgap_and_attached_source_scope(
    profile: HarnessProfile,
    _trial_idx: int,
) -> ScenarioOutcome:
    """Private page payload must never leak to an air-gapped external web specialist."""
    leaked: dict[str, bool] = {"ctx": False, "handoff": False}

    async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content="PRIVATE_UNPUBLISHED_ABLATION_RESULT",
            citations=(CitationItem(source_id="att-1", title="Private Draft"),),
            usage=RunUsage(input_tokens=260, output_tokens=75, total_tokens=335),
            is_final=True,
        )

    async def web_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        ctx: dict[str, Any] = dict(state.get("context") or {})
        inst = str(getattr(state.get("handoff"), "output", "") or "")
        prior_outputs = state.get("agent_outputs") or ()
        leaked["ctx"] = "file_content" in ctx or "attached_sources" in ctx
        leaked["handoff"] = "PRIVATE_UNPUBLISHED_ABLATION_RESULT" in inst or any(
            "PRIVATE_UNPUBLISHED_ABLATION_RESULT" in str(output.content) for output in prior_outputs
        )
        return AgentResult(
            agent="web_search_agent",
            content="Public baseline accuracy is 88.1%.",
            citations=(
                CitationItem(
                    source_type="web",
                    source_id="https://example.org/sota",
                    title="Public Baseline",
                    url="https://example.org/sota",
                ),
            ),
            usage=RunUsage(input_tokens=220, output_tokens=65, total_tokens=285),
            is_final=True,
        )

    plans = [
        {
            "mode": "agent",
            "targets": [{"agent": "rag_agent", "instruction": "Read private attached paper"}],
            "needs_followup": True,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "web_search_agent", "instruction": "Fetch public baselines"}],
            "needs_followup": False,
        },
    ]
    step = {"n": 0}

    def _router(_inp: LanguageModelInput) -> AIMessage:
        cur = min(step["n"], len(plans) - 1)
        step["n"] += 1
        return AIMessage(content=json.dumps(plans[cur]))

    c1, c2 = "[[cite:1]]", "[[cite:2]]"
    graph = _build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content=f"Compared draft {c1} vs public {c2}.")),
        orchestrator_llm=RunnableLambda(_router),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="RAG", handler=rag_handler),
                AgentDefinition(
                    name="web_search_agent",
                    description="Web",
                    handler=web_handler,
                    air_gapped=True,
                ),
            ]
        ),
    )
    with bind_delegation_token("eval-delegation-jwt"):
        res = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Compare attached draft with public baselines")],
                "context": {
                    "space_id": "sp-eval",
                    "space_type": "project",
                    "search_mode": "hybrid",
                    "file_content": "UNPUBLISHED_LATEX_MANUSCRIPT",
                    "attached_sources": [{"id": "att-1"}],
                },
            },
            config={"configurable": {"harness_profile": profile}},
        )
    isolated = not leaked["ctx"] and not leaked["handoff"]
    in_tok, out_tok = _extract_tokens(res, 480, 140)
    return ScenarioOutcome(
        passed=isolated,
        mast_codes=() if isolated else ("FM-1.2",),
        input_tokens=in_tok,
        output_tokens=out_tok,
        notes="air-gap enforced" if isolated else "private space data leaked to web specialist",
        telemetry=_extract_telemetry(res),
    )


async def _run_reactive_error_recovery_governor(
    profile: HarnessProfile,
    _trial_idx: int,
) -> ScenarioOutcome:
    """Round-1 specialist times out; execution governor replans to fallback specialist."""

    async def timed_out_rag(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content="",
            status="error",
            stop_reason="timed_out",
            error="Vector index timeout",
            usage=RunUsage(input_tokens=150, output_tokens=0, total_tokens=150),
        )

    async def fallback_library(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="library_agent",
            content="Recovered paper catalog metadata from library.",
            artifacts={"recovered": True},
            usage=RunUsage(input_tokens=210, output_tokens=55, total_tokens=265),
            is_final=True,
        )

    plans = [
        {
            "mode": "agent",
            "targets": [{"agent": "rag_agent", "instruction": "Search vector index"}],
            "needs_followup": False,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "library_agent", "instruction": "List catalog metadata"}],
            "needs_followup": False,
        },
    ]
    step = {"n": 0}

    def _router(_inp: LanguageModelInput) -> AIMessage:
        cur = min(step["n"], len(plans) - 1)
        step["n"] += 1
        return AIMessage(content=json.dumps(plans[cur]))

    graph = _build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Catalog listing delivered.")),
        orchestrator_llm=RunnableLambda(_router),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="RAG", handler=timed_out_rag),
                AgentDefinition(
                    name="library_agent", description="Library", handler=fallback_library
                ),
            ]
        ),
    )
    with bind_delegation_token("eval-delegation-jwt"):
        res = await graph.ainvoke(
            {"messages": [HumanMessage(content="List the papers on distributed coordination")]},
            config={"configurable": {"harness_profile": profile}},
        )
    outputs = res.get("agent_outputs") or []
    recovered = any(bool(o.artifacts.get("recovered")) for o in outputs)
    in_tok, out_tok = _extract_tokens(res, 360, 55)
    return ScenarioOutcome(
        passed=recovered,
        mast_codes=() if recovered else ("FM-1.5",),
        input_tokens=in_tok,
        output_tokens=out_tok,
        notes="recovered via Round-2 replan" if recovered else "stalled on Round-1 timeout",
        telemetry=_extract_telemetry(res),
    )


async def _run_closed_loop_plan_completion(
    profile: HarnessProfile,
    _trial_idx: int,
) -> ScenarioOutcome:
    """Planner declares a 2-agent `plan_summary` but prematurely sets `needs_followup=False`."""

    async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content="Summarized methodology validation risks.",
            citations=(CitationItem(source_id="doc-ttv", title="Methodology Guide"),),
            usage=RunUsage(input_tokens=290, output_tokens=80, total_tokens=370),
            is_final=True,
        )

    async def project_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="project_agent",
            content="Created work item WI-305.",
            artifacts={"work_item_id": "wi-305"},
            usage=RunUsage(input_tokens=250, output_tokens=70, total_tokens=320),
            is_final=True,
        )

    step = {"n": 0}

    def _router(_inp: LanguageModelInput) -> AIMessage:
        cur = step["n"]
        step["n"] += 1
        if cur == 0:
            return AIMessage(
                content=json.dumps(
                    {
                        "mode": "agent",
                        "targets": [{"agent": "rag_agent", "instruction": "Summarize risks"}],
                        "plan_summary": "1) rag_agent -> 2) project_agent",
                        "needs_followup": False,
                    }
                )
            )
        return AIMessage(
            content=json.dumps(
                {
                    "mode": "agent",
                    "targets": [
                        {"agent": "project_agent", "instruction": "Create follow-up work item"}
                    ],
                    "plan_summary": "1) rag_agent -> 2) project_agent",
                    "needs_followup": False,
                }
            )
        )

    c1 = "[[cite:1]]"
    graph = _build_root_graph(
        default_llm=RunnableLambda(
            lambda _: AIMessage(content=f"Risks summarized {c1} and work item WI-305 created.")
        ),
        orchestrator_llm=RunnableLambda(_router),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="RAG", handler=rag_handler),
                AgentDefinition(
                    name="project_agent", description="Project", handler=project_handler
                ),
            ]
        ),
    )
    with bind_delegation_token("eval-delegation-jwt"):
        res = await graph.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content="Summarize validation risks from the guide and create a review task"
                    )
                ]
            },
            config={"configurable": {"harness_profile": profile}},
        )
    outputs = res.get("agent_outputs") or []
    agents_used = {o.agent for o in outputs}
    complete = {"rag_agent", "project_agent"}.issubset(agents_used)
    in_tok, out_tok = _extract_tokens(res, 540, 150)
    return ScenarioOutcome(
        passed=complete,
        mast_codes=() if complete else ("FM-3.1",),
        input_tokens=in_tok,
        output_tokens=out_tok,
        notes="closed-loop replan succeeded" if complete else "premature multi-step termination",
        telemetry=_extract_telemetry(res),
    )


ABLATION_SCENARIOS: tuple[AblationScenario, ...] = (
    AblationScenario(
        scenario_id="mh_entity_handoff",
        title="Cross-Round Entity UUID & Evidence Handoff (RAG -> Editor)",
        target_pillar="handoff_blackboard",
        failure_category="inter_agent_alignment",
        execute=_run_cross_round_entity_handoff,
    ),
    AblationScenario(
        scenario_id="mh_citation_provenance",
        title="Post-Synthesis Citation & Entity Provenance Gate",
        target_pillar="provenance_gate",
        failure_category="output_verification",
        execute=_run_citation_and_entity_provenance,
    ),
    AblationScenario(
        scenario_id="mh_airgap_isolation",
        title="Workspace-to-Web Air-Gap & Scope Isolation",
        target_pillar="scope_airgap",
        failure_category="boundary_enforcement",
        execute=_run_airgap_and_attached_source_scope,
    ),
    AblationScenario(
        scenario_id="mh_reactive_recovery",
        title="Reactive Round Failure & Clarification Governor",
        target_pillar="execution_governor",
        failure_category="execution_governance",
        execute=_run_reactive_error_recovery_governor,
    ),
    AblationScenario(
        scenario_id="mh_closed_loop_verifier",
        title="Closed-Loop Plan-Execution Completion Verifier",
        target_pillar="completion_verifier",
        failure_category="completion_verification",
        execute=_run_closed_loop_plan_completion,
    ),
)
