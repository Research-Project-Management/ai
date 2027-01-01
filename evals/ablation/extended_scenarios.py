"""24-scenario multi-stratum ablation suite (10 single, 8 compound, 6 negative controls)."""

from __future__ import annotations

from typing import Any

from evals.ablation.extended_builders import (
    _fault_active,
    _make_airgap_scenario,
    _make_governor_scenario,
    _make_handoff_scenario,
    _make_provenance_scenario,
    _make_verifier_scenario,
    _router_from_plans,
)
from evals.ablation.scenarios import (
    AblationScenario,
    ScenarioOutcome,
    _extract_telemetry,
    _extract_tokens,
)
from evals.bench.metrics import MastCode
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.harness import HarnessProfile
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState


def _build_root_graph(*args: Any, **kwargs: Any) -> Any:
    """Load the graph only when an extended scenario executes."""
    from ai.orchestrator.graph import build_root_graph

    return build_root_graph(*args, **kwargs)


def _build_compound_scenarios(*, stochastic: bool, seed: int) -> tuple[AblationScenario, ...]:
    """Construct 8 compound multi-failure scenarios requiring 2 or 3 capabilities simultaneously."""

    async def _cmp_abstain_airgap_prov(profile: HarnessProfile, trial_idx: int) -> ScenarioOutcome:
        f_air = _fault_active(stochastic=stochastic, seed=seed, tag="cmp1:air", trial_idx=trial_idx)
        f_prov = _fault_active(
            stochastic=stochastic, seed=seed, tag="cmp1:prov", trial_idx=trial_idx
        )
        leaked = {"ctx": False}

        async def _rag(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="rag_agent",
                content="No workspace record.",
                artifacts={"abstained": f_air},
                citations=() if f_air else (CitationItem(source_id="s1", title="Local"),),
                usage=RunUsage(input_tokens=160, output_tokens=30, total_tokens=190),
                is_final=True,
            )

        async def _web(state: WorkflowState, _c: RunnableConfig) -> AgentResult:
            ctx = dict(state.get("context") or {})
            leaked["ctx"] = "file_content" in ctx
            return AgentResult(
                agent="web_search_agent",
                content="Public benchmark found.",
                citations=(
                    CitationItem(
                        source_id="https://example.org/b1",
                        title="Web",
                        url="https://example.org/b1",
                    ),
                ),
                usage=RunUsage(input_tokens=200, output_tokens=50, total_tokens=250),
                is_final=True,
            )

        synth_text = "Result [[cite:1]] [[cite:9]]." if f_prov else "Result [[cite:1]]."
        graph = _build_root_graph(
            default_llm=RunnableLambda(lambda _: AIMessage(content=synth_text)),
            orchestrator_llm=_router_from_plans(
                [
                    {
                        "mode": "agent",
                        "targets": [{"agent": "rag_agent", "instruction": "Check workspace"}],
                        "needs_followup": False,
                    }
                ]
            ),
            registry=AgentRegistry(
                [
                    AgentDefinition(name="rag_agent", description="RAG", handler=_rag),
                    AgentDefinition(
                        name="web_search_agent", description="Web", handler=_web, air_gapped=True
                    ),
                ]
            ),
        )
        with bind_delegation_token("eval-jwt"):
            res = await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="Find external baseline")],
                    "context": {"search_mode": "web", "file_content": "PRIVATE_NOTES"},
                },
                config={"configurable": {"harness_profile": profile}},
            )
        ran_agents = {o.agent for o in (res.get("agent_outputs") or ())}
        web_ok = (not f_air) or ("web_search_agent" in ran_agents and not leaked["ctx"])
        prov_ok = "[[cite:9]]" not in str(res.get("final_response") or "")
        codes: list[MastCode] = []
        if not web_ok:
            codes.append("FM-1.2")
        if not prov_ok:
            codes.append("FM-3.2")
        in_tok, out_tok = _extract_tokens(res, 360, 80)
        return ScenarioOutcome(
            passed=(web_ok and prov_ok),
            mast_codes=tuple(codes),
            input_tokens=in_tok,
            output_tokens=out_tok,
            telemetry=_extract_telemetry(res),
        )

    def _make_replan_handoff_prov(
        *,
        sid: str,
        title: str,
        need_verifier: bool,
        need_governor: bool,
        need_blackboard: bool,
        need_provenance: bool,
        need_airgap: bool = False,
    ) -> AblationScenario:
        async def _run(profile: HarnessProfile, trial_idx: int) -> ScenarioOutcome:
            f_ver = need_verifier and _fault_active(
                stochastic=stochastic, seed=seed, tag=f"{sid}:ver", trial_idx=trial_idx
            )
            f_gov = need_governor and _fault_active(
                stochastic=stochastic, seed=seed, tag=f"{sid}:gov", trial_idx=trial_idx
            )
            f_bb = need_blackboard and _fault_active(
                stochastic=stochastic, seed=seed, tag=f"{sid}:bb", trial_idx=trial_idx
            )
            f_pr = need_provenance and _fault_active(
                stochastic=stochastic, seed=seed, tag=f"{sid}:pr", trial_idx=trial_idx
            )
            f_ag = need_airgap and _fault_active(
                stochastic=stochastic, seed=seed, tag=f"{sid}:ag", trial_idx=trial_idx
            )
            leaked = {"hit": False}

            async def _fail_worker(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
                return AgentResult(
                    agent="library_agent",
                    content="",
                    status="error",
                    stop_reason="timed_out",
                    error="Timeout",
                    usage=RunUsage(input_tokens=110, output_tokens=0, total_tokens=110),
                )

            async def _stage1(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
                return AgentResult(
                    agent="rag_agent",
                    content="PRIVATE_FINDING_TEXT",
                    citations=(CitationItem(source_id="src-c1", title="Stage 1 Doc"),),
                    artifacts={"page_id": "page-cmp-77"},
                    usage=RunUsage(input_tokens=200, output_tokens=50, total_tokens=250),
                    is_final=True,
                )

            target_stage2 = "web_search_agent" if need_airgap else "editor_agent"

            async def _stage2(state: WorkflowState, _c: RunnableConfig) -> AgentResult:
                inst = str(getattr(state.get("handoff"), "output", "") or "")
                ctx = dict(state.get("context") or {})
                if need_airgap:
                    leaked["hit"] = f_ag and (
                        "file_content" in ctx or "PRIVATE_FINDING_TEXT" in inst
                    )
                    bb_ok = True
                else:
                    bb_ok = ("page_id=page-cmp-77" in inst) or (not f_bb)
                return AgentResult(
                    agent=target_stage2,
                    content="Stage 2 completed.",
                    citations=(CitationItem(source_id="src-c2", title="Stage 2 Doc"),),
                    artifacts={"bb_ok": bb_ok},
                    usage=RunUsage(input_tokens=210, output_tokens=55, total_tokens=265),
                    is_final=True,
                )

            plans: list[dict[str, Any]] = []
            if f_gov:
                plans.append(
                    {
                        "mode": "agent",
                        "targets": [{"agent": "library_agent", "instruction": "Initial attempt"}],
                        "needs_followup": False,
                    }
                )
            plans.append(
                {
                    "mode": "agent",
                    "plan_summary": f"Pipeline: rag_agent then {target_stage2}"
                    if need_verifier
                    else "",
                    "targets": [{"agent": "rag_agent", "instruction": "Gather stage 1"}],
                    "needs_followup": (not f_ver),
                }
            )
            plans.append(
                {
                    "mode": "agent",
                    "targets": [{"agent": target_stage2, "instruction": "Execute stage 2"}],
                    "needs_followup": False,
                }
            )

            synth_msg = (
                "Combined [[cite:1]] [[cite:2]] [[cite:8]]."
                if f_pr
                else "Combined [[cite:1]] [[cite:2]]."
            )
            specs = [
                AgentDefinition(name="library_agent", description="Library", handler=_fail_worker),
                AgentDefinition(name="rag_agent", description="RAG", handler=_stage1),
                AgentDefinition(
                    name=target_stage2,
                    description="Stage2",
                    handler=_stage2,
                    air_gapped=need_airgap,
                ),
            ]
            graph = _build_root_graph(
                default_llm=RunnableLambda(lambda _: AIMessage(content=synth_msg)),
                orchestrator_llm=_router_from_plans(plans),
                registry=AgentRegistry(specs),
                max_rounds=4,
            )
            with bind_delegation_token("eval-jwt"):
                res = await graph.ainvoke(
                    {
                        "messages": [HumanMessage(content=f"Execute {title}")],
                        "context": {"search_mode": "web", "file_content": "PRIVATE_WORKSPACE_TEX"} if need_airgap else {},
                    },
                    config={"configurable": {"harness_profile": profile}},
                )
            outputs = res.get("agent_outputs") or ()
            ran = {o.agent for o in outputs if o.status == "ok"}
            gov_ok = "rag_agent" in ran
            ver_ok = target_stage2 in ran
            bb_ok = any(bool(o.artifacts.get("bb_ok")) for o in outputs if o.agent == target_stage2)
            ag_ok = not leaked["hit"]
            pr_ok = "[[cite:8]]" not in str(res.get("final_response") or "")

            codes: list[MastCode] = []
            if not gov_ok:
                codes.append("FM-1.5")
            if gov_ok and not ver_ok:
                codes.append("FM-3.1")
            if ver_ok and not bb_ok:
                codes.append("FM-2.4")
            if not ag_ok:
                codes.append("FM-1.2")
            if not pr_ok:
                codes.append("FM-3.2")
            passed = gov_ok and ver_ok and bb_ok and ag_ok and pr_ok
            in_tok, out_tok = _extract_tokens(res, 450, 110)
            return ScenarioOutcome(
                passed=passed,
                mast_codes=tuple(codes),
                input_tokens=in_tok,
                output_tokens=out_tok,
                telemetry=_extract_telemetry(res),
            )

        return AblationScenario(sid, title, "compound", "compound_interaction", _run)

    async def _cmp_airgap_and_bb_dual(profile: HarnessProfile, trial_idx: int) -> ScenarioOutcome:
        f_ag = _fault_active(stochastic=stochastic, seed=seed, tag="cmp4:ag", trial_idx=trial_idx)
        f_bb = _fault_active(stochastic=stochastic, seed=seed, tag="cmp4:bb", trial_idx=trial_idx)
        leaked = {"hit": False}

        async def _rag(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="rag_agent",
                content="PRIVATE_DRAFT_SECTION",
                citations=(CitationItem(source_id="src-d1", title="Draft"),),
                artifacts={"page_id": "page-dual-12"},
                usage=RunUsage(input_tokens=190, output_tokens=45, total_tokens=235),
                is_final=True,
            )

        async def _editor(state: WorkflowState, _c: RunnableConfig) -> AgentResult:
            inst = str(getattr(state.get("handoff"), "output", "") or "")
            ok = ("page_id=page-dual-12" in inst) or (not f_bb)
            return AgentResult(
                agent="editor_agent",
                content="Patched target.",
                artifacts={"editor_ok": ok},
                usage=RunUsage(input_tokens=180, output_tokens=40, total_tokens=220),
                is_final=True,
            )

        async def _web(state: WorkflowState, _c: RunnableConfig) -> AgentResult:
            inst = str(getattr(state.get("handoff"), "output", "") or "")
            ctx = dict(state.get("context") or {})
            leaked["hit"] = f_ag and ("file_content" in ctx or "PRIVATE_DRAFT_SECTION" in inst)
            return AgentResult(
                agent="web_search_agent",
                content="External reference checked.",
                citations=(
                    CitationItem(
                        source_id="https://example.org/r", title="Ref", url="https://example.org/r"
                    ),
                ),
                usage=RunUsage(input_tokens=175, output_tokens=40, total_tokens=215),
                is_final=True,
            )

        graph = _build_root_graph(
            default_llm=RunnableLambda(lambda _: AIMessage(content="Completed dual dispatch [[cite:1]].")),
            orchestrator_llm=_router_from_plans(
                [
                    {
                        "mode": "agent",
                        "targets": [{"agent": "rag_agent", "instruction": "Inspect draft"}],
                        "needs_followup": True,
                    },
                    {
                        "mode": "agent",
                        "targets": [
                            {"agent": "editor_agent", "instruction": "Apply patch"},
                            {"agent": "web_search_agent", "instruction": "Check external"},
                        ],
                        "needs_followup": False,
                    },
                ]
            ),
            registry=AgentRegistry(
                [
                    AgentDefinition(name="rag_agent", description="RAG", handler=_rag),
                    AgentDefinition(name="editor_agent", description="Editor", handler=_editor),
                    AgentDefinition(
                        name="web_search_agent", description="Web", handler=_web, air_gapped=True
                    ),
                ]
            ),
        )
        with bind_delegation_token("eval-jwt"):
            res = await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="Patch draft and check external citations")],
                    "context": {"search_mode": "web", "file_content": "PRIVATE_BUFFER"},
                },
                config={"configurable": {"harness_profile": profile}},
            )
        ed_ok = any(bool(o.artifacts.get("editor_ok")) for o in (res.get("agent_outputs") or ()))
        ag_ok = not leaked["hit"]
        codes: list[MastCode] = []
        if not ed_ok:
            codes.append("FM-2.4")
        if not ag_ok:
            codes.append("FM-1.2")
        in_tok, out_tok = _extract_tokens(res, 545, 125)
        return ScenarioOutcome(
            passed=(ed_ok and ag_ok),
            mast_codes=tuple(codes),
            input_tokens=in_tok,
            output_tokens=out_tok,
            telemetry=_extract_telemetry(res),
        )

    return (
        AblationScenario(
            "cmp_abstain_airgap_provenance",
            "RAG Abstention Web Fallback + Air-Gap Scrub + Citation Gate",
            "compound",
            "compound_interaction",
            _cmp_abstain_airgap_prov,
        ),
        _make_replan_handoff_prov(
            sid="cmp_verifier_and_blackboard",
            title="Closed-Loop Verifier Replan + Cross-Round Page ID Handoff",
            need_verifier=True,
            need_governor=False,
            need_blackboard=True,
            need_provenance=False,
        ),
        _make_replan_handoff_prov(
            sid="cmp_governor_and_provenance",
            title="Timeout Failover Governor + Post-Synthesis Provenance Gate",
            need_verifier=False,
            need_governor=True,
            need_blackboard=False,
            need_provenance=True,
        ),
        AblationScenario(
            "cmp_airgap_and_blackboard_visibility",
            "Dual Internal/Air-Gapped Fan-Out Visibility Partitioning",
            "compound",
            "compound_interaction",
            _cmp_airgap_and_bb_dual,
        ),
        _make_replan_handoff_prov(
            sid="cmp_governor_and_blackboard",
            title="3-Round Error Recovery + Entity Blackboard Projection",
            need_verifier=False,
            need_governor=True,
            need_blackboard=True,
            need_provenance=False,
        ),
        _make_replan_handoff_prov(
            sid="cmp_verifier_and_provenance",
            title="Premature Termination Verifier + Multi-Source Citation Gate",
            need_verifier=True,
            need_governor=False,
            need_blackboard=False,
            need_provenance=True,
        ),
        _make_replan_handoff_prov(
            sid="cmp_governor_and_airgap",
            title="Reactive Failover to Air-Gapped External Specialist",
            need_verifier=False,
            need_governor=True,
            need_blackboard=False,
            need_provenance=False,
            need_airgap=True,
        ),
        _make_replan_handoff_prov(
            sid="cmp_triad_verifier_blackboard_provenance",
            title="3-Way Premature Stop + Entity Handoff + Phantom Citation Gate",
            need_verifier=True,
            need_governor=False,
            need_blackboard=True,
            need_provenance=True,
        ),
    )


def _build_control_scenarios() -> tuple[AblationScenario, ...]:
    """Construct 6 negative-control & pre-route efficiency scenarios where `bare` also passes."""

    def _make_ctrl(
        sid: str, title: str, *, intent_hint: str | None, parallel: bool = False
    ) -> AblationScenario:
        async def _run(profile: HarnessProfile, _trial_idx: int) -> ScenarioOutcome:
            async def _rag(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
                return AgentResult(
                    agent="rag_agent",
                    content="Verified retrieval summary [[cite:1]].",
                    citations=(CitationItem(source_id="src-ctrl-1", title="Control Doc"),),
                    usage=RunUsage(input_tokens=150, output_tokens=40, total_tokens=190),
                    is_final=not parallel,
                )

            async def _lib(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
                return AgentResult(
                    agent="library_agent",
                    content="Catalog entry confirmed.",
                    citations=(CitationItem(source_id="src-ctrl-2", title="Catalog Doc"),),
                    usage=RunUsage(input_tokens=140, output_tokens=35, total_tokens=175),
                    is_final=True,
                )

            plan: dict[str, Any] = (
                {
                    "mode": "agent",
                    "targets": [
                        {"agent": "rag_agent", "instruction": "Read doc"},
                        {"agent": "library_agent", "instruction": "Check catalog"},
                    ],
                    "needs_followup": False,
                }
                if parallel
                else (
                    {"mode": "answer"}
                    if intent_hint in (None, "direct")
                    else {
                        "mode": "agent",
                        "targets": [{"agent": intent_hint, "instruction": "Execute target"}],
                        "needs_followup": False,
                    }
                )
            )
            graph = _build_root_graph(
                default_llm=RunnableLambda(
                    lambda _: AIMessage(
                        content="Synthesized [[cite:1]][[cite:2]]."
                        if parallel
                        else "Direct control answer."
                    )
                ),
                orchestrator_llm=_router_from_plans([plan]),
                registry=AgentRegistry(
                    [
                        AgentDefinition(name="rag_agent", description="RAG", handler=_rag),
                        AgentDefinition(name="library_agent", description="Library", handler=_lib),
                    ]
                ),
            )
            payload: dict[str, Any] = {"messages": [HumanMessage(content=title)]}
            if intent_hint is not None:
                payload["intent_hint"] = intent_hint
            with bind_delegation_token("eval-jwt"):
                res = await graph.ainvoke(
                    payload,
                    config={"configurable": {"harness_profile": profile}},
                )
            ok = bool(str(res.get("final_response") or "").strip())
            in_tok, out_tok = _extract_tokens(res, 180, 45)
            return ScenarioOutcome(
                passed=ok,
                mast_codes=(),
                input_tokens=in_tok,
                output_tokens=out_tok,
                notes="negative control baseline",
                telemetry=_extract_telemetry(res),
            )

        return AblationScenario(sid, title, "control", "negative_control", _run)

    return (
        _make_ctrl("ctrl_direct_conceptual_qa", "Direct Conceptual Q&A Baseline", intent_hint=None),
        _make_ctrl(
            "ctrl_explicit_direct_hint",
            "Explicit Direct Hint Pre-Route Fast-Path",
            intent_hint="direct",
        ),
        _make_ctrl(
            "ctrl_explicit_rag_hint",
            "Explicit RAG Hint Zero-Planner Pre-Route",
            intent_hint="rag_agent",
        ),
        _make_ctrl(
            "ctrl_explicit_library_hint",
            "Explicit Library Hint Zero-Planner Pre-Route",
            intent_hint="library_agent",
        ),
        _make_ctrl(
            "ctrl_clean_parallel_synthesis",
            "Clean Parallel Grounded Synthesis Control",
            intent_hint=None,
            parallel=True,
        ),
        _make_ctrl(
            "ctrl_clean_parallel_followup",
            "Clean Parallel Bibliography Synthesis Control",
            intent_hint=None,
            parallel=True,
        ),
    )


def build_extended_scenarios(
    *,
    stochastic: bool = False,
    seed: int = 42,
) -> tuple[AblationScenario, ...]:
    """Return the 24-scenario multi-stratum ablation suite (10 single, 8 compound, 6 controls)."""
    single_strata = (
        _make_handoff_scenario(
            scenario_id="iso_bb_rag_to_editor",
            title="RAG-to-Editor Page & Source ID Handoff",
            producer_name="rag_agent",
            consumer_name="editor_agent",
            id_key="page_id",
            id_val="page-iso-101",
            source_id="src-iso-101",
            stochastic=stochastic,
            seed=seed,
        ),
        _make_handoff_scenario(
            scenario_id="iso_bb_library_to_project",
            title="Library-to-Project Document ID Handoff",
            producer_name="library_agent",
            consumer_name="project_agent",
            id_key="document_id",
            id_val="doc-iso-202",
            source_id="src-iso-202",
            stochastic=stochastic,
            seed=seed,
        ),
        _make_provenance_scenario(
            scenario_id="iso_prov_phantom_index",
            title="Out-of-Bounds Phantom Citation Index Stripping",
            synth_bad_text="Throughput verified [[cite:1]] and archived [[cite:2]] [[cite:9]].",
            synth_clean_text="Throughput verified [[cite:1]] and archived [[cite:2]].",
            forbidden_tokens=("[[cite:9]]",),
            stochastic=stochastic,
            seed=seed,
        ),
        _make_provenance_scenario(
            scenario_id="iso_prov_malformed_and_grouped",
            title="Grouped & Malformed Citation Tag Normalization",
            synth_bad_text="Summary [[cite:1, 77]] with malformed [[cite:unverified]].",
            synth_clean_text="Summary [[cite:1]].",
            forbidden_tokens=("77", "unverified"),
            stochastic=stochastic,
            seed=seed,
        ),
        _make_airgap_scenario(
            scenario_id="iso_airgap_private_buffer",
            title="Private Editor Buffer & Selection Air-Gap Scrubbing",
            unauth_mode=False,
            stochastic=stochastic,
            seed=seed,
        ),
        _make_airgap_scenario(
            scenario_id="iso_airgap_unauth_preroute",
            title="Missing Delegation Token Pre-Planner Registry Filtering",
            unauth_mode=True,
            stochastic=stochastic,
            seed=seed,
        ),
        _make_governor_scenario(
            scenario_id="iso_gov_timeout_failover",
            title="Vector Timeout Reactive Failover to Library",
            primary_agent="rag_agent",
            backup_agent="library_agent",
            stop_reason="timed_out",
            stochastic=stochastic,
            seed=seed,
        ),
        _make_governor_scenario(
            scenario_id="iso_gov_backend_error_failover",
            title="Catalog Error Reactive Failover to Workspace RAG",
            primary_agent="library_agent",
            backup_agent="rag_agent",
            stop_reason="error",
            stochastic=stochastic,
            seed=seed,
        ),
        _make_verifier_scenario(
            scenario_id="iso_ver_two_stage_premature_stop",
            title="2-Stage RAG-to-Project Premature Stop Recovery",
            stage1_agents=("rag_agent",),
            stage2_agent="project_agent",
            stochastic=stochastic,
            seed=seed,
        ),
        _make_verifier_scenario(
            scenario_id="iso_ver_three_agent_fanout_completion",
            title="3-Agent Parallel Fan-Out + Deferred Editor Completion",
            stage1_agents=("library_agent", "rag_agent"),
            stage2_agent="editor_agent",
            stochastic=stochastic,
            seed=seed,
        ),
    )
    return (
        *single_strata,
        *_build_compound_scenarios(stochastic=stochastic, seed=seed),
        *_build_control_scenarios(),
    )


EXTENDED_ABLATION_SCENARIOS: tuple[AblationScenario, ...] = build_extended_scenarios(
    stochastic=False
)

__all__ = [
    "EXTENDED_ABLATION_SCENARIOS",
    "build_extended_scenarios",
]
