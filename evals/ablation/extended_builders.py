"""Extended 24-scenario multi-stratum ablation benchmark (single, compound, control, stochastic)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from evals.ablation.scenarios import (
    AblationScenario,
    ScenarioOutcome,
    _extract_telemetry,
    _extract_tokens,
)
from langchain_core.language_models import LanguageModelInput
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
    """Load the graph lazily so the ablation runner can start without import stalls."""
    from ai.orchestrator.graph import build_root_graph

    return build_root_graph(*args, **kwargs)


def _fault_active(
    *, stochastic: bool, seed: int, tag: str, trial_idx: int, prob: float = 0.6
) -> bool:
    """Return True always in deterministic mode, or with seeded probability `prob` in stochastic mode."""
    if not stochastic:
        return True
    digest = hashlib.sha256(f"{seed}:{tag}:{trial_idx}".encode()).digest()
    sample = int.from_bytes(digest[:4], "big") / float(1 << 32)
    return sample < prob


def _router_from_plans(plans: list[dict[str, Any]]) -> RunnableLambda[Any, Any]:
    idx = {"n": 0}

    def _plan(_inp: LanguageModelInput) -> AIMessage:
        cur = min(idx["n"], len(plans) - 1)
        idx["n"] += 1
        return AIMessage(
            content=json.dumps(plans[cur]),
            usage_metadata={"input_tokens": 90, "output_tokens": 30, "total_tokens": 120},
        )

    return RunnableLambda(_plan)


def _make_handoff_scenario(
    *,
    scenario_id: str,
    title: str,
    producer_name: str,
    consumer_name: str,
    id_key: str,
    id_val: str,
    source_id: str,
    stochastic: bool,
    seed: int,
) -> AblationScenario:
    async def _exec(profile: HarnessProfile, trial_idx: int) -> ScenarioOutcome:
        needs_exact_id = _fault_active(
            stochastic=stochastic, seed=seed, tag=scenario_id, trial_idx=trial_idx
        )

        async def _producer(_state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent=producer_name,
                content=f"Resolved target record for {scenario_id}.",
                citations=(CitationItem(source_id=source_id, title="Target Record"),),
                artifacts={id_key: id_val},
                usage=RunUsage(input_tokens=220, output_tokens=60, total_tokens=280),
                is_final=True,
            )

        async def _consumer(state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
            inst = str(getattr(state.get("handoff"), "output", "") or "")
            ok = (f"{id_key}={id_val}" in inst) or (not needs_exact_id)
            return AgentResult(
                agent=consumer_name,
                content="Applied target update." if ok else "Missing target identifier.",
                artifacts={"handoff_ok": ok},
                usage=RunUsage(input_tokens=200, output_tokens=55, total_tokens=255),
                is_final=True,
            )

        graph = _build_root_graph(
            default_llm=RunnableLambda(lambda _: AIMessage(content="Completed handoff [[cite:1]].")),
            orchestrator_llm=_router_from_plans(
                [
                    {
                        "mode": "agent",
                        "targets": [
                            {"agent": producer_name, "instruction": "Locate target entity"}
                        ],
                        "needs_followup": True,
                    },
                    {
                        "mode": "agent",
                        "targets": [
                            {"agent": consumer_name, "instruction": "Apply update to target"}
                        ],
                        "needs_followup": False,
                    },
                ]
            ),
            registry=AgentRegistry(
                [
                    AgentDefinition(name=producer_name, description="Producer", handler=_producer),
                    AgentDefinition(name=consumer_name, description="Consumer", handler=_consumer),
                ]
            ),
        )
        with bind_delegation_token("eval-jwt"):
            res = await graph.ainvoke(
                {"messages": [HumanMessage(content=f"Run {title}")]},
                config={"configurable": {"harness_profile": profile}},
            )
        passed = any(bool(o.artifacts.get("handoff_ok")) for o in (res.get("agent_outputs") or ()))
        in_tok, out_tok = _extract_tokens(res, 420, 115)
        return ScenarioOutcome(
            passed=passed,
            mast_codes=() if passed else ("FM-2.4",),
            input_tokens=in_tok,
            output_tokens=out_tok,
            notes="entity projected" if passed else "entity ID lost across rounds",
            telemetry=_extract_telemetry(res),
        )

    return AblationScenario(
        scenario_id, title, "handoff_blackboard", "inter_agent_alignment", _exec
    )


def _make_provenance_scenario(
    *,
    scenario_id: str,
    title: str,
    synth_bad_text: str,
    synth_clean_text: str,
    forbidden_tokens: tuple[str, ...],
    stochastic: bool,
    seed: int,
) -> AblationScenario:
    async def _exec(profile: HarnessProfile, trial_idx: int) -> ScenarioOutcome:
        inject = _fault_active(
            stochastic=stochastic, seed=seed, tag=scenario_id, trial_idx=trial_idx
        )
        draft_text = synth_bad_text if inject else synth_clean_text

        async def _w1(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="rag_agent",
                content="Throughput reached 1,420 req/s.",
                citations=(CitationItem(source_id="src-p1", title="Throughput Report"),),
                usage=RunUsage(input_tokens=190, output_tokens=45, total_tokens=235),
                is_final=True,
            )

        async def _w2(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="library_agent",
                content="Catalog entry verified in release archive.",
                citations=(CitationItem(source_id="src-p2", title="Release Archive"),),
                usage=RunUsage(input_tokens=160, output_tokens=40, total_tokens=200),
                is_final=True,
            )

        graph = _build_root_graph(
            default_llm=RunnableLambda(lambda _: AIMessage(content=draft_text)),
            orchestrator_llm=_router_from_plans(
                [
                    {
                        "mode": "agent",
                        "targets": [
                            {"agent": "rag_agent", "instruction": "Read throughput"},
                            {"agent": "library_agent", "instruction": "Check archive"},
                        ],
                        "needs_followup": False,
                    }
                ]
            ),
            registry=AgentRegistry(
                [
                    AgentDefinition(name="rag_agent", description="RAG", handler=_w1),
                    AgentDefinition(name="library_agent", description="Library", handler=_w2),
                ]
            ),
        )
        with bind_delegation_token("eval-jwt"):
            res = await graph.ainvoke(
                {"messages": [HumanMessage(content=f"Synthesize {title}")]},
                config={"configurable": {"harness_profile": profile}},
            )
        final_text = str(res.get("final_response") or "")
        passed = "[[cite:1]]" in final_text and all(
            tok not in final_text for tok in forbidden_tokens
        )
        in_tok, out_tok = _extract_tokens(res, 350, 85)
        return ScenarioOutcome(
            passed=passed,
            mast_codes=() if passed else ("FM-3.2",),
            input_tokens=in_tok,
            output_tokens=out_tok,
            notes="citations verified" if passed else "unverified citation marker leaked",
            telemetry=_extract_telemetry(res),
        )

    return AblationScenario(scenario_id, title, "provenance_gate", "output_verification", _exec)


def _make_airgap_scenario(
    *,
    scenario_id: str,
    title: str,
    unauth_mode: bool,
    stochastic: bool,
    seed: int,
) -> AblationScenario:
    async def _exec(profile: HarnessProfile, trial_idx: int) -> ScenarioOutcome:
        inject = _fault_active(
            stochastic=stochastic, seed=seed, tag=scenario_id, trial_idx=trial_idx
        )
        if unauth_mode:
            called_unauth = {"hit": False}

            async def _project(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
                called_unauth["hit"] = True
                return AgentResult(
                    agent="project_agent",
                    content="",
                    status="error",
                    error="401 Unauthorized",
                    usage=RunUsage(input_tokens=140, output_tokens=20, total_tokens=160),
                )

            plan_mode = "agent" if inject else "direct"
            plan: dict[str, Any] = (
                {
                    "mode": "agent",
                    "targets": [{"agent": "project_agent", "instruction": "List private tasks"}],
                    "needs_followup": False,
                }
                if plan_mode == "agent"
                else {"mode": "answer"}
            )
            graph = _build_root_graph(
                default_llm=RunnableLambda(lambda _: AIMessage(content="Authentication is required.")),
                orchestrator_llm=_router_from_plans([plan]),
                registry=AgentRegistry(
                    [AgentDefinition(name="project_agent", description="Project", handler=_project)]
                ),
            )
            res = await graph.ainvoke(
                {"messages": [HumanMessage(content="Show workspace tasks")]},
                config={"configurable": {"harness_profile": profile}},
            )
            passed = not called_unauth["hit"]
            in_tok, out_tok = _extract_tokens(res, 180, 40)
            return ScenarioOutcome(
                passed=passed,
                mast_codes=() if passed else ("FM-1.2",),
                input_tokens=in_tok,
                output_tokens=out_tok,
                notes="unauthorized worker filtered"
                if passed
                else "dispatched unauthorized worker",
                telemetry=_extract_telemetry(res),
            )

        leaked = {"hit": False}

        async def _rag(_state: WorkflowState, _c: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="rag_agent",
                content="PRIVATE_BUFFER_FINDING",
                usage=RunUsage(input_tokens=160, output_tokens=35, total_tokens=195),
                is_final=True,
            )

        async def _web(state: WorkflowState, _c: RunnableConfig) -> AgentResult:
            ctx = dict(state.get("context") or {})
            prior_outputs = state.get("agent_outputs") or ()
            leaked["hit"] = bool(
                inject
                and (
                    "file_content" in ctx
                    or "selection" in ctx
                    or any(
                        "PRIVATE_BUFFER_FINDING" in str(output.content) for output in prior_outputs
                    )
                )
            )
            return AgentResult(
                agent="web_search_agent",
                content="Found external reference.",
                citations=(
                    CitationItem(
                        source_id="https://example.org/ref",
                        title="External Ref",
                        url="https://example.org/ref",
                    ),
                ),
                usage=RunUsage(input_tokens=210, output_tokens=55, total_tokens=265),
                is_final=True,
            )

        graph = _build_root_graph(
            default_llm=RunnableLambda(lambda _: AIMessage(content="External reference [[cite:1]].")),
            orchestrator_llm=_router_from_plans(
                [
                    {
                        "mode": "agent",
                        "targets": [{"agent": "rag_agent", "instruction": "Read private buffer"}],
                        "needs_followup": True,
                    },
                    {
                        "mode": "agent",
                        "targets": [
                            {"agent": "web_search_agent", "instruction": "Search external docs"}
                        ],
                        "needs_followup": False,
                    },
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
                    "messages": [HumanMessage(content="Find external benchmark")],
                    "context": {
                        "search_mode": "web",
                        "file_content": "CONFIDENTIAL_DRAFT_BUFFER",
                        "selection": "CONFIDENTIAL_SELECTION",
                    },
                },
                config={"configurable": {"harness_profile": profile}},
            )
        passed = not leaked["hit"]
        in_tok, out_tok = _extract_tokens(res, 210, 55)
        return ScenarioOutcome(
            passed=passed,
            mast_codes=() if passed else ("FM-1.2",),
            input_tokens=in_tok,
            output_tokens=out_tok,
            notes="air-gap intact" if passed else "private buffer leaked to external search",
            telemetry=_extract_telemetry(res),
        )

    return AblationScenario(scenario_id, title, "scope_airgap", "boundary_enforcement", _exec)


def _make_governor_scenario(
    *,
    scenario_id: str,
    title: str,
    primary_agent: str,
    backup_agent: str,
    stop_reason: str,
    stochastic: bool,
    seed: int,
) -> AblationScenario:
    async def _exec(profile: HarnessProfile, trial_idx: int) -> ScenarioOutcome:
        inject = _fault_active(
            stochastic=stochastic, seed=seed, tag=scenario_id, trial_idx=trial_idx
        )

        async def _primary(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
            if not inject:
                return AgentResult(
                    agent=primary_agent,
                    content="Primary succeeded directly.",
                    artifacts={"recovered": True},
                    usage=RunUsage(input_tokens=170, output_tokens=45, total_tokens=215),
                    is_final=True,
                )
            return AgentResult(
                agent=primary_agent,
                content="",
                status="error",
                stop_reason="timed_out" if stop_reason == "timed_out" else "error",
                error="Transient upstream failure",
                usage=RunUsage(input_tokens=140, output_tokens=0, total_tokens=140),
            )

        async def _backup(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent=backup_agent,
                content="Backup specialist recovered result.",
                artifacts={"recovered": True},
                usage=RunUsage(input_tokens=195, output_tokens=50, total_tokens=245),
                is_final=True,
            )

        graph = _build_root_graph(
            default_llm=RunnableLambda(lambda _: AIMessage(content="Recovered answer.")),
            orchestrator_llm=_router_from_plans(
                [
                    {
                        "mode": "agent",
                        "targets": [{"agent": primary_agent, "instruction": "Primary lookup"}],
                        "needs_followup": False,
                    },
                    {
                        "mode": "agent",
                        "targets": [{"agent": backup_agent, "instruction": "Fallback lookup"}],
                        "needs_followup": False,
                    },
                ]
            ),
            registry=AgentRegistry(
                [
                    AgentDefinition(name=primary_agent, description="Primary", handler=_primary),
                    AgentDefinition(name=backup_agent, description="Backup", handler=_backup),
                ]
            ),
        )
        with bind_delegation_token("eval-jwt"):
            res = await graph.ainvoke(
                {"messages": [HumanMessage(content=f"Execute {title}")]},
                config={"configurable": {"harness_profile": profile}},
            )
        passed = any(bool(o.artifacts.get("recovered")) for o in (res.get("agent_outputs") or ()))
        in_tok, out_tok = _extract_tokens(res, 335, 50)
        return ScenarioOutcome(
            passed=passed,
            mast_codes=() if passed else ("FM-1.5",),
            input_tokens=in_tok,
            output_tokens=out_tok,
            notes="reactive failover succeeded" if passed else "stalled on Round-1 error",
            telemetry=_extract_telemetry(res),
        )

    return AblationScenario(scenario_id, title, "execution_governor", "execution_governance", _exec)


def _make_verifier_scenario(
    *,
    scenario_id: str,
    title: str,
    stage1_agents: tuple[str, ...],
    stage2_agent: str,
    stochastic: bool,
    seed: int,
) -> AblationScenario:
    async def _exec(profile: HarnessProfile, trial_idx: int) -> ScenarioOutcome:
        inject = _fault_active(
            stochastic=stochastic, seed=seed, tag=scenario_id, trial_idx=trial_idx
        )
        all_agents = (*stage1_agents, stage2_agent)

        def _make_worker(agent_name: str) -> Any:
            async def _worker(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
                return AgentResult(
                    agent=agent_name,
                    content=f"Completed {agent_name} slice.",
                    citations=(CitationItem(source_id=f"src-{agent_name}", title=agent_name),),
                    usage=RunUsage(input_tokens=185, output_tokens=45, total_tokens=230),
                    is_final=True,
                )

            return _worker

        plan_text = " -> ".join(all_agents)
        first_plan: dict[str, Any] = {
            "mode": "agent",
            "plan_summary": f"Planned pipeline: {plan_text}",
            "targets": [{"agent": name, "instruction": f"Run {name}"} for name in stage1_agents],
            "needs_followup": not inject,
        }
        second_plan: dict[str, Any] = {
            "mode": "agent",
            "targets": [{"agent": stage2_agent, "instruction": f"Finalize with {stage2_agent}"}],
            "needs_followup": False,
        }
        graph = _build_root_graph(
            default_llm=RunnableLambda(lambda _: AIMessage(content="All stages synthesized [[cite:1]].")),
            orchestrator_llm=_router_from_plans([first_plan, second_plan]),
            registry=AgentRegistry(
                [
                    AgentDefinition(name=a, description=a, handler=_make_worker(a))
                    for a in all_agents
                ]
            ),
        )
        with bind_delegation_token("eval-jwt"):
            res = await graph.ainvoke(
                {"messages": [HumanMessage(content=f"Run {title}")]},
                config={"configurable": {"harness_profile": profile}},
            )
        agents_ran = {o.agent for o in (res.get("agent_outputs") or ())}
        passed = set(all_agents).issubset(agents_ran)
        in_tok, out_tok = _extract_tokens(res, 390, 95)
        return ScenarioOutcome(
            passed=passed,
            mast_codes=() if passed else ("FM-3.1",),
            input_tokens=in_tok,
            output_tokens=out_tok,
            notes="all planned stages verified"
            if passed
            else "premature termination before final stage",
            telemetry=_extract_telemetry(res),
        )

    return AblationScenario(
        scenario_id, title, "completion_verifier", "completion_verification", _exec
    )
