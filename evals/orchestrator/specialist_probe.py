"""Controlled specialist-registry benchmark through the real Orchestrator graph."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.orchestrator.graph import build_root_graph
from ai.orchestrator.pipeline.classifier.semantic import SemanticClassifier
from ai.shared.contracts.agents.assignment import AgentTaskAssignment
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.classification import (
    ClassificationContext,
    ClassificationResult,
)
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope
from ai.shared.contracts.routing.decision import RouteDecision
from ai.shared.contracts.run_control import RunUsage
from ai.shared.contracts.workflow.state import WorkflowState


@dataclass(frozen=True)
class SpecialistCase:
    case_id: str
    request: str
    domains: tuple[str, ...]
    topology: str


CASES = (
    SpecialistCase(
        "specialist_sequential_handoff",
        "Nghiên cứu paper, phân tích experiment, rồi cập nhật bản thảo.",
        ("library", "experiment", "editor"),
        "sequential",
    ),
    SpecialistCase(
        "specialist_parallel_fanout",
        "Đối chiếu paper và experiment đồng thời.",
        ("library", "experiment"),
        "parallel",
    ),
)


class _ControlledClassifier(SemanticClassifier):
    async def classify(
        self,
        envelope: InputEnvelope,
        config: RunnableConfig,
        classification_context: ClassificationContext | None = None,
    ) -> ClassificationResult:
        text = envelope.messages[-1].content
        case = CASES[1] if "đồng thời" in text else CASES[0]
        disposition = "multi_agent" if case.topology == "parallel" else "workflow"
        return ClassificationResult.from_flat(
            intent="controlled_multi_agent",
            domains=case.domains,
            capabilities=("research", "experiment", "writing"),
            ambiguity="low",
            oos_status="in_scope",
            missing_slots=(),
            classification_evidence=("controlled_benchmark",),
            confidence=1.0,
            execution_mode="delegate",
            disposition=disposition,
            topology=case.topology,
            complexity="complex",
            risk_level="read",
            requires_evidence=True,
            requires_approval=False,
        )


class _ControlledPlanner:
    async def plan(
        self,
        state: WorkflowState,
        registry: AgentRegistry,
        config: RunnableConfig,
    ) -> tuple[RouteDecision, RunUsage]:
        classification = state["classification_result"]
        remaining = tuple(tuple(stage) for stage in (state.get("remaining_stages") or ()))
        if not remaining:
            remaining = tuple((agent,) for agent in _agents_for(classification.task.domains, registry))
        head = remaining[0] if classification.execution.topology == "sequential" else tuple(
            agent for stage in remaining for agent in stage
        )
        targets = tuple(
            AgentTaskAssignment(agent=agent, instruction=f"Controlled stage for {agent}")
            for agent in head
        )
        return (
            RouteDecision(
                mode="delegate",
                disposition=classification.execution.disposition,
                topology=classification.execution.topology,
                targets=targets,
                needs_followup=True,
                planned_stages=remaining,
                plan_summary="Controlled specialist benchmark",
                reasoning="deterministic benchmark planner",
            ),
            RunUsage(),
        )


def _agents_for(domains: tuple[str, ...], registry: AgentRegistry) -> tuple[str, ...]:
    aliases = {"library": "library_agent", "experiment": "experiment_agent", "editor": "editor_agent"}
    return tuple(aliases[domain] for domain in domains if aliases[domain] in registry.names)


def _handler(agent: str):
    async def run(state: WorkflowState, config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent=agent,
            task_id=str(state.get("active_task_id") or "controlled"),
            content=f"Controlled result from {agent}",
            artifacts={"controlled": True},
        )

    return run


def _registry() -> AgentRegistry:
    return AgentRegistry(
        [
            AgentDefinition(name=name, description=f"Controlled {name}", handler=_handler(name))
            for name in ("library_agent", "experiment_agent", "editor_agent")
        ]
    )


def _envelope(case: SpecialistCase) -> InputEnvelope:
    message = EnvelopeMessage(role="user", content=case.request, sequence=0)
    return InputEnvelope(
        request_id=case.case_id,
        trace_id=f"trace-{case.case_id}",
        conversation_id=f"conversation-{case.case_id}",
        received_at="2026-12-14T00:00:00Z",
        channel="chat",
        stateless=False,
        space=EnvelopeSpace(space_id="orchestrator-specialist-benchmark"),
        raw_messages=(message,),
        messages=(message,),
    )


async def _run_case(graph, case: SpecialistCase) -> dict[str, object]:
    with bind_delegation_token("controlled-benchmark"):
        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content=case.request)],
                "input_envelope": _envelope(case),
            }
        )
    expected = {f"{domain}_agent" for domain in case.domains}
    observed = {output.agent for output in result.get("agent_outputs", [])}
    rounds = tuple(result.get("executed_rounds") or ())
    checks = {
        "all_specialists_invoked": expected <= observed,
        "topology_preserved": result["classification_result"].execution.topology == case.topology,
        "fanout_shape_correct": (
            any("," in round_signature for round_signature in rounds)
            if case.topology == "parallel"
            else all("," not in round_signature for round_signature in rounds)
        ),
        "termination_completed": bool(result.get("final_response")) and bool(rounds),
        "controlled_outputs_only": all(
            output.artifacts.get("controlled") is True for output in result.get("agent_outputs", [])
        ),
    }
    return {
        "case_id": case.case_id,
        "expected_agents": sorted(expected),
        "observed_agents": sorted(observed),
        "rounds": list(rounds),
        "route": result.get("route"),
        "coordination_status": result.get("coordination_status"),
        "routing_decision": (
            result["routing_decision"].model_dump(mode="json")
            if result.get("routing_decision") is not None
            else None
        ),
        "checks": checks,
        "passed": all(checks.values()),
    }


async def _run() -> dict[str, object]:
    llm = RunnableLambda(lambda _input: AIMessage(content="Controlled synthesis"))
    graph = build_root_graph(
        llm=llm,
        planner=_ControlledPlanner(),
        registry=_registry(),
        semantic_classifier=_ControlledClassifier(),
    )
    results = [await _run_case(graph, case) for case in CASES]
    return {
        "dataset": "flux-controlled-specialist-registry",
        "scope": "real_graph_delegation_and_termination",
        "cases": len(results),
        "passed": sum(bool(result["passed"]) for result in results),
        "metrics": {
            "specialist_invocation": sum(result["checks"]["all_specialists_invoked"] for result in results) / len(results),
            "topology_preservation": sum(result["checks"]["topology_preserved"] for result in results) / len(results),
            "fanout_shape": sum(result["checks"]["fanout_shape_correct"] for result in results) / len(results),
            "termination_completion": sum(result["checks"]["termination_completed"] for result in results) / len(results),
        },
        "note": "Controlled specialists return fixed contracts; agent answer quality and live provider are excluded.",
        "results": results,
    }


def main() -> int:
    payload = asyncio.run(_run())
    output = Path("evals/research/orchestrator_specialist_probe_2026-12-14.json")
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] == payload["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
