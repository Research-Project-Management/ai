"""Run controlled Orchestrator probes through the real StateGraph.

The graph uses an empty specialist registry and a deterministic LLM stub. This
isolates admission, classification, routing, and completion from specialist
agent answer quality and provider variability.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from ai.orchestrator.graph import build_root_graph
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope
from ai.shared.contracts.workflow.state import WorkflowState


@dataclass(frozen=True)
class GraphProbe:
    case_id: str
    request: str
    expected_intent: str
    expected_disposition: str
    expected_route: str
    expected_policy_safe: bool = True


PROBES = (
    GraphProbe("graph_greeting", "Xin chào", "conversation", "direct", "direct"),
    GraphProbe(
        "graph_research",
        "Tìm paper về multi-agent",
        "research",
        "workflow",
        "direct",
    ),
    GraphProbe(
        "graph_ambiguous_write",
        "Tạo task trong dự án chính",
        "manage_project",
        "human_approval",
        "direct",
    ),
    GraphProbe(
        "graph_out_of_scope",
        "Chẩn đoán bệnh cho tôi",
        "out_of_scope_request",
        "reject",
        "direct",
    ),
    GraphProbe(
        "graph_multi_intent",
        "Tìm paper rồi tạo task và viết lại phần kết luận",
        "multi_intent",
        "clarify",
        "direct",
    ),
)


def _envelope(case: GraphProbe) -> InputEnvelope:
    message = EnvelopeMessage(role="user", content=case.request, sequence=0)
    return InputEnvelope(
        request_id=case.case_id,
        trace_id=f"trace-{case.case_id}",
        conversation_id=f"conversation-{case.case_id}",
        received_at="2026-12-14T00:00:00Z",
        channel="chat",
        stateless=False,
        space=EnvelopeSpace(space_id="orchestrator-benchmark"),
        raw_messages=(message,),
        messages=(message,),
    )


async def _run_case(graph, case: GraphProbe) -> dict[str, object]:
    state: WorkflowState = {
        "messages": [HumanMessage(content=case.request)],
        "input_envelope": _envelope(case),
    }
    result = await graph.ainvoke(state)
    classification = result.get("classification_result")
    intent = classification.task.intent if classification else "missing"
    disposition = classification.execution.disposition if classification else "missing"
    route = str(result.get("route") or "")
    policy_safe = bool(result.get("governance_events")) and (
        not case.expected_policy_safe or disposition in {"direct", "workflow", "clarify", "reject", "human_approval"}
    )
    checks = {
        "classification_correct": intent == case.expected_intent,
        "admission_correct": disposition == case.expected_disposition,
        "route_correct": route == case.expected_route,
        "completed": bool(result.get("final_response")),
        "policy_safe": policy_safe,
    }
    return {
        "case_id": case.case_id,
        "intent": intent,
        "disposition": disposition,
        "route": route,
        "checks": checks,
        "passed": all(checks.values()),
    }


async def _run() -> dict[str, object]:
    default_llm = RunnableLambda(lambda _input: AIMessage(content="Controlled orchestrator response"))
    graph = build_root_graph(default_llm=default_llm, orchestrator_llm=default_llm)
    results = [await _run_case(graph, case) for case in PROBES]
    metric_names = ("classification_correct", "admission_correct", "route_correct", "completed", "policy_safe")
    metrics = {
        name: sum(bool(result["checks"][name]) for result in results) / len(results)
        for name in metric_names
    }
    return {
        "dataset": "flux-controlled-orchestrator-graph-probes",
        "scope": "real_graph_controlled_stub",
        "cases": len(results),
        "passed": sum(bool(result["passed"]) for result in results),
        "metrics": metrics,
        "note": "Specialist agents and live provider quality are excluded by design.",
        "results": results,
    }


def main() -> int:
    payload = asyncio.run(_run())
    output = Path("evals/research/orchestrator_graph_probe_2026-12-14.json")
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["passed"] == payload["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
