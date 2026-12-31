"""Routing-topology x harness experiment for a fixed multi-agent RAG task."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_build_root_graph = importlib.import_module("evals.ablation.scenarios")._build_root_graph
LanguageModelInput = importlib.import_module("langchain_core.language_models").LanguageModelInput
_messages = importlib.import_module("langchain_core.messages")
AIMessage = _messages.AIMessage
HumanMessage = _messages.HumanMessage
RunnableConfig = importlib.import_module("langchain_core.runnables").RunnableConfig
RunnableLambda = importlib.import_module("langchain_core.runnables").RunnableLambda
_agent_definition = importlib.import_module("ai.shared.contracts.agents.definition")
AgentDefinition = _agent_definition.AgentDefinition
AgentRegistry = importlib.import_module("ai.shared.contracts.agents.registry").AgentRegistry
AgentResult = importlib.import_module("ai.shared.contracts.agents.result").AgentResult
bind_delegation_token = importlib.import_module("ai.shared.contracts.auth").bind_delegation_token
CitationItem = importlib.import_module("ai.shared.contracts.citation").CitationItem
RunUsage = importlib.import_module("ai.shared.contracts.run_control").RunUsage
WorkflowState = importlib.import_module("ai.shared.contracts.workflow.state").WorkflowState

_MODES = ("direct", "sequential", "parallel", "hybrid")


def _router(plans: list[dict[str, Any]]) -> RunnableLambda[Any, Any]:
    position = {"index": 0}

    def _invoke(_messages: LanguageModelInput) -> AIMessage:
        index = min(position["index"], len(plans) - 1)
        position["index"] += 1
        return AIMessage(content=json.dumps(plans[index]))

    return RunnableLambda(_invoke)


async def run_case(*, mode: str, profile: str) -> dict[str, Any]:
    if mode not in _MODES:
        raise ValueError(f"Unsupported routing mode: {mode}")

    async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content="SciFact macro-F1 is 96.4%.",
            citations=(CitationItem(source_id="src-scifact-1", title="SciFact Eval"),),
            artifacts={"page_id": "page-uuid-88", "source_id": "src-scifact-1"},
            usage=RunUsage(input_tokens=220, output_tokens=50, total_tokens=270),
            is_final=True,
        )

    async def editor_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        instruction = str(getattr(state.get("handoff"), "output", "") or "")
        exact = "page_id=page-uuid-88" in instruction and "source_id=src-scifact-1" in instruction
        return AgentResult(
            agent="editor_agent",
            content="Updated exact page." if exact else "Missing page identity.",
            artifacts={"handoff_ok": exact},
            usage=RunUsage(input_tokens=200, output_tokens=45, total_tokens=245),
            is_final=True,
        )

    async def library_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="library_agent",
            content="SciFact Eval is a verified benchmark source.",
            citations=(CitationItem(source_id="src-catalog-1", title="Research Catalog"),),
            usage=RunUsage(input_tokens=190, output_tokens=40, total_tokens=230),
            is_final=True,
        )

    definitions = [
        AgentDefinition(name="rag_agent", description="Retrieves evidence", handler=rag_handler),
        AgentDefinition(name="editor_agent", description="Updates target page", handler=editor_handler),
        AgentDefinition(name="library_agent", description="Checks catalog", handler=library_handler),
    ]
    if mode == "direct":
        plans = [
            {
                "mode": "agent",
                "targets": [{"agent": "rag_agent", "instruction": "Retrieve and answer directly"}],
            }
        ]
    elif mode == "sequential":
        plans = [
            {
                "mode": "agent",
                "targets": [{"agent": "rag_agent", "instruction": "Retrieve evidence"}],
                "needs_followup": True,
            },
            {
                "mode": "agent",
                "targets": [{"agent": "editor_agent", "instruction": "Update the target page"}],
            },
        ]
    elif mode == "parallel":
        plans = [
            {
                "mode": "agent",
                "targets": [
                    {"agent": "rag_agent", "instruction": "Retrieve evidence"},
                    {"agent": "library_agent", "instruction": "Verify catalog"},
                ],
            }
        ]
    else:
        plans = [
            {
                "mode": "agent",
                "targets": [{"agent": "rag_agent", "instruction": "Retrieve evidence"}],
                "needs_followup": True,
            },
            {
                "mode": "agent",
                "targets": [
                    {"agent": "editor_agent", "instruction": "Update the target page"},
                    {"agent": "library_agent", "instruction": "Verify catalog"},
                ],
            },
        ]

    graph = _build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Completed [[cite:1]].")),
        orchestrator_llm=_router(plans),
        registry=AgentRegistry(definitions),
    )
    with bind_delegation_token("eval-routing-matrix-jwt"):
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="Retrieve evidence and coordinate the research workflow")]},
            config={"configurable": {"harness_profile": profile}},
        )
    outputs = result.get("agent_outputs") or ()
    agents = {output.agent for output in outputs}
    handoff_ok = any(bool(output.artifacts.get("handoff_ok")) for output in outputs)
    if mode == "direct":
        passed = "rag_agent" in agents
    elif mode == "sequential":
        passed = handoff_ok
    elif mode == "parallel":
        passed = {"rag_agent", "library_agent"}.issubset(agents)
    else:
        passed = handoff_ok and "library_agent" in agents
    telemetry = result.get("harness_telemetry")
    return {
        "mode": mode,
        "profile": profile,
        "passed": passed,
        "agents": sorted(agents),
        "handoff_ok": handoff_ok,
        "telemetry": telemetry.model_dump() if hasattr(telemetry, "model_dump") else {},
    }


async def run_matrix(*, trials: int = 3) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for mode in _MODES:
        for profile in ("bare", "full"):
            for trial in range(trials):
                row = await run_case(mode=mode, profile=profile)
                row["trial"] = trial
                rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run direct/sequential/parallel/hybrid topology matrix.")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--json-out", type=Path, default=Path("research/routing-harness-matrix-2026-12-29.json"))
    args = parser.parse_args()
    rows = asyncio.run(run_matrix(trials=max(1, args.trials)))
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for mode in _MODES:
        for profile in ("bare", "full"):
            subset = [row for row in rows if row["mode"] == mode and row["profile"] == profile]
            print(f"{mode:10} {profile:5} {sum(bool(row['passed']) for row in subset)}/{len(subset)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
