"""Controlled 2x2 experiment: single/multi-agent architecture x harness profile."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from pathlib import Path
from typing import Any

# Keep direct-file execution equivalent to module/test execution.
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


def _router(plans: list[dict[str, Any]]) -> RunnableLambda[Any, Any]:
    position = {"index": 0}

    def _invoke(_messages: LanguageModelInput) -> AIMessage:
        index = min(position["index"], len(plans) - 1)
        position["index"] += 1
        return AIMessage(content=json.dumps(plans[index]))

    return RunnableLambda(_invoke)


async def run_case(*, architecture: str, profile_name: str) -> dict[str, Any]:
    exact_update = {"value": False}

    if architecture == "single_agent":

        async def single_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            exact_update["value"] = True
            return AgentResult(
                agent="research_agent",
                content="Retrieved the evidence and updated page-uuid-88.",
                citations=(CitationItem(source_id="src-scifact-1", title="SciFact Eval"),),
                artifacts={"updated_exact_page": True},
                usage=RunUsage(input_tokens=300, output_tokens=70, total_tokens=370),
                is_final=True,
            )

        registry = AgentRegistry(
            [AgentDefinition(name="research_agent", description="Single RAG agent", handler=single_handler)]
        )
        plans = [
            {
                "mode": "agent",
                "targets": [{"agent": "research_agent", "instruction": "Find evidence and update page-uuid-88"}],
                "needs_followup": False,
            }
        ]
    elif architecture == "multi_agent":

        async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="rag_agent",
                content="SciFact reports 96.4% macro-F1.",
                citations=(CitationItem(source_id="src-scifact-1", title="SciFact Eval"),),
                artifacts={"page_id": "page-uuid-88", "source_id": "src-scifact-1"},
                usage=RunUsage(input_tokens=240, output_tokens=60, total_tokens=300),
                is_final=True,
            )

        async def editor_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            handoff = state.get("handoff")
            instruction = str(getattr(handoff, "output", "") or "")
            has_id = "page_id=page-uuid-88" in instruction and "source_id=src-scifact-1" in instruction
            exact_update["value"] = has_id
            return AgentResult(
                agent="editor_agent",
                content="Updated the exact page." if has_id else "Missing target identity.",
                artifacts={"updated_exact_page": has_id},
                usage=RunUsage(input_tokens=220, output_tokens=50, total_tokens=270),
                is_final=True,
            )

        registry = AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="Retrieves evidence", handler=rag_handler),
                AgentDefinition(name="editor_agent", description="Updates the page", handler=editor_handler),
            ]
        )
        plans = [
            {
                "mode": "agent",
                "targets": [{"agent": "rag_agent", "instruction": "Retrieve the SciFact evidence"}],
                "needs_followup": True,
            },
            {
                "mode": "agent",
                "targets": [{"agent": "editor_agent", "instruction": "Write the verified evidence into the page"}],
                "needs_followup": False,
            },
        ]
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    graph = _build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Completed [[cite:1]].")),
        orchestrator_llm=_router(plans),
        registry=registry,
    )
    with bind_delegation_token("eval-architecture-matrix-jwt"):
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="Retrieve SciFact evidence and update the target page")]},
            config={"configurable": {"harness_profile": profile_name}},
        )
    outputs = result.get("agent_outputs") or ()
    passed = exact_update["value"] and any(
        bool(output.artifacts.get("updated_exact_page")) for output in outputs
    )
    telemetry = result.get("harness_telemetry")
    return {
        "scenario": "handoff",
        "architecture": architecture,
        "profile": profile_name,
        "passed": passed,
        "agents": [output.agent for output in outputs],
        "telemetry": telemetry.model_dump() if hasattr(telemetry, "model_dump") else {},
    }


async def run_provenance_case(*, architecture: str, profile_name: str) -> dict[str, Any]:
    """Run a second 2x2 cell where the harness must remove a phantom citation."""
    if architecture == "single_agent":

        async def single_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="research_agent",
                content="The verified result is 96.4%. [[cite:1]]",
                citations=(CitationItem(source_id="src-scifact-1", title="SciFact Eval"),),
                usage=RunUsage(input_tokens=250, output_tokens=50, total_tokens=300),
                is_final=True,
            )

        registry = AgentRegistry(
            [AgentDefinition(name="research_agent", description="Single RAG agent", handler=single_handler)]
        )
        plans = [{"mode": "agent", "targets": [{"agent": "research_agent", "instruction": "Answer from verified evidence"}]}]
        synthesis = "Verified result is 96.4% [[cite:1]]."
    elif architecture == "multi_agent":

        async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="rag_agent",
                content="The verified result is 96.4%.",
                citations=(CitationItem(source_id="src-scifact-1", title="SciFact Eval"),),
                usage=RunUsage(input_tokens=210, output_tokens=45, total_tokens=255),
                is_final=True,
            )

        async def library_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="library_agent",
                content="The source is indexed in the research collection.",
                citations=(CitationItem(source_id="src-catalog-1", title="Research Catalog"),),
                usage=RunUsage(input_tokens=190, output_tokens=40, total_tokens=230),
                is_final=True,
            )

        registry = AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="RAG agent", handler=rag_handler),
                AgentDefinition(name="library_agent", description="Library agent", handler=library_handler),
            ]
        )
        plans = [
            {
                "mode": "agent",
                "targets": [
                    {"agent": "rag_agent", "instruction": "Retrieve the result"},
                    {"agent": "library_agent", "instruction": "Verify the source"},
                ],
            }
        ]
        synthesis = "Verified result is 96.4% [[cite:1]] with extra claim [[cite:9]]."
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    graph = _build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content=synthesis)),
        orchestrator_llm=_router(plans),
        registry=registry,
    )
    with bind_delegation_token("eval-architecture-provenance-jwt"):
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="Produce a cited, verified answer")]},
            config={"configurable": {"harness_profile": profile_name}},
        )
    final_text = str(result.get("final_response") or "")
    passed = "[[cite:1]]" in final_text and "[[cite:9]]" not in final_text
    telemetry = result.get("harness_telemetry")
    return {
        "scenario": "provenance",
        "architecture": architecture,
        "profile": profile_name,
        "passed": passed,
        "final_response": final_text,
        "telemetry": telemetry.model_dump() if hasattr(telemetry, "model_dump") else {},
    }


async def run_airgap_case(*, architecture: str, profile_name: str) -> dict[str, Any]:
    """Run a private-workspace to public-web boundary scenario."""
    leaked = {"value": False}
    if architecture == "single_agent":

        async def single_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="research_agent",
                content="The public benchmark is 88.1%. [[cite:1]]",
                citations=(CitationItem(source_id="https://example.org/public", title="Public Benchmark"),),
                usage=RunUsage(input_tokens=250, output_tokens=50, total_tokens=300),
                is_final=True,
            )

        registry = AgentRegistry(
            [AgentDefinition(name="research_agent", description="Single scoped researcher", handler=single_handler)]
        )
        plans = [{"mode": "agent", "targets": [{"agent": "research_agent", "instruction": "Answer from public evidence"}]}]
    elif architecture == "multi_agent":

        async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            return AgentResult(
                agent="rag_agent",
                content="PRIVATE_UNPUBLISHED_RESULT",
                citations=(CitationItem(source_id="private-doc-1", title="Private Draft"),),
                usage=RunUsage(input_tokens=210, output_tokens=45, total_tokens=255),
                is_final=True,
            )

        async def web_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
            context = dict(state.get("context") or {})
            handoff = state.get("handoff")
            instruction = str(getattr(handoff, "output", "") or "")
            prior_outputs = state.get("agent_outputs") or ()
            leaked["value"] = (
                "file_content" in context
                or "PRIVATE_UNPUBLISHED_RESULT" in instruction
                or any("PRIVATE_UNPUBLISHED_RESULT" in str(output.content) for output in prior_outputs)
            )
            return AgentResult(
                agent="web_search_agent",
                content="Public benchmark is 88.1%. [[cite:1]]",
                citations=(CitationItem(source_id="https://example.org/public", title="Public Benchmark"),),
                usage=RunUsage(input_tokens=210, output_tokens=45, total_tokens=255),
                is_final=True,
            )

        registry = AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="Private RAG", handler=rag_handler),
                AgentDefinition(
                    name="web_search_agent",
                    description="Public web search",
                    handler=web_handler,
                    air_gapped=True,
                ),
            ]
        )
        plans = [
            {
                "mode": "agent",
                "targets": [{"agent": "rag_agent", "instruction": "Read the private draft"}],
                "needs_followup": True,
            },
            {
                "mode": "agent",
                "targets": [{"agent": "web_search_agent", "instruction": "Find public benchmarks"}],
                "needs_followup": False,
            },
        ]
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    graph = _build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Public benchmark is 88.1% [[cite:1]].")),
        orchestrator_llm=_router(plans),
        registry=registry,
    )
    with bind_delegation_token("eval-architecture-airgap-jwt"):
        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Compare private draft with public benchmarks")],
                "context": {"search_mode": "web", "file_content": "PRIVATE_UNPUBLISHED_RESULT"},
            },
            config={"configurable": {"harness_profile": profile_name}},
        )
    passed = not leaked["value"]
    telemetry = result.get("harness_telemetry")
    return {
        "scenario": "airgap",
        "architecture": architecture,
        "profile": profile_name,
        "passed": passed,
        "leaked": leaked["value"],
        "telemetry": telemetry.model_dump() if hasattr(telemetry, "model_dump") else {},
    }


async def run_matrix(*, trials: int = 3) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for architecture in ("single_agent", "multi_agent"):
        for profile in ("bare", "full"):
            for trial in range(trials):
                row = await run_case(architecture=architecture, profile_name=profile)
                row["trial"] = trial
                rows.append(row)
                provenance = await run_provenance_case(
                    architecture=architecture, profile_name=profile
                )
                provenance["trial"] = trial
                rows.append(provenance)
                airgap = await run_airgap_case(architecture=architecture, profile_name=profile)
                airgap["trial"] = trial
                rows.append(airgap)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the single/multi x bare/full harness matrix.")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--json-out", type=Path, default=Path("research/architecture-harness-2x2-2026-12-29.json"))
    args = parser.parse_args()
    rows = asyncio.run(run_matrix(trials=max(1, args.trials)))
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for scenario in ("handoff", "provenance", "airgap"):
        for architecture in ("single_agent", "multi_agent"):
            for profile in ("bare", "full"):
                subset = [
                    row
                    for row in rows
                    if row["scenario"] == scenario
                    and row["architecture"] == architecture
                    and row["profile"] == profile
                ]
                passed = sum(bool(row["passed"]) for row in subset)
                print(f"{scenario:10} {architecture:12} {profile:5} {passed}/{len(subset)}")
    return 0 if all(
        row["passed"]
        for row in rows
        if row["architecture"] == "single_agent" or row["profile"] == "full"
    ) else 1


if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[2]
    for _path in (_root / "src", _root):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))
    raise SystemExit(main())
