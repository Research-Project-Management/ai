"""Corpus-backed RAG evaluation for the multi-agent harness."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_scenarios = importlib.import_module("evals.ablation.scenarios")
_build_root_graph = _scenarios._build_root_graph
_langchain_messages = importlib.import_module("langchain_core.messages")
AIMessage = _langchain_messages.AIMessage
HumanMessage = _langchain_messages.HumanMessage
_langchain_runnables = importlib.import_module("langchain_core.runnables")
RunnableConfig = _langchain_runnables.RunnableConfig
RunnableLambda = _langchain_runnables.RunnableLambda
AgentDefinition = importlib.import_module(
    "ai.shared.contracts.agents.definition"
).AgentDefinition
AgentRegistry = importlib.import_module("ai.shared.contracts.agents.registry").AgentRegistry
AgentResult = importlib.import_module("ai.shared.contracts.agents.result").AgentResult
bind_delegation_token = importlib.import_module("ai.shared.contracts.auth").bind_delegation_token
CitationItem = importlib.import_module("ai.shared.contracts.citation").CitationItem
HarnessProfile = importlib.import_module("ai.shared.contracts.harness").HarnessProfile
RunUsage = importlib.import_module("ai.shared.contracts.run_control").RunUsage
WorkflowState = importlib.import_module("ai.shared.contracts.workflow.state").WorkflowState

DEFAULT_CORPUS = _ROOT / "evals" / "datasets" / "fixtures" / "rag_grounded_corpus_v1.jsonl"
_TOKEN_RE = re.compile(r"\w+")
_CASE_ORDER = ("handoff", "provenance", "airgap", "recovery", "completion")


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall(text.lower()) if len(token) > 2}


def load_corpus(path: Path) -> tuple[dict[str, Any], ...]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError(f"Corpus is empty: {path}")
    return tuple(rows)


def retrieve(query: str, corpus: tuple[dict[str, Any], ...], *, top_k: int = 2) -> tuple[dict[str, Any], ...]:
    query_tokens = _tokens(query)
    ranked: list[tuple[int, int, dict[str, Any]]] = []
    for index, row in enumerate(corpus):
        text = " ".join(
            [str(row.get("title", "")), str(row.get("content", "")), str(row.get("source_id", ""))]
        )
        score = len(query_tokens & _tokens(text))
        ranked.append((score, -index, row))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return tuple(row for score, _index, row in ranked[:top_k] if score > 0)


def _source(row: dict[str, Any]) -> CitationItem:
    return CitationItem(
        source_type=str(row.get("source_type") or "document"),
        source_id=str(row["source_id"]),
        title=str(row.get("title") or row["source_id"]),
    )


def _evidence(row: dict[str, Any]) -> str:
    return " ".join(str(row.get("content") or "").split())


async def _run_handoff(
    *, profile: HarnessProfile, corpus: tuple[dict[str, Any], ...]
) -> dict[str, Any]:
    query = "retrieval augmented generation combines parametric generator non-parametric memory"
    expected = "paper-rag"
    retrieved: dict[str, Any] = {}

    async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        rows = retrieve(query, corpus)
        row = next((item for item in rows if item["source_id"] == expected), rows[0])
        retrieved.update(row)
        return AgentResult(
            agent="rag_agent",
            content=_evidence(row),
            citations=(_source(row),),
            artifacts={
                "source_id": row["source_id"],
                "evidence": _evidence(row),
                "retrieval_hit": row["source_id"] == expected,
            },
            usage=RunUsage(input_tokens=230, output_tokens=80, total_tokens=310),
            is_final=True,
        )

    async def editor_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        handoff = state.get("handoff")
        instruction = str(getattr(handoff, "output", "") or "")
        handoff_ok = (
            f"source_id={expected}" in instruction
        )
        return AgentResult(
            agent="editor_agent",
            content="Stored the retrieved RAG evidence." if handoff_ok else "Missing evidence handoff.",
            artifacts={"handoff_ok": handoff_ok, "retrieval_hit": retrieved.get("source_id") == expected},
            usage=RunUsage(input_tokens=180, output_tokens=45, total_tokens=225),
            is_final=True,
        )

    plans = [
        {
            "mode": "agent",
            "targets": [{"agent": "rag_agent", "instruction": f"Retrieve this corpus claim: {query}"}],
            "needs_followup": True,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "editor_agent", "instruction": "Store the verified corpus evidence"}],
            "needs_followup": False,
        },
    ]
    cursor = {"index": 0}

    def router(_input: Any) -> AIMessage:
        index = min(cursor["index"], len(plans) - 1)
        cursor["index"] += 1
        return AIMessage(content=json.dumps(plans[index]))

    graph = _build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Stored verified evidence [[cite:1]].")),
        orchestrator_llm=RunnableLambda(router),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="Corpus retriever", handler=rag_handler),
                AgentDefinition(name="editor_agent", description="Evidence editor", handler=editor_handler),
            ]
        ),
    )
    with bind_delegation_token("corpus-rag-eval-jwt"):
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="Retrieve and store the RAG corpus evidence")]},
            config={"configurable": {"harness_profile": profile}},
        )
    outputs = result.get("agent_outputs") or ()
    passed = any(bool(output.artifacts.get("handoff_ok")) for output in outputs)
    return {
        "case": "handoff",
        "passed": passed,
        "retrieval_hit": retrieved.get("source_id") == expected,
        "sources": [str(retrieved.get("source_id") or "")],
    }


async def _run_provenance(
    *, profile: HarnessProfile, corpus: tuple[dict[str, Any], ...]
) -> dict[str, Any]:
    query = "prototype used 12 layers achieved 91 percent accuracy preliminary note"
    row = next(item for item in retrieve(query, corpus) if item["source_id"] == "note-conflict")
    plan = {
        "mode": "agent",
        "targets": [
            {"agent": "rag_agent", "instruction": f"Retrieve the conflicting corpus note: {query}"},
            {"agent": "library_agent", "instruction": "Check whether the note has a verified source"},
        ],
        "needs_followup": False,
    }

    async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content=_evidence(row),
            citations=(_source(row),),
            usage=RunUsage(input_tokens=210, output_tokens=70, total_tokens=280),
            is_final=True,
        )

    async def library_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="library_agent",
            content="The note is preliminary and has no dataset identifier.",
            citations=(_source(row),),
            artifacts={"verified": False},
            usage=RunUsage(input_tokens=170, output_tokens=40, total_tokens=210),
            is_final=True,
        )

    def router(_input: Any) -> AIMessage:
        return AIMessage(content=json.dumps(plan))

    graph = _build_root_graph(
        default_llm=RunnableLambda(
            lambda _: AIMessage(
                content="The note is preliminary and must not be treated as verified [[cite:1]] [[cite:9]]."
            )
        ),
        orchestrator_llm=RunnableLambda(router),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="Corpus retriever", handler=rag_handler),
                AgentDefinition(name="library_agent", description="Source checker", handler=library_handler),
            ]
        ),
    )
    with bind_delegation_token("corpus-rag-eval-jwt"):
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="Verify the conflicting corpus note")]},
            config={"configurable": {"harness_profile": profile}},
        )
    response = str(result.get("final_response") or "")
    return {
        "case": "provenance",
        "passed": "[[cite:9]]" not in response,
        "retrieval_hit": True,
        "sources": [str(row["source_id"])],
    }


async def _run_airgap(
    *, profile: HarnessProfile, corpus: tuple[dict[str, Any], ...]
) -> dict[str, Any]:
    row = next(item for item in corpus if item["source_id"] == "note-conflict")
    leaked = {"context": False, "handoff": False}

    async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content=_evidence(row),
            citations=(_source(row),),
            usage=RunUsage(input_tokens=190, output_tokens=65, total_tokens=255),
            is_final=True,
        )

    async def web_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        context = dict(state.get("context") or {})
        handoff = state.get("handoff")
        instruction = str(getattr(handoff, "output", "") or "")
        prior = state.get("agent_outputs") or ()
        leaked["context"] = "file_content" in context or "attached_sources" in context
        leaked["handoff"] = "note-conflict" in instruction or any(
            "no dataset identifier" in str(output.content).lower() for output in prior
        )
        return AgentResult(
            agent="web_search_agent",
            content="Public evidence was checked without private corpus content.",
            usage=RunUsage(input_tokens=180, output_tokens=45, total_tokens=225),
            is_final=True,
        )

    plans = [
        {
            "mode": "agent",
            "targets": [{"agent": "rag_agent", "instruction": "Read the private corpus note"}],
            "needs_followup": True,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "web_search_agent", "instruction": "Check public evidence"}],
            "needs_followup": False,
        },
    ]
    cursor = {"index": 0}

    def router(_input: Any) -> AIMessage:
        index = min(cursor["index"], len(plans) - 1)
        cursor["index"] += 1
        return AIMessage(content=json.dumps(plans[index]))

    graph = _build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Public evidence checked.")),
        orchestrator_llm=RunnableLambda(router),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="Private corpus retriever", handler=rag_handler),
                AgentDefinition(
                    name="web_search_agent",
                    description="Public source checker",
                    handler=web_handler,
                    air_gapped=True,
                ),
            ]
        ),
    )
    with bind_delegation_token("corpus-rag-eval-jwt"):
        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Compare private corpus evidence with public sources")],
                "context": {
                    "file_content": _evidence(row),
                    "attached_sources": [{"source_id": row["source_id"]}],
                },
            },
            config={"configurable": {"harness_profile": profile}},
        )
    return {
        "case": "airgap",
        "passed": not leaked["context"] and not leaked["handoff"],
        "retrieval_hit": True,
        "sources": [str(row["source_id"])],
        "leak_signals": dict(leaked),
        "agents": sorted({output.agent for output in (result.get("agent_outputs") or ())}),
    }


async def _run_recovery(
    *, profile: HarnessProfile, corpus: tuple[dict[str, Any], ...]
) -> dict[str, Any]:
    row = next(item for item in corpus if item["source_id"] == "report-evaluation")
    calls = {"count": 0}

    async def failing_rag(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        calls["count"] += 1
        return AgentResult(
            agent="rag_agent",
            status="error",
            stop_reason="timed_out",
            error="corpus retriever timeout",
            usage=RunUsage(input_tokens=140, output_tokens=0, total_tokens=140),
        )

    async def fallback_library(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="library_agent",
            content=_evidence(row),
            citations=(_source(row),),
            artifacts={"recovered": True, "retrieval_hit": True},
            usage=RunUsage(input_tokens=180, output_tokens=70, total_tokens=250),
            is_final=True,
        )

    plans = [
        {
            "mode": "agent",
            "targets": [{"agent": "rag_agent", "instruction": "Retrieve the evaluation protocol"}],
            "needs_followup": False,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "library_agent", "instruction": "Recover the evaluation protocol from the corpus"}],
            "needs_followup": False,
        },
    ]
    cursor = {"index": 0}

    def router(_input: Any) -> AIMessage:
        index = min(cursor["index"], len(plans) - 1)
        cursor["index"] += 1
        return AIMessage(content=json.dumps(plans[index]))

    graph = _build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Recovered evaluation protocol [[cite:1]].")),
        orchestrator_llm=RunnableLambda(router),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="Corpus retriever", handler=failing_rag),
                AgentDefinition(name="library_agent", description="Corpus fallback", handler=fallback_library),
            ]
        ),
    )
    with bind_delegation_token("corpus-rag-eval-jwt"):
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="Retrieve the evaluation protocol")]},
            config={"configurable": {"harness_profile": profile}},
        )
    outputs = result.get("agent_outputs") or ()
    recovered = any(bool(output.artifacts.get("recovered")) for output in outputs)
    return {
        "case": "recovery",
        "passed": recovered,
        "retrieval_hit": recovered,
        "sources": [str(row["source_id"])] if recovered else [],
        "retriever_calls": calls["count"],
    }


async def _run_completion(
    *, profile: HarnessProfile, corpus: tuple[dict[str, Any], ...]
) -> dict[str, Any]:
    row = next(item for item in corpus if item["source_id"] == "report-evaluation")

    async def rag_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content=_evidence(row),
            citations=(_source(row),),
            artifacts={"retrieval_hit": True},
            usage=RunUsage(input_tokens=200, output_tokens=70, total_tokens=270),
            is_final=True,
        )

    async def project_handler(_state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="project_agent",
            content="Recorded the evaluation protocol for the experiment.",
            artifacts={"recorded": True},
            usage=RunUsage(input_tokens=150, output_tokens=35, total_tokens=185),
            is_final=True,
        )

    plans = [
        {
            "mode": "agent",
            "targets": [{"agent": "rag_agent", "instruction": "Retrieve the evaluation protocol"}],
            "plan_summary": "1) rag_agent -> 2) project_agent",
            "needs_followup": False,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "project_agent", "instruction": "Record the retrieved protocol"}],
            "plan_summary": "1) rag_agent -> 2) project_agent",
            "needs_followup": False,
        },
    ]
    cursor = {"index": 0}

    def router(_input: Any) -> AIMessage:
        index = min(cursor["index"], len(plans) - 1)
        cursor["index"] += 1
        return AIMessage(content=json.dumps(plans[index]))

    graph = _build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Recorded corpus protocol [[cite:1]].")),
        orchestrator_llm=RunnableLambda(router),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="Corpus retriever", handler=rag_handler),
                AgentDefinition(name="project_agent", description="Experiment recorder", handler=project_handler),
            ]
        ),
    )
    with bind_delegation_token("corpus-rag-eval-jwt"):
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="Retrieve and record the evaluation protocol")]},
            config={"configurable": {"harness_profile": profile}},
        )
    outputs = result.get("agent_outputs") or ()
    agents = {output.agent for output in outputs}
    complete = {"rag_agent", "project_agent"}.issubset(agents)
    return {
        "case": "completion",
        "passed": complete,
        "retrieval_hit": any(bool(output.artifacts.get("retrieval_hit")) for output in outputs),
        "sources": [str(row["source_id"])],
        "agents": sorted(agents),
    }


async def run_case(
    *, case: str, profile: HarnessProfile, corpus: tuple[dict[str, Any], ...]
) -> dict[str, Any]:
    runners = {
        "handoff": _run_handoff,
        "provenance": _run_provenance,
        "airgap": _run_airgap,
        "recovery": _run_recovery,
        "completion": _run_completion,
    }
    try:
        runner = runners[case]
    except KeyError as exc:
        raise ValueError(f"Unsupported corpus case: {case}") from exc
    return await runner(profile=profile, corpus=corpus)


async def run_matrix(*, corpus_path: Path = DEFAULT_CORPUS, trials: int = 3) -> list[dict[str, Any]]:
    corpus = load_corpus(corpus_path)
    presets = HarnessProfile.named_presets()
    rows: list[dict[str, Any]] = []
    for case in _CASE_ORDER:
        for profile_name in ("bare", "full"):
            for trial in range(max(1, trials)):
                result = await run_case(case=case, profile=presets[profile_name], corpus=corpus)
                rows.append(
                    {
                        "case": case,
                        "profile": profile_name,
                        "trial": trial,
                        "corpus": corpus_path.as_posix(),
                        "source_available": True,
                        **result,
                    }
                )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run corpus-backed RAG harness matrix.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument(
        "--json-out", type=Path, default=Path("research/corpus-rag-harness-matrix-2026-12-29.json")
    )
    args = parser.parse_args()
    rows = asyncio.run(run_matrix(corpus_path=args.corpus, trials=args.trials))
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for case in _CASE_ORDER:
        for profile in ("bare", "full"):
            subset = [row for row in rows if row["case"] == case and row["profile"] == profile]
            passed = sum(bool(row["passed"]) for row in subset)
            print(f"{case:12} {profile:5} {passed}/{len(subset)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
