"""Automated AST architectural boundary locks and white-box HarnessTelemetry tests."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.agents.rag.capabilities.retrieval.contracts import (
    RankedPassage,
    RetrievalBatch,
    RetrievalQuery,
)
from ai.agents.rag.workflow.contracts import RagAgentConfig
from ai.agents.rag.workflow.graph import build_rag_graph
from ai.orchestrator.graph import build_root_graph
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.harness import HarnessTelemetry
from ai.shared.contracts.workflow.state import WorkflowState

_CONTAMINATION_IN_SRC_RE = re.compile(
    r"\b(?:[hH][1-5]_(?:blackboard|provenance|scope|execution|closed_loop|enabled)"
    r"|no_h[1-5]|harness_h1_enabled|EASE(?:\s*2027|-ready)?|RQ[1-4]|MAST|FM-[123]\.\d|FC[123]"
    r"|insert_experiment_table|InsertExperimentTableArgs|handle_insert_experiment_table)\b"
)


def _tarjan_sccs(edges: set[tuple[str, str]]) -> list[list[str]]:
    """Compute non-trivial Strongly Connected Components (size > 1) via Tarjan's algorithm."""
    nodes = sorted({u for u, _ in edges} | {v for _, v in edges})
    adj: dict[str, list[str]] = {u: [v for x, v in edges if x == u] for u in nodes}
    counter = [0]
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    onstack: set[str] = set()
    stack: list[str] = []
    sccs: list[list[str]] = []

    def _visit(v: str) -> None:
        indices[v] = lowlink[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        onstack.add(v)
        for w in adj.get(v, ()):
            if w not in indices:
                _visit(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in onstack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                onstack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for node in nodes:
        if node not in indices:
            _visit(node)
    return sccs


def test_concentric_one_way_ast_boundaries_and_zero_contamination() -> None:
    """Enforce strict one-way concentric boundaries and zero chat/paper leakage across `src/ai`."""
    src_root = Path("src/ai")
    assert sorted(p.as_posix() for p in src_root.rglob("__init__.py")) == sorted([
        "src/ai/__init__.py",
            "src/ai/audit/__init__.py",
            "src/ai/audit/persistence/__init__.py",
        "src/ai/orchestrator/context/__init__.py",
        "src/ai/orchestrator/governance/__init__.py",
        "src/ai/orchestrator/governance/control/__init__.py",
        "src/ai/orchestrator/governance/guards/__init__.py",
        "src/ai/orchestrator/governance/policies/__init__.py",
        "src/ai/orchestrator/context/history/__init__.py",
        "src/ai/orchestrator/handoff/__init__.py",
        "src/ai/shared/contracts/workflow/runtime/__init__.py",
        "src/ai/shared/contracts/history/__init__.py",
        "src/ai/shared/contracts/identity/__init__.py",
        "src/ai/orchestrator/pipeline/execution/__init__.py",
        "src/ai/orchestrator/pipeline/validation/__init__.py",
        "src/ai/orchestrator/pipeline/supervisor/__init__.py",
            "src/ai/observability/__init__.py",
            "src/ai/observability/tracing/__init__.py",
    ])
    assert [p.name for p in (src_root / "shared").glob("*.py")] == []
    assert not (src_root / "orchestrator" / "handoff.py").exists()
    assert not (src_root / "orchestrator" / "policies").exists()
    assert not (src_root / "orchestrator" / "contracts").exists()
    assert not (src_root / "orchestrator" / "contracts.py").exists()
    assert not (src_root / "orchestrator" / "rewind.py").exists()
    assert not (src_root / "shared" / "contracts" / "audit.py").exists()
    assert not (src_root / "shared" / "resilience" / "audit_context.py").exists()
    assert not (src_root / "shared" / "resilience" / "logging.py").exists()
    assert not (src_root / "shared" / "persistence" / "audit.py").exists()
    assert not (src_root / "harness" / "verification" / "trace.py").exists()
    for obsolete_governance_module in (
        "lifecycle.py",
        "round.py",
        "route_eligibility.py",
        "supervisor_policy.py",
    ):
        assert not (src_root / "orchestrator" / "governance" / obsolete_governance_module).exists()

    identity_source = (src_root / "shared" / "contracts" / "identity" / "space.py").read_text(
        encoding="utf-8"
    )
    assert "AgentSpaceScope" not in identity_source
    assert "resolve_agent_space_scope" not in identity_source

    delegation_path = src_root / "shared" / "contracts" / "routing" / "delegation.py"
    assert delegation_path.is_file()
    delegation_tree = ast.parse(
        delegation_path.read_text(encoding="utf-8"),
        filename=delegation_path.as_posix(),
    )
    defined_delegation: set[str] = set()
    for stmt in delegation_tree.body:
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            defined_delegation.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id != "__all__":
                    defined_delegation.add(target.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            defined_delegation.add(stmt.target.id)
    assert defined_delegation == {
        "DelegationPlan",
        "DelegationRequest",
        "DelegationTask",
        "DelegationTopology",
    }

    forbidden_contract_sdks = (
        "asyncio",
        "logging",
        "httpx",
        "openai",
        "redis",
        "psycopg",
        "qdrant_client",
        "langgraph.store",
    )
    tool_agent_workflow_allowed: dict[str, tuple[str, ...]] = {
        "experiment": (
            "ai.agents.experiment.workflow",
            "ai.agents.experiment.application",
            "ai.agents.experiment.domain",
            "ai.agents.experiment.prompting",
        ),
        "library": (
            "ai.agents.library.workflow",
            "ai.agents.library.application",
            "ai.agents.library.domain",
            "ai.agents.library.prompting",
            "ai.agents.library.capabilities.tools",
        ),
        "project": (
            "ai.agents.project.workflow",
            "ai.agents.project.application",
            "ai.agents.project.domain",
            "ai.agents.project.prompting",
            "ai.agents.project.capabilities.tools",
        ),
        "editor": (
            "ai.agents.editor.workflow",
            "ai.agents.editor.application",
            "ai.agents.editor.domain",
            "ai.agents.editor.prompting",
            "ai.agents.editor.capabilities.tools",
        ),
    }

    violations: list[str] = []
    contamination: list[str] = []

    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.as_posix()
        text = py_file.read_text(encoding="utf-8")
        for match in _CONTAMINATION_IN_SRC_RE.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            contamination.append(f"{rel}:{line_no} -> {match.group(0)}")

        tree = ast.parse(text, filename=rel)
        if rel.startswith(
            (
                "src/ai/shared/config/",
                "src/ai/shared/contracts/",
                "src/ai/harness/",
                "src/ai/orchestrator/",
            )
        ):
            has_all = any(
                isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets)
                for n in tree.body
            )
            if not has_all:
                violations.append(f"{rel}:1 Ring-0/1/2 module must declare explicit `__all__`")
        if rel.startswith("src/ai/shared/contracts/"):
            for top_node in tree.body:
                if isinstance(top_node, ast.AsyncFunctionDef):
                    violations.append(
                        f"{rel}:{top_node.lineno} async runtime function `{top_node.name}` forbidden in shared.contracts"
                    )
        for node in ast.walk(tree):
            imported_mods: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module:
                imported_mods.append(node.module)
            elif isinstance(node, ast.Import):
                imported_mods.extend(alias.name for alias in node.names)
            for mod in imported_mods:
                if rel.startswith("src/ai/shared/contracts/"):
                    if mod.startswith("ai.") and not mod.startswith(
                        ("ai.shared.contracts", "ai.shared.config")
                    ):
                        violations.append(
                            f"{rel}:{node.lineno} forbidden shared.contracts import `{mod}`"
                        )
                    elif mod.startswith(forbidden_contract_sdks):
                        violations.append(
                            f"{rel}:{node.lineno} transport/store SDK `{mod}` forbidden in shared.contracts"
                        )
                elif rel.startswith("src/ai/harness/") and mod.startswith("ai."):
                    if not mod.startswith(("ai.harness", "ai.shared.contracts")):
                        violations.append(
                            f"{rel}:{node.lineno} Ring-1 harness must depend strictly on shared.contracts (`{mod}`)"
                        )
                elif rel.startswith("src/ai/api/") and mod.startswith(
                    (
                        "ai.agents",
                        "ai.orchestrator",
                        "ai.composition.bootstrap",
                        "ai.composition.builder",
                        "ai.worker",
                        "ai.main",
                        "ai.shared.persistence",
                    )
                ):
                    violations.append(f"{rel}:{node.lineno} forbidden api shortcut `{mod}`")
                elif rel.startswith("src/ai/orchestrator/") and mod.startswith(
                    (
                        "ai.agents",
                        "ai.api",
                        "ai.composition.bootstrap",
                        "ai.composition.builder",
                        "ai.worker",
                        "ai.main",
                        "ai.shared.persistence",
                        "ai.shared.gateway",
                    )
                ):
                    violations.append(
                        f"{rel}:{node.lineno} forbidden orchestrator shortcut `{mod}`"
                    )
                elif rel.startswith("src/ai/agents/"):
                    agent_name = rel.split("/")[3]
                    if mod.startswith("ai.shared.persistence"):
                        violations.append(
                            f"{rel}:{node.lineno} forbidden agent persistence import `{mod}`"
                        )
                    elif mod.startswith("ai.agents.") and not mod.startswith(
                        f"ai.agents.{agent_name}"
                    ):
                        violations.append(
                            f"{rel}:{node.lineno} forbidden cross-agent import `{mod}`"
                        )
                    elif (
                        agent_name in tool_agent_workflow_allowed
                        and f"src/ai/agents/{agent_name}/workflow/" in rel
                        and mod.startswith(f"ai.agents.{agent_name}.")
                        and not mod.startswith(tool_agent_workflow_allowed[agent_name])
                    ):
                        violations.append(
                            f"{rel}:{node.lineno} Zero-Skip violation in {agent_name}.workflow (`{mod}`)"
                        )
                    elif rel.startswith("src/ai/agents/experiment/domain/") and mod.startswith(
                        "ai."
                    ):
                        if not mod.startswith("ai.agents.experiment.domain"):
                            violations.append(
                                f"{rel}:{node.lineno} Ring-0 experiment.domain must have Ce=0 (`{mod}`)"
                            )
                    elif rel.startswith("src/ai/agents/experiment/application/") and mod.startswith(
                        (
                            "ai.agents.experiment.workflow",
                            "ai.agents.experiment.adapters",
                            "ai.agents.experiment.module",
                        )
                    ):
                        violations.append(
                            f"{rel}:{node.lineno} Ring-1 experiment.application outward import `{mod}`"
                        )
                    elif rel.startswith("src/ai/agents/experiment/adapters/") and mod.startswith(
                        (
                            "ai.agents.experiment.application",
                            "ai.agents.experiment.workflow",
                            "ai.agents.experiment.module",
                        )
                    ):
                        violations.append(
                            f"{rel}:{node.lineno} Ring-2b experiment.adapters lateral/outward import `{mod}`"
                        )

    assert violations == [], "AST boundary violations:\n" + "\n".join(violations)
    assert contamination == [], "Conversation contamination in src/:\n" + "\n".join(contamination)


def test_strict_acyclic_dag_across_all_packages_subpackages_and_files() -> None:
    """Guarantee 0 dependency cycles (Tarjan SCCs) at macro package, sub-package, and file levels."""
    root = Path("src/ai")
    groups: list[tuple[str, Path]] = [
        ("top", root),
        ("shared", root / "shared"),
        ("api", root / "api"),
        ("orchestrator", root / "orchestrator"),
        ("harness", root / "harness"),
    ]
    groups.extend((f"agent:{d.name}", d) for d in sorted((root / "agents").iterdir()) if d.is_dir())

    cycle_failures: list[str] = []
    for group_name, base in groups:
        edges: set[tuple[str, str]] = set()
        prefix = "ai." if base == root else "ai." + ".".join(base.relative_to(root).parts) + "."
        for py_file in sorted(base.rglob("*.py")):
            rel = py_file.relative_to(base).parts
            if base == root:
                if rel[0] in ("shared", "agents"):
                    src = f"{rel[0]}.{rel[1]}" if len(rel) > 2 else rel[0]
                elif rel[0].endswith(".py"):
                    src = "composition_root"
                else:
                    src = rel[0]
            else:
                src = rel[0] if len(rel) > 1 else f"file:{rel[0]}"
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                imported: list[str] = []
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and node.module.startswith(prefix)
                ):
                    imported.append(node.module[len(prefix) :])
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith(prefix):
                            imported.append(alias.name[len(prefix) :])
                for target in imported:
                    parts = target.split(".")
                    if base == root:
                        if parts[0] in ("shared", "agents"):
                            dst = (
                                f"{parts[0]}.{parts[1]}"
                                if len(parts) > 1 and (root / parts[0] / parts[1]).is_dir()
                                else parts[0]
                            )
                        elif len(parts) == 1 and (root / f"{parts[0]}.py").exists():
                            dst = "composition_root"
                        else:
                            dst = parts[0]
                    else:
                        dst = parts[0] if (base / parts[0]).is_dir() else f"file:{parts[0]}.py"
                    if src != dst:
                        edges.add((src, dst))
        sccs = _tarjan_sccs(edges)
        if sccs:
            cycle_failures.append(f"{group_name}: {sccs}")

    file_edges: set[tuple[str, str]] = set()
    for py_file in sorted(root.rglob("*.py")):
        src_mod = "ai." + ".".join(py_file.relative_to(root).with_suffix("").parts)
        if src_mod == "ai.__init__":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("ai.")
                and node.module != src_mod
            ):
                file_edges.add((src_mod, node.module))
    file_sccs = _tarjan_sccs(file_edges)
    if file_sccs:
        cycle_failures.append(f"files: {file_sccs}")

    assert cycle_failures == [], "Dependency cycles detected:\n" + "\n".join(cycle_failures)


@pytest.mark.asyncio
async def test_pre_routing_skips_supervisor_llm_on_unauthorized_and_web_fallback_turns() -> None:
    """Pre-router eliminates wasted Supervisor LLM hops when auth is missing or RAG abstains."""
    router_calls = {"count": 0}

    def _counting_router(_inp: LanguageModelInput) -> AIMessage:
        router_calls["count"] += 1
        return AIMessage(
            content=json.dumps(
                {
                    "mode": "agent",
                    "targets": [{"agent": "rag_agent", "instruction": "Check workspace"}],
                    "needs_followup": False,
                }
            )
        )

    async def _project_only(_state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
        return AgentResult(agent="project_agent", content="Tasks", is_final=True)

    # 1. Missing delegation token when only auth-gated specialist exists -> 0 Supervisor LLM calls!
    auth_only_graph = build_root_graph(
        default_llm=RunnableLambda(lambda _: AIMessage(content="Please sign in first.")),
        orchestrator_llm=RunnableLambda(_counting_router),
        registry=AgentRegistry(
            [AgentDefinition(name="project_agent", description="Project", handler=_project_only)]
        ),
    )
    unauth_res = await auth_only_graph.ainvoke(
        {"messages": [HumanMessage(content="List my tasks")]}
    )
    assert router_calls["count"] == 0
    telemetry_1: HarnessTelemetry = unauth_res["harness_telemetry"]
    assert telemetry_1.llm_hops == 0
    assert telemetry_1.pre_route_bypasses == 1

    # 2. Round-1 RAG abstains with web scope enabled -> Round-2 web fallback uses 0 Supervisor LLM calls!
    async def _abstaining_rag(_state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content="Not in workspace.",
            artifacts={"abstained": True},
            is_final=True,
        )

    async def _web_worker(_state: WorkflowState, _cfg: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="web_search_agent",
            content="Found public answer.",
            citations=(
                CitationItem(
                    source_type="web",
                    source_id="https://example.org/p1",
                    title="Public Doc",
                    url="https://example.org/p1",
                ),
            ),
            is_final=True,
        )

    fallback_graph = build_root_graph(
        default_llm=RunnableLambda(
            lambda _: AIMessage(content="Combined fallback [[cite:1]] [[cite:9]].")
        ),
        orchestrator_llm=RunnableLambda(_counting_router),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="RAG", handler=_abstaining_rag),
                AgentDefinition(
                    name="web_search_agent",
                    description="Web",
                    handler=_web_worker,
                    air_gapped=True,
                ),
            ]
        ),
    )
    with bind_delegation_token("jwt-valid"):
        fb_res = await fallback_graph.ainvoke(
            {
                "messages": [HumanMessage(content="Find latest benchmark")],
                "context": {"search_mode": "web", "file_content": "PRIVATE_DRAFT"},
            }
        )

    # Only Round 1 called _counting_router; Round 2 bypassed Supervisor LLM deterministically!
    assert router_calls["count"] == 1
    assert fb_res["route"] == "rag_agent->web_search_agent"
    telemetry_2: HarnessTelemetry = fb_res["harness_telemetry"]
    assert telemetry_2.pre_route_bypasses == 1
    assert telemetry_2.airgap_keys_scrubbed == 1
    assert telemetry_2.phantom_citations_stripped == 1
    assert telemetry_2.blackboard_entries_recorded == 2


@pytest.mark.asyncio
async def test_rag_graph_skips_attempt1_query_rewrite_when_query_prepared() -> None:
    """Pre-classified simple ASCII instructions run RAG in 1 LLM call instead of 2."""

    class _StubRetrievalEngine:
        min_chunks_per_scoped_doc = 1

        async def retrieve(self, query: RetrievalQuery) -> RetrievalBatch:
            p = RankedPassage(
                source_id="doc-1",
                source_type="file",
                title="Latency Paper",
                content=f"Evidence matching {query.primary_query}: latency reduced by 40%.",
                rerank_score=0.95,
                retrieval_score=0.90,
                chunk_index=0,
                page=1,
            )
            return RetrievalBatch(passages=(p,), ranked_desc=(p,), total_candidates=1)

    llm_calls: list[str] = []

    def _rag_llm(inp: LanguageModelInput) -> AIMessage:
        msgs: list[BaseMessage] = list(inp) if isinstance(inp, list) else []
        sys_prompt = str(msgs[0].content) if msgs else str(inp)
        llm_calls.append(sys_prompt)
        if "claim-to-evidence assessor" in sys_prompt.lower():
            return AIMessage(content='{"claims": []}')
        return AIMessage(content="Latency reduced by 40% [[cite:1]].")

    from typing import cast

    from ai.agents.rag.capabilities.retrieval.engine import RetrievalEngine

    subgraph = build_rag_graph(
        RunnableLambda(_rag_llm),
        cast(RetrievalEngine, _StubRetrievalEngine()),
        config=RagAgentConfig(enable_adaptive_routing=True, max_attempts=2),
    )
    result: dict[str, Any] = await subgraph.ainvoke(
        {
            "query": "Report latency reduction percentage",
            "space_id": "sp-1",
            "source_ids": ("doc-1",),
            "query_prepared": True,
            "attempt": 0,
        }
    )
    # A prepared query skips rewrite, but grounding still performs its
    # independent claim-support assessment call.
    assert len(llm_calls) == 2
    assert "40%" in result["final_answer"]
