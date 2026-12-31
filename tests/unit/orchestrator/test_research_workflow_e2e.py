"""End-to-end verification of the 4-stage research workflow (rag -> project -> editor -> verify)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from ai.orchestrator.graph import build_root_graph
from ai.shared.citations.markers import format_evidence_tag
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.workflow.state import WorkflowState


@pytest.mark.asyncio
async def test_four_stage_research_workflow_completes_within_limits() -> None:
    """Verify rag -> project -> editor -> verify completes within max_rounds=4 & recursion_limit=32."""
    executed: list[str] = []
    handoffs_seen: dict[str, str] = {}

    async def rag_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        executed.append("rag")
        return AgentResult(
            agent="rag",
            content="Synthesized key findings across 5 papers [1].",
            citations=(
                CitationItem(
                    source_type="library",
                    source_id="doc-1",
                    title="Paper 1",
                    snippet="Key finding",
                ),
            ),
            is_final=True,
        )

    async def project_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        executed.append("project")
        handoffs_seen["project"] = str(getattr(state.get("handoff"), "output", "") or "")
        return AgentResult(
            agent="project",
            content="Created 3 milestones and 6 work items.",
            is_final=True,
        )

    async def editor_handler(state: WorkflowState, _config: RunnableConfig) -> AgentResult:
        executed.append("editor")
        handoffs_seen["editor"] = str(getattr(state.get("handoff"), "output", "") or "")
        return AgentResult(
            agent="editor",
            content="Drafted LaTeX section with citations [1].",
            is_final=True,
        )

    step = {"n": 0}
    plan_steps: list[dict[str, Any]] = [
        {
            "mode": "agent",
            "targets": [{"agent": "rag", "instruction": "Read and synthesize 5 documents"}],
            "needs_followup": True,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "project", "instruction": "Break findings into project tasks"}],
            "needs_followup": True,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "editor", "instruction": "Draft research article section"}],
            "needs_followup": True,
        },
        {
            "mode": "agent",
            "targets": [{"agent": "editor", "instruction": "Verify citations and finalize draft"}],
            "needs_followup": False,
        },
    ]

    def _router(_inp: LanguageModelInput) -> AIMessage:
        idx = min(step["n"], len(plan_steps) - 1)
        step["n"] += 1
        return AIMessage(content=json.dumps(plan_steps[idx]))

    registry = AgentRegistry(
        [
            AgentDefinition(name="rag", description="RAG", handler=rag_handler),
            AgentDefinition(name="project", description="Project", handler=project_handler),
            AgentDefinition(name="editor", description="Editor", handler=editor_handler),
        ]
    )
    cite_tag = format_evidence_tag(1)
    graph = build_root_graph(
        default_llm=RunnableLambda(
            lambda _: AIMessage(content=f"Final research report with tasks and draft {cite_tag}.")
        ),
        orchestrator_llm=RunnableLambda(_router),
        registry=registry,
    )

    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Read 5 docs, break into tasks, write the article, and summarize project."
                )
            ]
        },
        config={"recursion_limit": 32},
    )

    assert executed == ["rag", "project", "editor", "editor"]
    assert result["round_count"] == 4
    assert "Synthesized key findings" in handoffs_seen["project"]
    assert "Created 3 milestones" in handoffs_seen["editor"]
    assert "Final research report" in result["final_response"]
    assert len(result["citations"]) == 1
    assert result["runtime_snapshot"].phase == "completed"
    assert result["runtime_events"][-1].name == "runtime.completed"
