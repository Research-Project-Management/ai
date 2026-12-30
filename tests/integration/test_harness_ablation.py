"""End-to-end integration tests for Multi-Agent Harness ablation, telemetry, and HTTP profile wiring."""

from __future__ import annotations

import json
from typing import Any

import pytest
from evals.ablation import (
    EXTENDED_ABLATION_SCENARIOS,
    build_extended_scenarios,
    format_ablation_markdown,
    run_ablation_matrix,
)
from fastapi.testclient import TestClient
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from pydantic import SecretStr
from tests.support.wire import chat_view

from ai.main import create_app
from ai.shared.config.database import (
    DatabaseConfig,
    PostgresConfig,
    QdrantConfig,
    RedisConfig,
)
from ai.shared.config.llm import LLMConfig
from ai.shared.config.server import AppEnvironment, ServerConfig
from ai.shared.config.settings import Settings
from ai.shared.contracts.agents.definition import AgentDefinition
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.agents.result import AgentResult
from ai.shared.contracts.citation import CitationItem
from ai.shared.contracts.workflow.state import WorkflowState


@pytest.mark.asyncio
async def test_leave_one_out_harness_ablation_matrix_isolates_each_capability() -> None:
    """Verify `full` passes 100%, `bare` fails all 5 diagnostic scenarios, and each preset isolates 1."""
    report = await run_ablation_matrix(trials_per_scenario=3, k=3)
    by_profile = {r.profile_name: r for r in report.results}

    full_res = by_profile["full"]
    assert full_res.summary.pass_at_1 == 1.0
    assert full_res.summary.pass_hat_k == 1.0
    assert full_res.failed_scenarios == ()
    assert full_res.summary.mast_counts == {}
    assert full_res.telemetry.blackboard_entries_recorded > 0
    assert full_res.telemetry.phantom_citations_stripped > 0
    assert full_res.telemetry.airgap_keys_scrubbed > 0
    assert full_res.telemetry.verifier_replans > 0

    bare_res = by_profile["bare"]
    assert bare_res.summary.pass_at_1 == 0.0
    assert bare_res.summary.pass_hat_k == 0.0
    assert len(bare_res.failed_scenarios) == 5

    expected_isolated_failure = {
        "without_blackboard": ("mh_entity_handoff", "FM-2.4"),
        "without_provenance": ("mh_citation_provenance", "FM-3.2"),
        "without_airgap": ("mh_airgap_isolation", "FM-1.2"),
        "without_governor": ("mh_reactive_recovery", "FM-1.5"),
        "without_verifier": ("mh_closed_loop_verifier", "FM-3.1"),
    }
    for preset_name, (expected_scenario, expected_code) in expected_isolated_failure.items():
        res = by_profile[preset_name]
        assert res.summary.pass_at_1 == 0.8
        assert res.summary.pass_hat_k == 0.8
        assert res.failed_scenarios == (expected_scenario,)
        assert expected_code in res.summary.mast_counts

    md = format_ablation_markdown(report)
    assert "| `full` | 5/5 | 1.00 | 1.00 |" in md
    assert "## White-Box Mechanistic Telemetry" in md
    assert "full" in report.pareto_optimal_profiles


@pytest.mark.asyncio
async def test_extended_24_scenario_ablation_and_stochastic_reliability_gap() -> None:
    """Verify 24-scenario multi-stratum suite includes negative controls, compound drops, and pass@1 > pass^k drift."""
    assert len(EXTENDED_ABLATION_SCENARIOS) == 24
    det_report = await run_ablation_matrix(
        scenarios=EXTENDED_ABLATION_SCENARIOS,
        trials_per_scenario=2,
        k=2,
        suite_name="extended-24",
    )
    det_by_profile = {r.profile_name: r for r in det_report.results}

    # Negative controls ensure `bare` passes the 6 baseline cases (6/24 = 0.25) rather than artificial 0.0.
    assert det_by_profile["bare"].summary.pass_at_1 == pytest.approx(0.25)
    assert det_by_profile["full"].summary.pass_at_1 == 1.0
    assert det_by_profile["full"].summary.pass_hat_k == 1.0
    assert det_by_profile["full"].telemetry.pre_route_bypasses > 0

    for ablated in (
        "without_blackboard",
        "without_provenance",
        "without_airgap",
        "without_governor",
        "without_verifier",
    ):
        acc = det_by_profile[ablated].summary.pass_at_1
        assert 0.65 <= acc < 0.85

    # Under seeded stochastic drift, single-trial pass@1 strictly exceeds 3-trial pass^3 on ablated presets,
    # while `full` collapses the multi-trial reliability gap to zero.
    stoch_scenarios = build_extended_scenarios(stochastic=True, seed=42)
    stoch_report = await run_ablation_matrix(
        scenarios=stoch_scenarios,
        trials_per_scenario=5,
        k=3,
        suite_name="extended-stochastic",
    )
    stoch_by_profile = {r.profile_name: r for r in stoch_report.results}
    assert stoch_by_profile["full"].summary.pass_at_1 == 1.0
    assert stoch_by_profile["full"].summary.pass_hat_k == 1.0

    diverged_count = sum(
        1
        for name in (
            "without_blackboard",
            "without_provenance",
            "without_airgap",
            "without_governor",
            "without_verifier",
        )
        if stoch_by_profile[name].summary.pass_at_1 > stoch_by_profile[name].summary.pass_hat_k
    )
    assert diverged_count >= 4


def test_http_api_and_sse_expose_harness_telemetry_and_profile_override() -> None:
    """Verify `/chat/sync` and `/chat` SSE honor `context.harness_profile` and return `harness_telemetry`."""

    async def _rag_worker(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="rag_agent",
            content="Verified finding.",
            citations=(CitationItem(source_id="src-1", title="Verified Doc"),),
            is_final=True,
        )

    async def _lib_worker(_s: WorkflowState, _c: RunnableConfig) -> AgentResult:
        return AgentResult(
            agent="library_agent",
            content="Catalog entry.",
            citations=(CitationItem(source_id="src-2", title="Catalog"),),
            is_final=True,
        )

    def _router(_inp: LanguageModelInput) -> AIMessage:
        return AIMessage(
            content=json.dumps(
                {
                    "mode": "agent",
                    "targets": [
                        {"agent": "rag_agent", "instruction": "Read doc"},
                        {"agent": "library_agent", "instruction": "Check catalog"},
                    ],
                    "needs_followup": False,
                }
            )
        )

    settings = Settings(
        server=ServerConfig(
            app_env=AppEnvironment.TEST,
            internal_api_key=SecretStr("test-ablation-key"),
        ),
        llm=LLMConfig(
            base_url="https://api.platform.example/v1",
            api_key=SecretStr("sk-test"),
            model="gemini-2.5-flash",
        ),
        database=DatabaseConfig(
            postgres=PostgresConfig(database_url=SecretStr("")),
            redis=RedisConfig(redis_url=SecretStr("")),
            qdrant=QdrantConfig(qdrant_url=""),
        ),
    )
    app = create_app(
        settings=settings,
        default_llm=RunnableLambda(lambda _: AIMessage(content="Combined [[cite:1]] [[cite:99]].")),
        orchestrator_llm=RunnableLambda(_router),
        execution_llm=RunnableLambda(
            lambda _: AIMessage(content="Combined [[cite:1]] [[cite:99]].")
        ),
        registry=AgentRegistry(
            [
                AgentDefinition(name="rag_agent", description="RAG", handler=_rag_worker),
                AgentDefinition(name="library_agent", description="Library", handler=_lib_worker),
            ]
        ),
    )
    headers = {"X-Internal-Key": "test-ablation-key", "Authorization": "Bearer jwt-eval"}

    with TestClient(app) as client:
        full_resp = client.post(
            "/chat/sync",
            headers=headers,
            json={
                "space_id": "sp-http-ablation",
                "space_type": "personal",
                "stateless": True,
                "messages": [{"role": "user", "content": "Combine findings"}],
                "context": {"harness_profile": "full"},
            },
        )
        assert full_resp.status_code == 200
        full_body: dict[str, Any] = chat_view(full_resp.json())
        assert "[[cite:99]]" not in full_body["content"]

        no_prov_resp = client.post(
            "/chat/sync",
            headers=headers,
            json={
                "space_id": "sp-http-ablation",
                "space_type": "personal",
                "stateless": True,
                "messages": [{"role": "user", "content": "Combine findings"}],
                "context": {"harness_profile": "without_provenance"},
            },
        )
        assert no_prov_resp.status_code == 200
        no_prov_body: dict[str, Any] = chat_view(no_prov_resp.json())
        assert "[[cite:99]]" in no_prov_body["content"]

        sse_resp = client.post(
            "/chat",
            headers=headers,
            json={
                "space_id": "sp-http-ablation",
                "space_type": "personal",
                "stateless": True,
                "messages": [{"role": "user", "content": "Combine findings"}],
                "context": {"harness_profile": "full"},
            },
        )
        assert sse_resp.status_code == 200
        finished_lines = [
            json.loads(block.split("data: ", 1)[1])
            for block in sse_resp.text.strip().split("\n\n")
            if block.startswith("event: run.finished\n") and "data: " in block
        ]
        assert len(finished_lines) == 1
        assert finished_lines[0]["harness_telemetry"]["phantom_citations_stripped"] == 2
