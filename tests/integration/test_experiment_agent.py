"""End-to-end FastAPI integration tests for `experiment_agent` (SSE, HITL, Saga, Multi-Agent)."""

from __future__ import annotations

import json
from typing import Literal

import httpx
from fastapi.testclient import TestClient
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr
from tests.unit.agents.experiment.fake_gateway import FakeExperimentGateway

from ai.agents.experiment.domain.models import ExperimentSummary, RunSummaryRecord
from ai.main import create_app
from ai.shared.config.agents import ExperimentConfig
from ai.shared.config.database import (
    DatabaseConfig,
    PostgresConfig,
    QdrantConfig,
    RedisConfig,
)
from ai.shared.config.embedding import EmbeddingConfig
from ai.shared.config.llm import LLMConfig
from ai.shared.config.server import AppEnvironment, ServerConfig
from ai.shared.config.settings import Settings
from ai.shared.llm.factory import ChatRunnable

_AUTH_HEADERS = {
    "X-Internal-Key": "test-key",
    "Authorization": "Bearer jwt-delegation-token",
}


def _test_settings(
    *,
    hitl_policy: Literal["destructive", "all_writes", "readonly"] = "destructive",
    backend_url: str = "http://backend.test",
) -> Settings:
    return Settings(
        server=ServerConfig(
            app_env=AppEnvironment.TEST,
            internal_api_key=SecretStr("test-key"),
            backend_url=backend_url,
        ),
        llm=LLMConfig(api_keys=SecretStr("test-llm-key")),
        embedding=EmbeddingConfig(dimensions=64, collection_name="test_knowledge"),
        experiment=ExperimentConfig(hitl_policy=hitl_policy),
        database=DatabaseConfig(
            postgres=PostgresConfig(database_url=SecretStr("")),
            redis=RedisConfig(redis_url=SecretStr("")),
            qdrant=QdrantConfig(qdrant_url=""),
        ),
    )


def _scripted_llm(outputs: list[str]) -> ChatRunnable:
    idx = {"n": 0}

    def _respond(_messages: LanguageModelInput) -> AIMessage:
        pos = min(idx["n"], len(outputs) - 1)
        idx["n"] += 1
        return AIMessage(content=outputs[pos])

    return RunnableLambda(_respond)


def _seeded_gateway() -> FakeExperimentGateway:
    gw = FakeExperimentGateway()
    gw.seed_experiment(
        "proj-1",
        ExperimentSummary(
            id="exp-1",
            code="EXP-01",
            name="FlashAttention-3 Multi-Seed Study",
            domain="ai-ml",
            hypothesis="FP8 kernel fusion improves throughput without accuracy degradation.",
        ),
    )
    gw.seed_run(
        "proj-1",
        RunSummaryRecord(
            id="run-1",
            experiment_id="exp-1",
            name="fa2-baseline-s1",
            status="completed",
            seed=1,
            is_baseline=True,
            summary_metrics={"accuracy": 0.935},
        ),
    )
    gw.seed_run(
        "proj-1",
        RunSummaryRecord(
            id="run-2",
            experiment_id="exp-1",
            name="fa3-fp8-s2",
            status="completed",
            seed=2,
            summary_metrics={"accuracy": 0.947},
        ),
    )
    return gw


def test_active_experiments_policy_routes_and_executes_deterministic_stats_and_sse() -> None:
    """`ActiveExperimentsContextPolicy` upgrades `direct` fallback to `experiment_agent` over SSE."""
    gw = _seeded_gateway()
    # Router returns `direct`, which `ActiveExperimentsContextPolicy` deterministically upgrades!
    orchestrator_llm = _scripted_llm([json.dumps({"mode": "direct", "reasoning": "fallback"})])
    agent_llm = _scripted_llm(
        [
            json.dumps(
                {
                    "action": "call_tools",
                    "tool_calls": [
                        {"tool": "compare_runs", "args": {}},
                        {
                            "tool": "analyze_statistical_rigor",
                            "args": {"analysis": "power_tost", "metric_key": "accuracy"},
                        },
                        {
                            "tool": "export_experiment_assets",
                            "args": {
                                "asset_kind": "latex_table",
                                "metric_keys": ["accuracy"],
                                "style": "booktabs",
                            },
                        },
                    ],
                }
            ),
            json.dumps({"action": "respond", "answer": "Done"}),
            (
                "Kết quả đối chiếu Welford đạt mean accuracy = 0.9410 ± 0.0082 "
                "(power = 0.91, p = 0.0042) [[cite:1]][[cite:2]].\n\n"
                "```latex\n\\begin{table}[t]\n\\toprule\n\\end{table}\n```"
            ),
        ]
    )
    app = create_app(
        _test_settings(),
        default_llm=agent_llm,
        orchestrator_llm=orchestrator_llm,
        experiment_gateway=gw,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/chat",
            headers=_AUTH_HEADERS,
            json={
                "space_id": "proj-1",
                "chat_id": "chat-exp-sse-1",
                "messages": [
                    {
                        "role": "user",
                        "content": "So sánh thống kê các run đang chọn và xuất bảng LaTeX booktabs",
                    }
                ],
                "context": {
                    "space_id": "proj-1",
                    "active_module": "experiments",
                    "experiments": {
                        "active_view": "compare",
                        "selected_group_id": "exp-1",
                        "selected_run_ids": ["run-1", "run-2"],
                    },
                },
            },
        )
        assert resp.status_code == 200
        body_text = resp.text
        assert "tool.called" in body_text
        assert "compare_runs" in body_text
        assert "run.finished" in body_text
        assert "0.9410" in body_text


def test_hitl_interrupt_and_resume_for_irreversible_freeze_and_rejection() -> None:
    """`govern_run_lifecycle(action='freeze')` pauses for HITL approval and respects resume."""
    gw = _seeded_gateway()
    orchestrator_llm = _scripted_llm(
        [
            json.dumps(
                {
                    "mode": "delegate",
                    "targets": [
                        {
                            "agent": "experiment_agent",
                            "instruction": "Freeze run-2 for publication",
                        }
                    ],
                    "needs_followup": False,
                }
            )
        ]
    )
    agent_llm = _scripted_llm(
        [
            json.dumps(
                {
                    "action": "call_tools",
                    "tool_calls": [
                        {
                            "tool": "govern_run_lifecycle",
                            "args": {
                                "action": "freeze",
                                "run_id": "run-2",
                                "reason": "Camera-ready submission",
                            },
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "action": "respond",
                    "answer": "Run `fa3-fp8-s2` (`run-2`) đã được đóng băng bất biến.",
                }
            ),
        ]
    )
    app = create_app(
        _test_settings(hitl_policy="destructive"),
        default_llm=agent_llm,
        orchestrator_llm=orchestrator_llm,
        experiment_gateway=gw,
    )
    with TestClient(app) as client:
        first = client.post(
            "/chat/sync",
            headers=_AUTH_HEADERS,
            json={
                "space_id": "proj-1",
                "chat_id": "chat-exp-hitl-1",
                "intent_hint": "experiment_agent",
                "messages": [{"role": "user", "content": "Đóng băng run-2 để nộp camera-ready"}],
                "context": {"space_id": "proj-1"},
            },
        )
        assert first.status_code == 200
        first_json = first.json()
        assert first_json["status"] == "interrupted"
        assert gw.runs_store[("proj-1", "run-2")].is_frozen is False
        interrupt_id = first_json["interrupts"][0]["id"]

        resumed = client.post(
            "/chat/resume/sync",
            headers=_AUTH_HEADERS,
            json={
                "space_id": "proj-1",
                "chat_id": "chat-exp-hitl-1",
                "decision": {"decisions": [{"id": interrupt_id, "approved": True}]},
            },
        )
        assert resumed.status_code == 200
        resumed_json = resumed.json()
        assert resumed_json["status"] == "completed"
        assert gw.runs_store[("proj-1", "run-2")].is_frozen is True


def test_saga_turn_revert_rolls_back_experiment_and_run_mutations_lifo() -> None:
    """`POST /turns/{trace_id}/revert` executes LIFO compensating REST calls for `experiment_agent`."""
    gw = _seeded_gateway()
    revert_calls: list[tuple[str, str]] = []

    def _revert_backend(request: httpx.Request) -> httpx.Response:
        revert_calls.append((request.method, request.url.path))
        return httpx.Response(200, json={"success": True, "data": {"reverted": True}})

    orchestrator_llm = _scripted_llm([json.dumps({"mode": "direct", "reasoning": "unused"})])
    agent_llm = _scripted_llm(
        [
            json.dumps(
                {
                    "action": "call_tools",
                    "tool_calls": [
                        {
                            "tool": "manage_experiment",
                            "args": {
                                "action": "create",
                                "code": "EXP-77",
                                "name": "Speculative Decoding",
                                "domain": "ai-ml",
                            },
                        },
                        {
                            "tool": "log_or_update_run",
                            "args": {
                                "action": "update",
                                "run_id": "run-1",
                                "starred": True,
                            },
                        },
                    ],
                }
            ),
            json.dumps({"action": "respond", "answer": "Created EXP-77 and starred run-1."}),
        ]
    )
    app = create_app(
        _test_settings(backend_url="http://revert.backend.test"),
        default_llm=agent_llm,
        orchestrator_llm=orchestrator_llm,
        experiment_gateway=gw,
    )
    with TestClient(app) as client:
        # Inject MockTransport into shared_http_client for compensating revert verification
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_revert_backend))
        object.__setattr__(app.state.container, "shared_http_client", mock_http)
        try:
            chat_res = client.post(
                "/chat/sync",
                headers={**_AUTH_HEADERS, "X-Trace-Id": "trace-saga-exp-77"},
                json={
                    "space_id": "proj-1",
                    "chat_id": "chat-exp-saga-1",
                    "intent_hint": "experiments",
                    "messages": [{"role": "user", "content": "Tạo EXP-77 và gắn sao run-1"}],
                    "context": {"space_id": "proj-1"},
                },
            )
            assert chat_res.status_code == 200
            payload = chat_res.json()
            assert payload["route"] == "experiment_agent"
            rev_art = payload["artifacts"]["revertible_turn"]
            assert rev_art["count"] == 2
            assert all(item["agent"] == "experiment" for item in rev_art["items"])

            revert_res = client.post(
                "/turns/trace-saga-exp-77/revert?space_id=proj-1",
                headers=_AUTH_HEADERS,
            )
            assert revert_res.status_code == 200
            rev_json = revert_res.json()
            assert rev_json["reverted_count"] == 2
        finally:
            client.portal.call(mock_http.aclose)

    # LIFO order: PATCH run-1 undo first, DELETE created experiment second!
    assert len(revert_calls) == 2
    assert revert_calls[0] == ("PATCH", "/api/v1/spaces/proj-1/experiment-runs/run-1")
    assert revert_calls[1][0] == "DELETE"
    assert revert_calls[1][1].startswith("/api/v1/spaces/proj-1/experiments/exp-")


def test_multi_round_experiment_to_editor_blackboard_handoff() -> None:
    """Round 1 `experiment_agent` exports LaTeX table -> Round 2 `editor_agent` proposes `.tex` diff."""
    gw = _seeded_gateway()
    orchestrator_llm = _scripted_llm(
        [
            json.dumps(
                {
                    "mode": "delegate",
                    "targets": [
                        {
                            "agent": "experiment_agent",
                            "instruction": "Compare run-1 and run-2 and export booktabs LaTeX table",
                        }
                    ],
                    "needs_followup": True,
                    "plan_summary": "1) experiment_agent export table -> 2) editor_agent insert diff",
                }
            ),
            json.dumps(
                {
                    "mode": "delegate",
                    "targets": [
                        {
                            "agent": "editor_agent",
                            "instruction": "Chèn bảng booktabs từ kết quả thực nghiệm vào main.tex",
                        }
                    ],
                    "needs_followup": False,
                }
            ),
            json.dumps({"mode": "synthesize", "targets": []}),
        ]
    )
    shared_llm = _scripted_llm(
        [
            # Round 1: experiment_agent plan -> respond -> synthesize
            json.dumps(
                {
                    "action": "call_tools",
                    "tool_calls": [
                        {"tool": "compare_runs", "args": {"run_ids": ["run-1", "run-2"]}},
                        {
                            "tool": "export_experiment_assets",
                            "args": {
                                "asset_kind": "latex_table",
                                "run_ids": ["run-1", "run-2"],
                                "metric_keys": ["accuracy"],
                                "style": "booktabs",
                            },
                        },
                    ],
                }
            ),
            json.dumps({"action": "respond", "answer": "Exported table"}),
            "Mean accuracy 0.9410 [[cite:1]].\n```latex\n\\begin{table}[t]\\end{table}\n```",
            # Round 2: editor_agent plan (`propose_edit` is terminal) -> synthesize
            json.dumps(
                {
                    "action": "call_tools",
                    "tool_calls": [
                        {
                            "tool": "propose_edit",
                            "args": {
                                "file_path": "main.tex",
                                "kind": "replace",
                                "search_text": "\\section{Results}\n% TODO_RESULTS_TABLE",
                                "replace_text": (
                                    "\\section{Results}\n"
                                    "\\begin{table}[t]\n\\centering\n"
                                    "\\begin{tabular}{lc}\\toprule\n"
                                    "Method & Accuracy \\\\\\midrule\n"
                                    "FA-3 & \\textbf{94.12 $\\pm$ 0.82} \\\\\\bottomrule\n"
                                    "\\end{tabular}\n\\end{table}"
                                ),
                                "title": "Insert multi-seed Welford accuracy table",
                                "rationale": "Sync verified experiment comparison into Results",
                            },
                        }
                    ],
                }
            ),
            "Đã tạo đề xuất chèn bảng kết quả thực nghiệm vào `main.tex`.",
            # Root synthesizer final message
            "Đã đối chiếu Welford đa seed (`0.9410`) [[cite:1]] và tạo Inline Diff cho `main.tex`.",
        ]
    )
    app = create_app(
        _test_settings(),
        default_llm=shared_llm,
        orchestrator_llm=orchestrator_llm,
        experiment_gateway=gw,
    )
    with TestClient(app) as client:
        res = client.post(
            "/chat/sync",
            headers=_AUTH_HEADERS,
            json={
                "space_id": "proj-1",
                "chat_id": "chat-exp-editor-handoff-1",
                "messages": [
                    {
                        "role": "user",
                        "content": "Đối chiếu run-1, run-2 rồi chèn bảng LaTeX booktabs vào main.tex",
                    }
                ],
                "context": {
                    "space_id": "proj-1",
                    "page_id": "page-1",
                    "active_file_path": "main.tex",
                    "file_content": (
                        "\\documentclass{article}\n\\usepackage{booktabs}\n"
                        "\\begin{document}\n\\section{Results}\n% TODO_RESULTS_TABLE\n\\end{document}\n"
                    ),
                    "experiments": {
                        "selected_group_id": "exp-1",
                        "selected_run_ids": ["run-1", "run-2"],
                    },
                },
            },
        )
        assert res.status_code == 200
        out = res.json()
        assert out["status"] == "completed"
        assert out["route"] == "experiment_agent->editor_agent"
        assert len(out["artifacts"].get("editor_patches", [])) == 1
        assert out["artifacts"]["experiment_id"] == "exp-1"
        assert len(out["artifacts"].get("exported_assets", [])) == 1
        assert out["harness_telemetry"]["blackboard_entries_recorded"] == 2
        assert out["harness_telemetry"]["blackboard_ids_projected"] >= 2
