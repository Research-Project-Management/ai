"""Live graph probe without application infrastructure bootstrap.

Uses the configured provider and real library/web-search modules while keeping
remote web access disabled and avoiding mutation/persistence dependencies.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from openai import OpenAIError

from ai.agents.library.adapters.gateway.contracts import LibraryGateway
from ai.agents.library.module import build_library_module
from ai.agents.web_search.module import build_web_search_module
from ai.orchestrator.graph import build_root_graph
from ai.shared.config.settings import Settings
from ai.shared.contracts.agents.registry import AgentRegistry
from ai.shared.contracts.auth import bind_delegation_token
from ai.shared.contracts.reception import EnvelopeMessage, EnvelopeSpace, InputEnvelope
from ai.shared.llm.factory import build_chat_model
from ai.shared.resilience.metrics import StageExecutionMetrics
from ai.shared.workflow.plan import ToolAgentConfig

_LAST_STAGE_METRICS: StageExecutionMetrics | None = None


class _ProbeLibraryRead:
    async def search_items(self, scope, **kwargs):
        del scope, kwargs
        return {"items": []}


class _ProbeLibraryGateway:
    read = _ProbeLibraryRead()


def _envelope(request_id: str, text: str) -> InputEnvelope:
    message = EnvelopeMessage(role="user", content=text, sequence=0)
    return InputEnvelope(
        request_id=request_id,
        trace_id=f"trace-{request_id}",
        conversation_id=f"conversation-{request_id}",
        received_at=datetime.now(UTC),
        channel="chat",
        stateless=True,
        space=EnvelopeSpace(space_id="live-graph-probe"),
        raw_messages=(message,),
        messages=(message,),
    )


async def _run() -> dict[str, object]:
    load_dotenv(".env")
    settings = Settings()
    if not settings.llm.api_key.get_secret_value().strip():
        raise RuntimeError("LLM_API_KEY is not configured")

    control_llm = build_chat_model(settings.llm, role="control", timeout=60)
    response_llm = build_chat_model(settings.llm, role="response", timeout=60)
    specialist_llm = build_chat_model(settings.llm, role="specialist", timeout=60)
    library = build_library_module(
        llm=specialist_llm,
        gateway=cast(LibraryGateway, _ProbeLibraryGateway()),
        agent_config=ToolAgentConfig(max_steps=2),
    )
    web_search = build_web_search_module(
        llm=specialist_llm,
        allow_remote=False,
    )
    global _LAST_STAGE_METRICS
    stage_metrics = StageExecutionMetrics()
    _LAST_STAGE_METRICS = stage_metrics
    graph = build_root_graph(
        llm=response_llm,
        control_llm=control_llm,
        classifier_llm=control_llm,
        registry=AgentRegistry([library.agent_definition, web_search.agent_definition]),
        enable_semantic_classification=True,
        max_rounds=2,
        stage_metrics=stage_metrics,
    )
    request = "Tìm paper về multi-agent và tóm tắt các hướng tiếp cận chính."
    started = time.perf_counter()
    with bind_delegation_token("live-graph-probe"):
        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content=request)],
                "input_envelope": _envelope("live-graph-1", request),
            },
            config={"configurable": {"harness_profile": "bare"}},
        )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    classification = result.get("classification_result")
    outputs = result.get("agent_outputs", [])
    return {
        "dataset": "flux-live-graph-provider",
        "scope": "real_provider_real_graph_real_specialist_registry",
        "cases": 1,
        "elapsed_ms": elapsed_ms,
        "classification": {
            "intent": classification.task.intent if classification else None,
            "domains": classification.task.domains if classification else (),
            "disposition": classification.execution.disposition if classification else None,
            "topology": classification.execution.topology if classification else None,
        },
        "route": result.get("route"),
        "agents": sorted({output.agent for output in outputs}),
        "agent_output_count": len(outputs),
        "agent_summaries": [
            {
                "agent": output.agent,
                "status": output.status,
                "stop_reason": output.stop_reason,
                "is_final": output.is_final,
                "artifact_keys": sorted(output.artifacts),
                "has_unresolved_questions": bool(output.artifacts.get("unresolved_questions")),
            }
            for output in outputs
        ],
        "completed": bool(result.get("final_response")),
        "provider_errors": sum(output.status == "error" for output in outputs),
        "stage_metrics": stage_metrics.snapshot(),
        "stage_latency": stage_metrics.latency_snapshot(),
        "privacy": "Request/response content and credentials are not persisted.",
    }


def main() -> int:
    try:
        payload = asyncio.run(asyncio.wait_for(_run(), timeout=120))
    except TimeoutError:
        stage_metrics = _LAST_STAGE_METRICS
        payload = {
            "dataset": "flux-live-graph-provider",
            "scope": "real_provider_real_graph_real_specialist_registry",
            "cases": 1,
            "status": "timeout",
            "timeout_seconds": 120,
            "completed_stages": sorted(stage_metrics.snapshot()) if stage_metrics else [],
            "stage_metrics": stage_metrics.snapshot() if stage_metrics else {},
            "stage_latency": stage_metrics.latency_snapshot() if stage_metrics else {},
            "note": "Graph timed out; no prompt/response content or credentials persisted.",
        }
    except (OpenAIError, OSError, RuntimeError, TypeError, ValueError) as exc:
        payload = {
            "dataset": "flux-live-graph-provider",
            "scope": "real_provider_real_graph_real_specialist_registry",
            "cases": 1,
            "status": "error",
            "error_type": type(exc).__name__,
            "note": "Graph failed; no prompt/response content or credentials persisted.",
        }
    output = Path("evals/research/orchestrator_live_graph_probe_2026-12-14.json")
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload.get("completed") and payload.get("provider_errors") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
