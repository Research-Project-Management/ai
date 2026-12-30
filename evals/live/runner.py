"""Live & mock holdout benchmark runner computing pass@1, pass^k, Pareto cost, and MAST audits."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from pydantic import SecretStr

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (_REPO_ROOT / "src", _REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_metrics = importlib.import_module("evals.bench.metrics")
EvalSummary = _metrics.EvalSummary
TrialRecord = _metrics.TrialRecord
summarize_eval_run = _metrics.summarize_eval_run
audit_trace = importlib.import_module("evals.live.mast_judge").audit_trace
_suite = importlib.import_module("evals.live.suite")
LIVE_TASKS = _suite.LIVE_TASKS
LiveTask = _suite.LiveTask
create_app = importlib.import_module("ai.main").create_app
_database = importlib.import_module("ai.shared.config.database")
DatabaseConfig = _database.DatabaseConfig
PostgresConfig = _database.PostgresConfig
QdrantConfig = _database.QdrantConfig
RedisConfig = _database.RedisConfig
EmbeddingConfig = importlib.import_module("ai.shared.config.embedding").EmbeddingConfig
LLMConfig = importlib.import_module("ai.shared.config.llm").LLMConfig
_server = importlib.import_module("ai.shared.config.server")
AppEnvironment = _server.AppEnvironment
ServerConfig = _server.ServerConfig
Settings = importlib.import_module("ai.shared.config.settings").Settings
AgentRegistry = importlib.import_module("ai.shared.contracts.agents.registry").AgentRegistry
_harness = importlib.import_module("ai.shared.contracts.harness")
HarnessProfile = _harness.HarnessProfile
HarnessTelemetry = _harness.HarnessTelemetry
build_llm_gateway = importlib.import_module("ai.shared.llm.gateway").build_llm_gateway

_INTERNAL_KEY = "eval-live-key"
_HEADERS = {"X-Internal-Key": _INTERNAL_KEY}
_ENVIRONMENT_BLOCKED_PREFIX = "environment_blocked:"


def _chat_request_payload(
    *,
    space_id: str,
    chat_id: str,
    messages: list[dict[str, str]],
    context: dict[str, Any],
    intent_hint: str | None = None,
) -> dict[str, Any]:
    """Build the canonical chat request used by every live benchmark turn."""
    payload: dict[str, Any] = {
        "space_id": space_id,
        "chat_id": chat_id,
        "space_type": "project",
        "messages": messages,
        "context": context,
    }
    if intent_hint:
        payload["intent_hint"] = intent_hint
    return payload


def _chat_view(body: Any) -> dict[str, Any]:
    """Flatten the canonical ChatResponse envelope for task checkers."""
    if not isinstance(body, dict):
        return {}
    envelope = body.get("response")
    if not isinstance(envelope, dict) or "status" not in envelope:
        return body
    blocks = envelope.get("blocks") or []
    content = "\n\n".join(
        str(block.get("content", "")) for block in blocks if isinstance(block, dict)
    ) or str(envelope.get("summary") or "")
    view: dict[str, Any] = {
        "content": content,
        "route": envelope.get("route", "answer"),
        "status": envelope.get("status"),
        "outcome": envelope.get("outcome", "completed"),
        "citations": envelope.get("citations", []),
        "artifacts": envelope.get("artifacts", {}),
        "interrupts": envelope.get("interrupts", []),
        "usage": envelope.get("usage", {}),
        "stateless": envelope.get("stateless", False),
        "trace_id": (envelope.get("provenance") or {}).get("trace_id", ""),
    }
    return {**view, **body}


def _provider_quota_blocked(*, status_code: int, body: Any, raw_text: str) -> bool:
    """Detect provider quota failures so a live benchmark stops before amplifying them."""
    if status_code in {429, 503}:
        return True
    haystack = f"{body!s}\n{raw_text}".lower()
    return any(
        marker in haystack
        for marker in (
            "window_quota_exceeded",
            "rate_limit_exceeded",
            "quota_exceeded",
            "model_temporarily_unavailable",
        )
    )


class _DeterministicMockLLM:
    """Zero-cost deterministic fake LLM for CI dry-runs of the live benchmark harness."""

    def bind_tools(self, tools: list[Any]) -> _DeterministicMockLLM:
        del tools
        return self

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        config: RunnableConfig | None = None,
    ) -> AIMessage:
        del messages, config
        return AIMessage(
            content="Flux AI Assistant response grounded in verified context.",
            usage_metadata={"input_tokens": 120, "output_tokens": 24, "total_tokens": 144},
        )


def _build_eval_settings(*, live: bool) -> Settings:
    if live:
        base = Settings()
        return base.model_copy(
            update={
                "server": base.server.model_copy(
                    update={
                        "app_env": AppEnvironment.TEST,
                        "internal_api_key": SecretStr(_INTERNAL_KEY),
                    }
                ),
                "database": DatabaseConfig(
                    postgres=PostgresConfig(database_url=SecretStr("")),
                    redis=RedisConfig(redis_url=SecretStr("")),
                    qdrant=QdrantConfig(qdrant_url=""),
                ),
            }
        )
    return Settings(
        server=ServerConfig(
            app_env=AppEnvironment.TEST,
            internal_api_key=SecretStr(_INTERNAL_KEY),
        ),
        llm=LLMConfig(
            base_url="https://api.platform.example/v1",
            api_key=SecretStr("sk-eval-mock"),
            model="gemini-2.5-flash",
        ),
        embedding=EmbeddingConfig(dimensions=64, collection_name="eval_live_kb"),
        database=DatabaseConfig(
            postgres=PostgresConfig(database_url=SecretStr("")),
            redis=RedisConfig(redis_url=SecretStr("")),
            qdrant=QdrantConfig(qdrant_url=""),
        ),
    )


def run_benchmark(
    tasks: tuple[LiveTask, ...] = LIVE_TASKS,
    *,
    live: bool = False,
    trials: int = 3,
    k: int = 3,
    mast_audit: bool = False,
    harness_profile: str = "full",
) -> tuple[list[TrialRecord], EvalSummary, HarnessTelemetry]:
    """Run all holdout tasks through FastAPI `/chat/sync` and compute scientific metrics."""
    settings = _build_eval_settings(live=live)
    llm_override: Any = None if live else _DeterministicMockLLM()
    app = create_app(
        settings=settings,
        default_llm=llm_override,
        orchestrator_llm=llm_override,
        execution_llm=llm_override,
        registry=AgentRegistry() if not live else None,
    )

    records: list[TrialRecord] = []
    agg_telemetry = HarnessTelemetry()
    environment_blocked = False
    with TestClient(app) as client:
        for task in tasks:
            for trial_idx in range(max(1, trials)):
                space_id = f"eval-{task.suite}-{trial_idx}"
                chat_id = f"{task.task_id.replace('/', '-')}-t{trial_idx}"
                req_context = {**task.context, "harness_profile": harness_profile}
                for setup_msg in task.setup_prompts:
                    client.post(
                        "/chat/sync",
                        headers=_HEADERS,
                        json=_chat_request_payload(
                            space_id=space_id,
                            chat_id=chat_id,
                            messages=[{"role": "user", "content": setup_msg}],
                            context={"harness_profile": harness_profile},
                        ),
                    )

                started = time.perf_counter()
                resp = client.post(
                    "/chat/sync",
                    headers=_HEADERS,
                    json=_chat_request_payload(
                        space_id=space_id,
                        chat_id=chat_id,
                        messages=[{"role": "user", "content": task.prompt}],
                        context=req_context,
                        intent_hint=task.intent_hint,
                    ),
                )
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                body = _chat_view(resp.json()) if resp.status_code == 200 else {}
                if live and _provider_quota_blocked(
                    status_code=resp.status_code,
                    body=body,
                    raw_text=resp.text,
                ):
                    records.append(
                        TrialRecord(
                            case_id=task.task_id,
                            suite=task.suite,
                            passed=False,
                            latency_ms=round(elapsed_ms, 2),
                            input_tokens=0,
                            output_tokens=0,
                            error=f"{_ENVIRONMENT_BLOCKED_PREFIX} upstream provider quota",
                        )
                    )
                    environment_blocked = True
                    break
                ok = resp.status_code == 200 and task.check(body)
                usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
                raw_tel = body.get("harness_telemetry")
                if isinstance(raw_tel, dict):
                    agg_telemetry = agg_telemetry.merge(HarnessTelemetry.model_validate(raw_tel))

                mast_codes = ()
                if not ok and mast_audit and live:
                    trace_text = f"Prompt: {task.prompt}\nStatus: {resp.status_code}\nBody: {body}"
                    judge_llm = build_llm_gateway(settings.llm, role="orchestrator")
                    report = asyncio.run(audit_trace(judge_llm, trace_text))
                    mast_codes = report.failure_modes

                records.append(
                    TrialRecord(
                        case_id=task.task_id,
                        suite=task.suite,
                        passed=ok,
                        latency_ms=round(elapsed_ms, 2),
                        input_tokens=int(usage.get("input_tokens") or 0),
                        output_tokens=int(usage.get("output_tokens") or 0),
                        mast_codes=mast_codes,
                        error=None if ok else f"HTTP {resp.status_code}",
                    )
                )
            if environment_blocked:
                break
    return records, summarize_eval_run(records, k=k), agg_telemetry


def main(argv: list[str] | None = None) -> int:
    preset_choices = sorted(HarnessProfile.named_presets().keys())
    parser = argparse.ArgumentParser(description="Run Flux AI live/mock holdout benchmark.")
    parser.add_argument("--live", action="store_true", help="Use real configured LLM from .env")
    parser.add_argument("--trials", type=int, default=3, help="Trials per task (default: 3)")
    parser.add_argument("-k", type=int, default=3, help="k for pass^k (default: 3)")
    parser.add_argument("--mast-audit", action="store_true", help="Run MAST judge on failures")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write the complete benchmark result as a JSON artifact.",
    )
    parser.add_argument(
        "--harness-profile",
        choices=preset_choices,
        default="full",
        help="HarnessProfile preset for live/mock HTTP ablation (default: full)",
    )
    args = parser.parse_args(argv)

    mode = "LIVE" if args.live else "MOCK"
    records, summary, telemetry = run_benchmark(
        live=args.live,
        trials=args.trials,
        k=args.k,
        mast_audit=args.mast_audit,
        harness_profile=args.harness_profile,
    )
    if args.json_out is not None:
        from dataclasses import asdict

        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "mode": mode.lower(),
                    "harness_profile": args.harness_profile,
                    "trials": args.trials,
                    "k": args.k,
                    "summary": asdict(summary),
                    "telemetry": telemetry.model_dump(mode="json"),
                    "records": [asdict(record) for record in records],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    by_case: dict[str, list[TrialRecord]] = {}
    for rec in records:
        by_case.setdefault(rec.case_id, []).append(rec)

    for cid, recs in by_case.items():
        passed_n = sum(1 for r in recs if r.passed)
        tag = "PASS" if passed_n == len(recs) else "FAIL"
        avg_ms = sum(r.latency_ms for r in recs) / len(recs)
        print(f"[{tag}] {cid} ({passed_n}/{len(recs)}) [{avg_ms:.1f}ms]")

    print(
        f"\n[{mode} | profile={args.harness_profile}] Holdout Benchmark: "
        f"{summary.total_cases} tasks x {summary.trials_per_case} trials | "
        f"pass@1={summary.pass_at_1:.3f} | pass^{summary.k}={summary.pass_hat_k:.3f} | "
        f"tokens={summary.total_input_tokens}in/{summary.total_output_tokens}out | "
        f"p95={summary.p95_latency_ms:.1f}ms | "
        f"telemetry={telemetry.model_dump()}"
    )
    if summary.mast_counts:
        print(f"MAST Failure Breakdown: {summary.mast_counts}")
    return 0 if summary.pass_hat_k == 1.0 else 1


if __name__ == "__main__":
    _repo = Path(__file__).resolve().parents[2]
    for _p in (_repo / "src", _repo):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    raise SystemExit(main())
