"""SSE Concurrency & Capacity Benchmark (Little's Law + Event-Loop Lag + Load Shedding).

Run in-process against the real FastAPI + LangGraph Orchestrator + BackgroundRunRunner stack:
    python evals/bench/sse_load_bench.py --levels 10,32,64,100 --max-concurrent-runs 64

Or against a live staging/Docker deployment (Nginx + Uvicorn + PgBouncer + Redis):
    python evals/bench/sse_load_bench.py --url http://127.0.0.1:18420 --api-key <key> --levels 20,50,100
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
import tracemalloc
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import SecretStr

from ai.main import create_app
from ai.shared.config.database import DatabaseConfig, PostgresConfig, QdrantConfig, RedisConfig
from ai.shared.config.llm import LLMConfig
from ai.shared.config.server import AppEnvironment, ServerConfig
from ai.shared.config.settings import Settings
from ai.shared.contracts.orchestration import AgentRegistry


class SimulatedStreamingLLM(BaseChatModel):
    """Async mock LLM simulating realistic TTFT and token-by-token streaming latency."""

    ttft_ms: float = 120.0
    chunks: int = 16
    chunk_interval_ms: float = 12.0

    @property
    def _llm_type(self) -> str:
        return "simulated-streaming"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, kwargs
        await asyncio.sleep(self.ttft_ms / 1000.0)
        parts: list[str] = []
        for idx in range(self.chunks):
            token = f"tok{idx} "
            parts.append(token)
            if run_manager is not None:
                await run_manager.on_llm_new_token(token)
            await asyncio.sleep(self.chunk_interval_ms / 1000.0)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="".join(parts)))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        del messages, stop, run_manager, kwargs
        yield ChatGenerationChunk(message=AIMessageChunk(content="ok"))

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        del messages, stop, kwargs
        await asyncio.sleep(self.ttft_ms / 1000.0)
        for idx in range(self.chunks):
            token = f"tok{idx} "
            if run_manager is not None:
                await run_manager.on_llm_new_token(token)
            yield ChatGenerationChunk(message=AIMessageChunk(content=token))
            await asyncio.sleep(self.chunk_interval_ms / 1000.0)

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        del tools, kwargs
        return self


@dataclass
class RequestResult:
    status_code: int
    ttft_ms: float | None
    total_ms: float
    error: str | None = None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


async def _measure_loop_lag(stop_event: asyncio.Event, interval_s: float = 0.01) -> float:
    max_lag_ms = 0.0
    while not stop_event.is_set():
        t0 = time.perf_counter()
        await asyncio.sleep(interval_s)
        lag_ms = max(0.0, (time.perf_counter() - t0 - interval_s) * 1000.0)
        if lag_ms > max_lag_ms:
            max_lag_ms = lag_ms
    return max_lag_ms


async def _run_one_sse(
    client: httpx.AsyncClient,
    *,
    idx: int,
    api_key: str,
) -> RequestResult:
    t_start = time.perf_counter()
    ttft_ms: float | None = None
    headers = {"X-Internal-Key": api_key}
    payload = {
        "space_id": f"bench-space-{idx % 8}",
        "chat_id": f"bench-chat-{idx}",
        "messages": [{"role": "user", "content": f"Benchmark question #{idx}"}],
        "intent_hint": "direct",
    }
    try:
        async with client.stream("POST", "/chat", json=payload, headers=headers) as resp:
            if resp.status_code != 200:
                await resp.aread()
                return RequestResult(
                    status_code=resp.status_code,
                    ttft_ms=None,
                    total_ms=(time.perf_counter() - t_start) * 1000.0,
                )
            async for line in resp.aiter_lines():
                if ttft_ms is None and line.startswith("data:"):
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
            return RequestResult(
                status_code=200,
                ttft_ms=ttft_ms,
                total_ms=(time.perf_counter() - t_start) * 1000.0,
            )
    except Exception as exc:  # noqa: BLE001 - benchmark records all transport errors
        return RequestResult(
            status_code=0,
            ttft_ms=ttft_ms,
            total_ms=(time.perf_counter() - t_start) * 1000.0,
            error=f"{type(exc).__name__}: {exc}",
        )


def _build_inprocess_app(max_concurrent_runs: int, ttft_ms: float, chunks: int, chunk_ms: float):
    settings = Settings(
        server=ServerConfig(
            app_env=AppEnvironment.DEVELOPMENT,
            internal_api_key=SecretStr("bench-key"),
            max_concurrent_runs=max_concurrent_runs,
            max_concurrent_runs_per_space=max(16, max_concurrent_runs),
        ),
        llm=LLMConfig(api_key=SecretStr("bench-llm-key")),
        database=DatabaseConfig(
            postgres=PostgresConfig(url=SecretStr("")),
            redis=RedisConfig(url=SecretStr("")),
            qdrant=QdrantConfig(url=""),
        ),
    )
    mock_llm = SimulatedStreamingLLM(ttft_ms=ttft_ms, chunks=chunks, chunk_interval_ms=chunk_ms)
    return create_app(
        settings=settings,
        llm=mock_llm,
        router_llm=mock_llm,
        registry=AgentRegistry(),
    )


async def run_benchmark(
    *,
    levels: list[int],
    url: str | None,
    api_key: str,
    max_concurrent_runs: int,
    ttft_ms: float,
    chunks: int,
    chunk_ms: float,
) -> None:
    print(
        f"Benchmark config: mode={'live:' + url if url else 'in-process'}, "
        f"max_concurrent_runs={max_concurrent_runs}, sim_ttft={ttft_ms}ms, "
        f"sim_stream={chunks}x{chunk_ms}ms"
    )
    print(
        "| Concurrency (L) | OK | 429 (Shed) | Err | p50 TTFT (ms) | p95 TTFT (ms) | "
        "p95 Total W (ms) | Loop Lag Max (ms) | Throughput (req/s) | Peak Mem Δ (MB) |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    if url:
        async with httpx.AsyncClient(base_url=url, timeout=60.0) as client:
            for level in levels:
                await _bench_level(client, level=level, api_key=api_key)
    else:
        app = _build_inprocess_app(max_concurrent_runs, ttft_ms, chunks, chunk_ms)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://bench.local", timeout=60.0
            ) as client:
                for level in levels:
                    await _bench_level(client, level=level, api_key="bench-key")


async def _bench_level(client: httpx.AsyncClient, *, level: int, api_key: str) -> None:
    tracemalloc.start()
    stop_lag = asyncio.Event()
    lag_task = asyncio.create_task(_measure_loop_lag(stop_lag))

    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[_run_one_sse(client, idx=i, api_key=api_key) for i in range(level)]
    )
    wall_s = max(0.001, time.perf_counter() - t0)

    stop_lag.set()
    max_lag_ms = await lag_task
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ok = [r for r in results if r.status_code == 200]
    shed = [r for r in results if r.status_code == 429]
    errs = [r for r in results if r.status_code not in (200, 429)]
    ttfts = [r.ttft_ms for r in ok if r.ttft_ms is not None]
    totals = [r.total_ms for r in ok]
    throughput = len(ok) / wall_s
    p50_ttft = statistics.median(ttfts) if ttfts else 0.0
    p95_ttft = _percentile(ttfts, 95)
    p95_w = _percentile(totals, 95)
    peak_mb = peak_bytes / (1024 * 1024)

    print(
        f"| {level} | {len(ok)} | {len(shed)} | {len(errs)} | "
        f"{p50_ttft:.1f} | {p95_ttft:.1f} | {p95_w:.1f} | "
        f"{max_lag_ms:.1f} | {throughput:.1f} | {peak_mb:.2f} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SSE concurrency benchmark for ai/")
    parser.add_argument(
        "--levels", default="10,32,64,100", help="Comma-separated concurrency levels"
    )
    parser.add_argument("--url", default=None, help="Live server URL (omit for in-process ASGI)")
    parser.add_argument("--api-key", default="bench-key", help="X-Internal-API-Key header")
    parser.add_argument("--max-concurrent-runs", type=int, default=64)
    parser.add_argument("--ttft-ms", type=float, default=120.0)
    parser.add_argument("--chunks", type=int, default=16)
    parser.add_argument("--chunk-ms", type=float, default=12.0)
    args = parser.parse_args()
    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    asyncio.run(
        run_benchmark(
            levels=levels,
            url=args.url,
            api_key=args.api_key,
            max_concurrent_runs=args.max_concurrent_runs,
            ttft_ms=args.ttft_ms,
            chunks=args.chunks,
            chunk_ms=args.chunk_ms,
        )
    )


if __name__ == "__main__":
    main()
