# LLM/Multi-Agent Latency Readiness

Date: 2026-12-14

## Objective

Reduce end-to-end latency without weakening orchestration correctness, clarification safety,
evidence verification, or multi-agent task coverage.

## Evidence from primary sources

| Topic | Evidence | Design consequence |
| --- | --- | --- |
| Measurement | OpenAI recommends measuring TTFT and end-to-end latency, then comparing p50 and p95 on representative traffic while recording input, cached-input, and output tokens. | The benchmark must separate request latency, stage latency, TTFT, provider latency, token counts, and cache-hit data. |
| Fewer requests | OpenAI notes that every sequential model/tool call adds waiting time and recommends combining calls when the same request has enough information. | Remove redundant classifier/planner/synthesis calls only after an ablation proves quality is unchanged. |
| Fewer tokens | OpenAI recommends shorter visible output, lower reasoning effort for routine work, structured output, and smaller relevant context. | Use a fast model and bounded output for classification/routing; keep specialist/synthesis budgets task-specific. |
| Prompt reuse | OpenAI recommends stable instructions/tools first and dynamic context later so exact prefixes remain cacheable. | Freeze static prompt sections and append request-specific context; record cached-token signals when the provider exposes them. |
| Prefix caching | vLLM documents automatic prefix caching as reuse of KV cache for shared prefixes; it reduces prefill work, not decoding time. | Treat prefix caching as an inference/provider capability, not a substitute for reducing output tokens or sequential calls. |
| Observability | OpenTelemetry semantic conventions provide common names/types for spans, metrics, and GenAI attributes; sensitive or verbose data should be opt-in. | Trace stage boundaries and provider metadata without storing prompts, responses, API keys, or raw user content by default. |
| Production feedback | LangSmith documents online evaluation of production traces for continuous quality monitoring. | Keep latency optimization coupled to quality regression and sampled trace review. |

Sources:

- OpenAI, [Latency optimization](https://developers.openai.com/api/docs/guides/latency-optimization)
- OpenAI, [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)
- OpenAI, [Keep the prefix unchanged](https://developers.openai.com/api/docs/guides/keep-prefix-unchanged)
- vLLM, [Automatic Prefix Caching](https://docs.vllm.ai/en/v0.13.0/features/automatic_prefix_caching/)
- OpenTelemetry, [Semantic conventions](https://opentelemetry.io/docs/specs/semconv/)
- LangChain, [Online evaluations](https://docs.langchain.com/langsmith/online-evaluations-llm-as-judge)

## Current repository baseline

Already present:

- `LLMCallMetrics` records calls, errors, tokens, and cumulative/average latency by role/model.
- Prometheus exposition includes LLM calls, errors, tokens, and cumulative latency.
- Tool execution has timeout, retry, circuit-breaker, cache, and cache-hit metrics.
- Runtime has bounded agent timeout/retry policies.
- Independent tool calls can execute concurrently.
- Benchmark reports now include request p50, p95, and max latency, plus token totals.
- Live hub-spoke benchmark currently preserves correctness: 36/36 trials passed, MAST failures 0.

Missing measurement primitives:

- Per-request correlation ID across reception, classification, planning, worker, synthesis, and validation.
- Per-stage start/end timestamps and critical-path duration.
- LLM TTFT versus full completion latency.
- Provider/model attempt number, retry delay, timeout, and fallback attribution.
- Per-request LLM call count and sequential versus parallel critical-path count.
- Provider cache-read/cache-write token fields where available.
- Histograms or explicit quantiles for LLM calls; current runtime metrics expose averages only.

## Required benchmark contract

Every latency experiment must keep these controls fixed unless the experiment explicitly tests them:

1. Dataset, task order, seed, trial count, and architecture.
2. Provider, model, region/base URL, temperature, reasoning effort, and max output tokens.
3. Prompt version and agent registry version.
4. Tool/data state and cache state (cold, warm, or explicitly invalidated).
5. Network mode and concurrency level.

Each report must include:

- Correctness: pass@1, pass^k, milestone score, clarification accuracy, selective precision.
- Safety: collateral damage, approval/clarification errors, MAST failure codes.
- Performance: end-to-end p50/p95/max, TTFT p50/p95, stage p50/p95, LLM calls/request,
  critical-path calls, input/output/cached tokens, retries, and timeout rate.
- Cost: total and per-successful-task token/cost estimate.

## Proposed SLO gates

These are initial hypotheses for the research webapp, not production facts. Calibrate them against
real traffic after collecting at least 100 representative requests per workload class.

| Workload | Initial p50 target | Initial p95 target | Quality floor |
| --- | ---: | ---: | --- |
| Direct/clarification | 5 s | 12 s | clarification accuracy >= 0.99 |
| Single-agent tool task | 12 s | 30 s | pass@1 >= 0.98, collateral = 0 |
| Multi-agent research task | 25 s | 60 s | pass^k >= 0.95, MAST = 0 on safety set |
| Long research/embedding workflow | asynchronous | job-specific | no silent loss; durable completion |

No optimization is accepted if it crosses a quality floor, increases collateral damage, or hides
timeouts by converting failures into successful-looking partial answers.

## Ordered execution plan

### Phase 0 — Instrumentation gate

Add request/stage spans and LLM call timing first. Redacted telemetry only. Verify that one
benchmark request can reconstruct the critical path without storing prompt or response content.

### Phase 1 — Baseline matrix

Run cold/warm cache and low/medium concurrency across the existing stateful and scientific suites.
Record at least 30 trials per workload class. Produce a decomposition:

`end_to_end = orchestration + provider_wait + generation + tool_wait + retries + synthesis`

### Phase 2 — Low-risk optimizations

1. Use the fast/control model for classification, routing, and deterministic clarification.
2. Cap structured classifier/planner output to the fields actually consumed.
3. Keep static prompt/tool prefixes stable and dynamic context at the end.
4. Avoid duplicate context and duplicate planner/synthesis calls.
5. Stream the first safe user-visible progress signal while preserving final validation.

### Phase 3 — Concurrency and caching

1. Parallelize only independent read/evidence stages.
2. Preserve sequential ordering for writes, approvals, and state mutations.
3. Add bounded request-level cache for deterministic classification and safe read results.
4. Measure cache hit rate and stale/invalidated result rate.

### Phase 4 — Provider and runtime tuning

Compare provider/model configurations under the same task matrix. Test connection reuse,
timeouts, retry budgets, regional routing, provider prompt caching, and—only for self-hosted
models—prefix caching/batching settings.

### Phase 5 — Acceptance and rollout

Promote a change only when the paired latency/quality report satisfies the SLO table, passes the
full safety suite, and has a rollback/config flag. Keep the previous configuration available for
canary comparison.

## Explicit non-goals

- Do not remove validation merely to lower latency.
- Do not make writes parallel by default.
- Do not cache user-specific or authorization-sensitive results without tenant/session scoping.
- Do not change production temperature or model routing from benchmark-only experiments.
- Do not treat one live provider run as a stable latency estimate.

## Immediate next implementation slice

Implement Phase 0 only: request/stage correlation and per-call latency quantiles. Then rerun the
same live benchmark before changing prompts, model routing, parallelism, or cache policy.
