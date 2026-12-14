# Live Latency Baseline Summary

Date: 2026-12-14

## Fixed controls

- Architecture: `hub_spoke_l4`
- Profile: `bare`
- Seed: `42`
- Temperature: evaluation `0.0`
- Provider/model: configured live provider / `gemini-2.5-flash`
- Trials: one per workload sample
- All completed samples passed correctness and MAST checks.

## Observed samples

| Workload | Cache label | pass@1 | p50/p95/max | Tokens | Artifact |
| --- | --- | ---: | ---: | ---: | --- |
| Stateful API | cold | 1.00 | 142,994 ms | 13,734 | [stateful cold](latency_baseline_stateful_cold_2026-12-14.md) |
| Stateful API | warm repeat | 1.00 | 44,512 ms | 10,693 | [stateful warm](latency_baseline_stateful_warm_2026-12-14.md) |
| Scientific QA | cold | 1.00 | 7,302 ms | 1,324 | [scientific cold](latency_baseline_scientific_cold_2026-12-14.md) |

## Interpretation

The stateful path has a 3.2x difference between the two same-task samples. The sample is too
small to attribute this exclusively to application cache; provider/network variance and the
number of sequential LLM calls are both plausible contributors. Scientific QA follows a
different, much shorter path in this sample. Therefore no optimization should be accepted from
these three samples alone.

## Baseline acceptance condition

Before changing routing or prompts, collect at least 30 samples per workload class with:

- cold and warm cache explicitly labeled;
- provider/model/region and retry/fallback attempts recorded;
- per-stage and per-LLM-call p50/p95/max;
- pass@1/pass^k, collateral damage, clarification accuracy and MAST codes;
- a paired comparison against this report.

The first optimization target is the stateful critical path, but correctness gates remain hard
requirements.

## Expanded 30-trial baseline

| Workload | Samples | pass@1 | pass^3 | p50 | p95 | max | MAST/provider observations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Scientific QA | 30 | 1.00 | 1.00 | 7.243 s | 25.642 s | 25.796 s | No failures |
| Stateful API | 30 | 0.93 | 0.82 | 39.239 s | 56.302 s | 61.353 s | 1 runtime exception, 1 provider-induced incomplete specialist path |

Scientific artifact: [latency_baseline_scientific_30_2026-12-14.md](latency_baseline_scientific_30_2026-12-14.md)

Stateful artifact: [latency_baseline_stateful_30_2026-12-14.md](latency_baseline_stateful_30_2026-12-14.md)

The stateful run also observed provider responses of `503 All upstream provider routes failed or
are currently in circuit breaker cool-down`. These must be recorded as provider availability or
dependency failures in the next evaluator revision, while the user-visible outcome remains a
failed trial. They must not be silently counted as orchestration correctness failures.
