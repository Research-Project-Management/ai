# Harness Ablation Results — 2026-12-29

## Scope

The ablation suite exercises the multi-agent harness without depending on a live LLM provider. Specialist workers and planner responses are deterministic test doubles; the suite measures orchestration and harness behavior.

## Results

- Reproducible diagnostic matrix (`7 profiles × 5 scenarios × 1 trial`): **pass**.
  - `bare`: 0.00 pass@1.
  - `full`: 1.00 pass@1.
  - Each leave-one-out profile: 0.80 pass@1 and fails only its targeted scenario.
  - Report artifact: `research/harness-ablation-diagnostic-2026-12-29.json`.
- Extended stochastic matrix (`7 profiles × 24 scenarios × 1 seeded trial`): **pass**.
  - `bare`: 0.38 pass@1.
  - `full`: 1.00 pass@1.
  - Removing blackboard, provenance, air-gap, governor, or verifier reduced pass@1 to 0.92, 0.92, 0.88, 0.83, and 0.79 respectively.
  - Report artifact: `research/harness-ablation-extended-2026-12-29.json`.
- Leave-one-out five-scenario matrix: **pass**.
  - `full`: 5/5.
  - `bare`: 0/5.
  - Each ablated profile fails only its targeted capability scenario.
- Extended 24-scenario deterministic and stochastic matrix: **pass**.
  - Negative controls remain present.
  - The full profile maintains 1.00 pass@1 and pass^k.
  - Ablated profiles expose the expected reliability gap under stochastic trials.
- Three-trial diagnostic replication (`7 profiles × 5 scenarios × 3 trials`):
  **pass**.
  - `bare`: 0.00 pass@1 / pass^k.
  - `full`: 1.00 pass@1 / pass^k.
  - Every leave-one-out profile: 0.80 pass@1 / pass^k and fails only its
    targeted capability scenario in all three trials.
  - Report artifact: `research/harness-ablation-diagnostic-3trials-2026-12-29.json`.
- Three-trial extended stochastic replication (`7 profiles × 24 scenarios × 3
  trials`): **pass**.
  - `bare`: 0.47 pass@1 and 0.29 pass^k.
  - `full`: 1.00 pass@1 and 1.00 pass^k.
  - Leave-one-out pass@1: 0.88 without blackboard, 0.86 without provenance,
    0.88 without air-gap, 0.85 without governor, and 0.86 without verifier.
  - Report artifact: `research/harness-ablation-extended-3trials-2026-12-29.json`.
- HTTP/SSE harness profile override and telemetry contract: **pass**.

### Stateful API dataset

- `stateful_api`, seed 42, 6 cases, three architectures, `full` profile:
  - `single_flat`: **0.17** pass@1; collateral damage **0.33**.
  - `sequential_chain`: **0.83** pass@1; collateral damage **0.00**.
  - `hub_spoke_l4`: **1.00** pass@1; collateral damage **0.00**.
  - Multi-agent clarification accuracy: **1.00**.
- The same six cases under `bare` produced the same accuracy values. This means
  the current offline stateful fixture is architecture-sensitive but does not
  isolate an incremental harness effect; it must not be used alone to claim a
  harness gain.
- Reports: `research/dataset-stateful-api-full-2026-12-29.json` and
  `research/dataset-stateful-api-bare-2026-12-29.json`.
- A hub-spoke leave-one-out sweep (`bare`, `full`, and all five
  `without_*` profiles) also produced **1.00 pass@1**, **0.00 collateral**, and
  **1.00 clarification accuracy** for every profile. The only visible change
  was latency, so this fixture currently has no harness-capability sensitivity.
- Profile reports: `research/dataset-stateful-api-hub-*.json`.

### Live HTTP check

- The live diagnostic was executed against the local AI service, but all
  profiles received upstream `429 window_quota_exceeded` errors in
  `project_agent` calls. The service itself accepted the requests; no valid
  LLM output or telemetry was produced (`LLM Hops = 0`).
- This run is an environment/provider availability check only and is excluded
  from every accuracy or harness-effect conclusion.
- Raw report: `research/harness-ablation-live-diagnostic-2026-12-29.json`.

## Corrections made

1. Updated ablation fixtures to the current `build_root_graph(default_llm=...)` interface.
2. Injected all three LLM role doubles in the HTTP test so no test accidentally calls a live provider.
3. Restored the explicit `needs_followup` contract: a planner response with `needs_followup=true` returns to the supervisor even when no pre-materialized stage remains. `max_rounds` still bounds repeated follow-up rounds.
4. Made ablation graph imports lazy so the runner does not initialize the full LangGraph/Pydantic stack before it starts executing scenarios.
5. Fixed a real root-graph loop: `execution_next` is a one-hop marker and was
   surviving into the next supervisor round, causing the old execution path to
   replay indefinitely after clarification. Blocked/empty decisions now end in
   synthesis, and validation cannot bypass the round budget.

## Interpretation

The harness ablation layer is now executable and internally reproducible. The results support testing harness capabilities—handoff blackboard, provenance, air-gap isolation, governor, verifier, and reliability behavior—without conflating them with provider availability.

## Dataset Sanity Check

- `scientific_qa`, seed 42, 5 cases, and three architectures were run once with both `bare` and `full` profiles.
- The topology result was identical under both profiles: `single_flat` 0.40, `sequential_chain` 0.60, and `hub_spoke_l4` 1.00 pass@1.
- This workload is therefore **not harness-sensitive** in its current form. It is suitable for comparing architectures, but not for claiming an incremental harness effect because none of the harness failure/coordination conditions are exercised.
- Reports: `research/dataset-scientific-qa-bare-2026-12-29.json` and `research/dataset-scientific-qa-full-2026-12-29.json`.
