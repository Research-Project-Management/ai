# Harness Boundary Audit — Current

## Scope

This audit records the post-fix evidence for the boundary between the private
execution graph and the root orchestration graph. It is an implementation and
evaluation audit, not evidence of real-provider model quality.

## Invariant under test

The private execution graph returns a complete state snapshot, while the root
graph applies reducers to state updates. The boundary must therefore project
the snapshot into deltas before returning it to the root graph. Otherwise an
already accumulated value is fed into an additive reducer a second time.

The implementation is in `src/ai/orchestrator/graph.py:50-111` and is applied
at `src/ai/orchestrator/graph.py:216`. It handles:

- appended reducer fields (`messages`, `agent_outputs`, `blackboard`, runtime
  events and governance events) as appended items only;
- `HarnessTelemetry` as field-wise counter deltas;
- `RunUsage` as token deltas with end-to-end latency preserved by max-merge;
- ordinary state fields as changed-value updates.

The root reducer that makes the telemetry issue observable is
`src/ai/shared/contracts/workflow/state.py:129-146`, where telemetry updates
are merged additively.

## Regression evidence

`tests/unit/harness/test_architecture_invariants.py:371` exercises the actual
root graph and verifies that deterministic pre-routing avoids the Supervisor
LLM while reporting one bypass, not two. The harness test suite passes **38/38**.

The focused evaluation/integration set passes **61/61**, covering the
architecture matrix, routing matrix, corpus-backed RAG matrix, live-runner
unit tests and the HTTP/evaluation contracts.

## Controlled experiment evidence

The post-fix artifacts contain three trials per cell:

- `research/architecture-harness-postfix-2026-12-29.json`
- `research/routing-harness-postfix-2026-12-29.json`
- `research/corpus-rag-harness-postfix-2026-12-29.json`
- `research/http-holdout-mock-postfix-current.json`

The pass/fail results reproduce the earlier controlled matrices. The rerun
confirms that the boundary fix changes accounting correctness, not the task
outcome: multi-agent coordination cases requiring handoff, provenance,
air-gap, recovery or completion control pass with the full harness and fail in
the corresponding bare fixture; negative-control routes remain unchanged.

## Quality gates and runtime

- Ruff: PASS.
- `scripts/gates/run_gates.py --strict-stale`: PASS.
- `scripts/verify.py quick`: PASS.
- `GET http://127.0.0.1:18420/health/ready`: HTTP 200; PostgreSQL, Redis and
  Qdrant are ready.
- `.env.example` is intentionally absent; the config test
  `tests/integration/test_config.py:394` asserts that state.

## Claim boundary

Supported claim: the harness implementation preserves reducer/accounting
integrity at the execution boundary and, in deterministic controlled fixtures,
enables the tested coordination controls without changing the task/corpus
between bare and full profiles.

Not supported by this audit: general LLM quality, scientific-QA
generalisation, superiority over an external framework, or live-provider
latency/cost. The real-provider generation path remains separately dependent
on provider account availability; mock and deterministic results must not be
presented as model-quality results.
