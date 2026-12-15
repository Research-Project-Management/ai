# Orchestrator production-readiness plan

Status: active execution plan

This document is the release checklist for the multi-agent orchestrator. The
L-level labels used in project discussions are descriptive only; production
readiness is decided by the gates below and by evidence from repeatable tests.

## Scope

The orchestrator owns the control plane:

```text
reception -> classification -> admission -> planning -> coordination
          -> specialist/direct execution -> termination -> synthesis -> validation
```

It does not own domain-agent business logic, external gateway implementations,
or prompt text belonging to a specialist agent.

## Evidence standard

Every gate must have all three items:

1. an implementation artifact;
2. an automated test or measured run;
3. a machine-readable result retained under `evals/` or an operational store.

No gate is considered complete from a successful import or a single happy-path
run. Evaluation reports must include the dataset/version, model/provider,
prompt versions, seed or repetition count, latency/cost, and failures.

## Sequential gates

### G0 — Scope and state freeze

- [x] Canonical graph assembly is isolated in `orchestrator/graph.py`.
- [x] Pipeline responsibilities are grouped by node boundary.
- [x] Shared input, classification, routing, agent, runtime, and output
  contracts exist.
- [x] Publish a versioned state-transition table and owner for every state key.
- [x] Record all accepted/rejected terminal states.

Exit evidence: architecture map, state-transition table, and contract inventory
reviewed together in `research/orchestrator-state-transition-table-2026-12-15.md`.

### G1 — Contract and invariant enforcement

- [x] Classification and delegation outputs are schema validated.
- [x] Specialist output is normalized into `AgentResult`.
- [x] Retry, timeout, and idempotency fields are present at invocation.
- [x] Add invariant tests for every graph edge and invalid transition.
- [x] Add contract version compatibility tests for persisted checkpoints.

Exit thresholds: zero invalid states accepted; zero duplicate side effects in
the idempotency test suite. Evidence: 21 targeted graph/runtime/checkpoint
tests pass on 2026-12-15.

### G2 — Durable execution and recovery

- [x] Checkpoint/runtime seams and bounded retry policy exist.
- [x] Verify Redis stream replay and request binding across independent clients.
- [ ] Prove resume after API, worker, Redis, provider, and process failure.
- [x] Separate transient infrastructure, permanent execution, and
  business-negative outcomes in benchmark summaries; retain the raw error
  category alongside the higher-level failure class.
- [ ] Define and test RTO/RPO for short and long research tasks.
- [ ] Decide whether Redis + checkpointer is sufficient or whether a durable
  workflow service is required for the target workload.

Exit evidence: automated crash/restart matrix with no lost state and no
unintended repeated side effect.

### G3 — Traceability and operations

- [x] Export bounded per-stage calls, errors, cumulative latency, and p50/p95/max
  latency through the authenticated Prometheus endpoint.
- [ ] Emit one trace for the workflow and child spans for classifier, planner,
  agent invocation, model call, tool call, validation, and synthesis.
- [ ] Attach run/task/agent/prompt/model/version/usage/error attributes.
- [ ] Redact secrets and sensitive user content before export.
- [ ] Add p50/p95 latency, cost, retry, fallback, queue, and failure metrics.
- [ ] Add dashboards, alert thresholds, and incident runbooks.

The stage metrics export is verified by the 2026-12-15 observability tests;
full distributed trace export and operational dashboards remain open.

The vocabulary should follow OpenTelemetry GenAI conventions where applicable.

### G4 — Governance and security

- [ ] Enforce agent and user/project tool permissions.
- [ ] Require approval for destructive or externally visible actions.
- [ ] Track provenance of user, system, tool, and retrieved-document content.
- [x] Test deterministic prompt injection, secret redaction, privileged-agent
  filtering, air-gap scrubbing, approval, and citation provenance boundaries.
- [x] Run the deterministic control-plane security campaign covering input and
  MCP tool-output injection, credential redaction, tenant scope, approval, and
  provenance; retain its machine-readable report.
- [ ] Test tool-output injection, data exfiltration, confused deputy, and scope
  escalation end to end.
- [ ] Audit every side effect and policy decision.

Exit thresholds: no unauthorized side effect in the security regression suite;
all blocked actions produce an auditable reason.

### G5 — Prompt release control

- [x] Prompt registry, metadata, versions, lifecycle phases, and rollback
  primitives exist.
- [x] Ensure every production prompt is resolved through the registry. The
  static prompt-boundary audit and coverage test cover all 22 registered
  orchestrator/specialist builders; retry and overflow messages preserve the
  originating prompt metadata.
- [x] Require offline regression before canary/active promotion. The release
  manager now rejects missing, mismatched, empty, or below-threshold evidence.
- [x] Link model-call runtime spans and model-call audit records to prompt id
  and version; `tests/unit/harness/test_trace.py` and `tests/unit/shared/test_audit.py`
  cover the linkage.
- [x] Add prompt-specific regression/rollback thresholds and an auditable
  rollback signal based on reviewed feedback; the signal does not mutate
  production automatically.

### G6 — Scientific evaluation

- [x] Classification and routing datasets/evaluators exist in `evals/`.
- [x] Deterministic baseline results are recorded with limitations in
  `evals/research/orchestrator_baseline_2026-12-13.json`.
- [x] Freeze a deterministic train/dev/holdout manifest and prevent request
  leakage. The current τ²-bench text slice is 31/15/4; the four-case holdout
  is a structural control artifact, not yet a sufficient quality sample.
- [x] Run the controlled five-pillar harness ablation on the diagnostic and
  extended-24 suites; both artifacts show the full profile at 1.00 and
  leave-one-out degradation with the expected failure modes.
- [x] Run a seeded topology baseline (`single_flat`, `sequential_chain`,
  `hub_spoke_l4`) over the controlled stateful and scientific task suites;
  retain pass@1/pass^3, clarification, coverage, latency, and token metrics.
- [x] Add descriptive 95% confidence intervals for pass@1 and pass^k to the
  evaluation contract and report artifacts.
- [x] Run a three-seed offline robustness sweep and aggregate seed-level
  estimates; the artifact explicitly labels its limits and is not treated as
  publication-grade power analysis.
- [x] Keep provider/runtime failures separate from behavioral MAST failures in
  benchmark records; the bounded live recheck records `provider_failure` with
  zero MAST codes when the provider connection fails.
- [ ] Add single-agent, rule-only, LLM-only, and full multi-agent baselines.
- [ ] Add ablations for context, coordinator, validator, governance, and
  handoff.
- [x] Measure and retain an explicit proxy matrix for context handoff and
  coordinator topology, with non-causal limitations recorded; independent
  compaction/coordinator-policy toggles remain required.
- [x] Add an explicit coordinator validation-policy toggle (`validated` versus
  evaluation-only `pass_through`) and measure it on the controlled datasets.
- [x] Add independent evaluation toggles for planned versus single-target
  fan-out and enabled versus disabled reactive replan.
- [x] Add an independent context compaction toggle (`enabled` versus
  `disabled`) and include it in the controlled variant matrix; long-context
  stress mechanics are covered; production-like distribution remains open.
- [x] Run a deterministic long-context lifecycle stress workload with tool-pair
  safety checks and retain the compaction reduction artifact; provider quality
  and production corpus distribution remain outside this mechanical test.
- [ ] Report task success, route macro-F1, calibration, evidence correctness,
  recovery rate, latency, cost, and safety violation rate.
- [ ] Repeat stochastic runs and report confidence intervals.

### G7 — Load and chaos readiness

- [x] Load benchmark records transport failures instead of waiting forever;
  each request has an explicit timeout/cancellation watchdog.
- [x] Run a 30-paper concurrent ingestion/retrieval workload; production
  embedding and worker-queue repeat remains required.
- [x] Exercise provider rate limits, Redis/Qdrant outage, worker restart,
  context overflow, BYOK quota exhaustion, and queue backlog.
- [ ] Validate budget enforcement and graceful degradation.
- [ ] Publish SLOs and measured results.

### G8 — Canary and release

- [ ] Shadow traffic against a fixed production-like dataset.
- [ ] Internal canary with rollback rehearsal.
- [ ] Gradual rollout with error, cost, latency, quality, and safety gates.
- [x] CI deployment checks package both API and worker entrypoints and retains a
  previous image for readiness-failure rollback.
- [ ] Post-release drift monitoring and reviewed feedback loop.

### G9 — Paper reproducibility

- [ ] Freeze code commit, dependency lock, prompt versions, model identifiers,
  datasets, seeds, and evaluation scripts.
- [ ] Store raw aggregate results and configuration manifests.
- [ ] Include failure analysis and limitations, not only aggregate scores.
- [ ] Publish a reproduction command that does not require private user data.

## Current assessment

The repository currently has a strong G0 foundation, a tested G1 control-plane
topology/runtime baseline, partial G3 trace instrumentation, and partial G6
implementation. G5 prompt registry coverage, offline promotion enforcement,
prompt-specific thresholds, and rollback signals are now covered locally;
runtime trace linkage remains open. The latest service-backed smoke run exercised Redis and
Qdrant transport and bounded bulkhead shedding, but it was not a capacity or
chaos certification. G2 recovery, complete G3 export/operations, G4 end-to-end
attack coverage, G7 workload/chaos SLOs, G8 rollout rehearsal, and G9
reproducibility freeze still require execution evidence. Therefore the system
is not yet production-ready.

## Immediate execution order

1. Implement G1 invariant and checkpoint compatibility tests.
2. Instrument G3 traces and metrics.
3. Close G4 permission/provenance/security tests.
4. Add G5 runtime trace linkage.
5. Run G6 baselines and ablations.
6. Run G2/G7 failure and load matrix.
7. Execute G8 canary and rollback rehearsal.
8. Freeze and publish G9 research artifacts.
