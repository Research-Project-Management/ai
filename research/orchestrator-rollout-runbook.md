# Orchestrator rollout and rollback runbook

This runbook defines the operational gate for a future production candidate.
It does not claim that a canary has already happened.

## Candidate identity

Record the following before deployment:

- Git revision and working-tree status
- dependency lock hash
- prompt IDs and versions
- model provider/model IDs
- taxonomy and policy version
- dataset/evaluation artifact IDs
- named approver and on-call owner

## Rollout ladder

| Stage | Traffic | Minimum observation | Promotion gate |
|---|---:|---:|---|
| Shadow | 0% user-visible | 30 minutes or 100 representative requests | no security violation; trace completeness ≥99% |
| Internal canary | 1% | 30 minutes | error rate ≤2× baseline; p95 latency ≤3× baseline; no P0/P1 |
| Early canary | 10% | 2 hours | same technical gates plus quality/safety metrics non-inferior to baseline |
| Partial | 25–50% | 4 hours | queue depth stable; cost within budget; no new error class |
| Full | 100% | 24 hours | post-deploy smoke and drift review pass |

## Mandatory guardrails

- Kill switch disables the new orchestrator path and routes to the approved
  fallback/unavailable response.
- Prompt/model configuration is pinned per candidate and traceable by ID.
- Destructive and externally visible actions remain approval-gated.
- Alerts cover 5xx/error rate, p95 latency, queue depth, Redis/Qdrant health,
  token cost, safety violations, and classification drift.

## Rollback triggers

Start rollback immediately for any of:

- error rate above 2× baseline for 5 minutes;
- p95 latency above 3× baseline for 5 minutes;
- three consecutive health failures;
- any unauthorized side effect or confirmed data-integrity issue;
- prompt-injection/exfiltration regression in the canary suite;
- quality or grounding regression exceeding the pre-registered threshold.

## Procedure

1. Disable the kill switch/feature flag.
2. Confirm new requests route to the fallback and stop promotion.
3. Drain or cancel in-flight runs according to the runtime policy.
4. Verify Redis stream terminal states and checkpoint availability.
5. Run production smoke checks and compare metrics to baseline.
6. Preserve traces, aggregate metrics, config, and failure samples.
7. File a root-cause report and add a regression test before re-release.

The actual canary and rollback rehearsal must be recorded as a separate
timestamped evidence artifact; this document is the pre-deployment control.
