# Orchestrator release-readiness record — 2026-12-13

Last evidence update: 2026-12-14 (Asia/Bangkok)

## Decision

**NO-GO for production promotion.** The implementation has a passing local
quality baseline and several verified safety/contract controls, but the
evidence set is not yet sufficient for a production claim or a paper claim.

This is an evidence record, not an approval. Deployment approval, owner, and
rollback sign-off remain separate decisions.

## Verified evidence

| Check | Command / artifact | Result |
|---|---|---|
| Repository lint and AST gates | `python scripts/verify.py quick` | PASS |
| Strict stale gates | `python scripts/gates/run_gates.py --strict-stale` | PASS |
| Ruff | `ruff check src tests` | PASS |
| SSE timeout containment | `pytest -q tests/unit/evals/test_sse_load_bench.py` | PASS, 1 test |
| In-process SSE smoke | `evals/research/orchestrator_load_smoke_2026-12-13.json` | PASS transport, 1 and 4 concurrent; not capacity certification |
| Redis/Qdrant-backed SSE smoke | same artifact | PASS: 1/4 concurrent complete; 4 requested with cap 2 yields 2 successful and 2 bounded 503 sheds |
| Redis cross-client recovery | `evals/research/orchestrator_runtime_recovery_2026-12-14.json` | PASS: replay, resume cursor, request binding, and terminal status |
| Postgres checkpoint recovery | `evals/research/orchestrator_postgres_recovery_2026-12-14.json` | PASS: state recovered across two saver lifecycles using a temporary database |
| Abrupt process checkpoint recovery | `evals/research/orchestrator_process_recovery_2026-12-14.json` | PASS: writer exit 17, new reader recovered state and did not rerun graph |
| Worker queue crash redelivery | `evals/research/orchestrator_worker_queue_recovery_2026-12-14.json` | PASS: first consumer left a transient failure pending; second consumer reclaimed, completed, and acknowledged it |
| Detached runner graph failure | `tests/unit/api/test_background_runner_recovery.py` | PASS: terminal error close is emitted and stream is finalized |
| 30-paper ingestion/retrieval smoke | `evals/research/orchestrator_paper_workload_30_2026-12-14.json` | PASS: 120 chunks indexed, 8/8 retrieval queries returned 5 hits, cross-space isolation 0 hits |
| Resilience/queue/provider integration scope | observability, ingestion jobs, resilience shield, provider failover suites | PASS, 35 tests |
| Cross-cutting candidate suite | orchestrator, harness, runtime, API recovery, queue, and integration scopes | PASS, 241 tests |
| Chaos matrix | `evals/research/orchestrator_chaos_matrix_2026-12-14.json` | PARTIAL: Redis, Postgres checkpoint, worker redelivery, and deterministic faults PASS; deployment-container restart and provider quota remain untested |
| BYOK/model/quota controls | API hardening, concurrency, model binding, and key-pool suites | PASS, 14 tests |
| Rollout control | `research/orchestrator-rollout-runbook.md` | Defined; canary/rollback rehearsal not yet executed |
| Reproducibility manifest | `evals/research/orchestrator_repro_manifest_2026-12-14.json` | Generated; explicitly reports dirty working tree, so release freeze is not yet achieved |
| Classification baseline | `scripts/evaluate_l5_classification.py` | PASS, 16/16 cases |
| Public OOS robustness | `scripts/evaluate_public_oos.py` | PASS, 200 cases |
| Internal routing baseline | `scripts/evaluate_internal_routing.py` | PASS, 120 cases |
| Security boundary regression | `tests/unit/harness/test_security_boundaries.py` | PASS in targeted run |
| Prompt metadata coverage | `tests/unit/orchestrator/test_prompt_registry_coverage.py` | PASS in targeted run |
| Runtime schema/trace tests | migration, runtime, trace targeted suites | PASS in targeted runs |
| Graph/model trace seam | `tests/unit/harness/test_trace.py`, SSE/integration smoke | PASS: control-node and model spans retain prompt/model metadata without payloads |
| Orchestrator unit scope | `pytest -q tests/unit/orchestrator` | PASS, 120 tests |
| Harness/checkpointer/runtime scope | targeted harness/shared suite | PASS, 70 harness tests plus shared checks |
| Orchestrator integration scope | `test_orchestrator.py` + `test_multi_agent_l4.py` | PASS, 18 tests |

## Explicit gaps

The following are not marked as passed because their evidence is still absent:

- deployment-topology crash/restart recovery across API and worker containers, plus provider quota exhaustion; local worker redelivery and Postgres/process recovery are verified separately
- RTO/RPO measurements for short and long research workflows
- complete child-span and metric export validation in a production-like
  telemetry backend
- end-to-end authorization, tool-output injection, exfiltration, confused
  deputy, and scope-escalation tests
- every production prompt resolved through the registry with offline quality
  gates and rollback signals
- frozen train/dev/holdout manifests and single-agent, rule-only, LLM-only,
  and full multi-agent comparisons
- 30–50 paper concurrent ingestion/retrieval benchmark with production
  embeddings and worker-container restart chaos cases
- published SLOs, shadow traffic, canary, rollback rehearsal, and post-release
  drift review
- reproducibility bundle containing commit, lockfile, model IDs, prompt
  versions, seeds, datasets, raw aggregates, and failure analysis
- repository-wide pytest was started but intentionally stopped after an
  unbounded run produced no final report; its partial progress is not counted
  as evidence

## Environment constraint

The in-process benchmark path imports the FastAPI application and is slow in
the current Python 3.13 environment during FastAPI/email-validator startup.
The request watchdog itself is verified independently and the timeout unit
test passes, but no in-process capacity number is reported as production
evidence until startup latency is measured in the target deployment image.

## Promotion criteria

Promotion can be reconsidered only after the explicit gaps are converted into
versioned reports with candidate commit, environment, configuration, command,
timestamp, pass/fail status, and raw aggregate output. A green local lint or
unit-test run alone is not sufficient evidence for production readiness.
