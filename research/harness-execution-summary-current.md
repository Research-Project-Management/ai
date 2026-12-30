# Harness Evaluation — Current Execution Summary

## Scope

This execution separates two questions:

1. Does the harness change controlled multi-agent RAG behavior when the task
   requires coordination?
2. Is the local service ready for a real-provider replication?

The first question is answered with deterministic, auditable fixtures. The
second is reported separately so provider availability is not counted as a
harness result.

## Controlled results

All matrices use three trials per cell and keep the task, route plan and
profile fixed within each comparison.

### Architecture × harness

| Architecture | Bare | Full harness |
| --- | ---: | ---: |
| Single-agent | 3/3 | 3/3 |
| Multi-agent | 0/3 | 3/3 |

The result was reproduced for handoff, provenance conflict and private/public
air-gap scenarios. The harness effect appears when the multi-agent path needs
state transfer or a coordination control; it is not a generic accuracy gain.

### Routing topology × harness

| Topology | Bare | Full harness |
| --- | ---: | ---: |
| Direct | 3/3 | 3/3 |
| Sequential | 0/3 | 3/3 |
| Parallel | 3/3 | 3/3 |
| Hybrid | 0/3 | 3/3 |

Sequential and hybrid require a stateful handoff. Direct and parallel are
negative controls for that specific mechanism.

### Corpus-backed RAG × harness

| Case | Bare | Full harness |
| --- | ---: | ---: |
| Evidence handoff | 0/3 | 3/3 |
| Provenance conflict | 0/3 | 3/3 |
| Private/public air-gap | 0/3 | 3/3 |
| Retrieval failure recovery | 0/3 | 3/3 |
| Incomplete plan | 0/3 | 3/3 |

The same six-record corpus was used in every run. The expected source was
available in all non-recovery runs; the recovery case injected a retriever
timeout and tested fallback-to-corpus recovery. Retrieval and agent outputs
are deterministic, so this is mechanism evidence rather than model-quality
evidence.

## Local readiness

- `GET /health/ready`: `200 OK`.
- PostgreSQL, Redis and Qdrant: `ok`.
- Fallback: disabled.
- Windows runtime: started with `SelectorEventLoop` so the async PostgreSQL
  pool works correctly.
- Verification: `scripts/verify.py quick` passed.
- Targeted tests: harness 38 passed; eval/integration harness 23 passed.

## Post-boundary rerun

After the private execution graph was changed to return reducer deltas rather
than its full accumulated state, the three controlled matrices were rerun with
three trials per cell. The pass/fail results are unchanged from the controlled
baseline above, and telemetry is no longer double-counted when the execution
subgraph returns to the root graph. The regression test for this boundary is
`test_pre_routing_skips_supervisor_llm_on_unauthorized_and_web_fallback_turns`.

Post-fix artifacts:

- `research/architecture-harness-postfix-2026-12-29.json`
- `research/routing-harness-postfix-2026-12-29.json`
- `research/corpus-rag-harness-postfix-2026-12-29.json`
- `research/harness-boundary-audit-current.md`

Negative-control dataset reruns:

- `research/dataset-scientific-qa-bare-postfix-2026-12-29.json`
- `research/dataset-scientific-qa-full-postfix-2026-12-29.json`
- `research/dataset-stateful-api-bare-postfix-2026-12-29.json`
- `research/harness-results-table-postfix.md`
- `research/dataset-stateful-api-full-postfix-2026-12-29.json`

## HTTP holdout contract

The mock holdout runner was executed through the real FastAPI `/chat/sync`
endpoint with all three LLM roles explicitly replaced by the deterministic
mock. It covered 15 supported tasks and three trials per task:

| Metric | Result |
| --- | ---: |
| Tasks | 15 |
| Trials per task | 3 |
| `pass@1` | 1.000 |
| `pass^3` | 1.000 |
| Input/output tokens | 4,680 / 936 |

This validates the HTTP envelope, slash-command dispatch, memory path,
clarification path, explicit answer routing and output guards. It is a
contract/readiness check with a mock model, not evidence of real-model quality
or an incremental harness effect.

Artifact: `research/http-holdout-mock-current.json`.

Post-boundary rerun artifact: `research/http-holdout-mock-postfix-current.json`
(same 15-task, three-trial result).

## Real-provider boundary

The production role configuration was loaded from `flux-vps-ai` without
printing or committing credentials. It uses three separate role keys for
`default`, `orchestrator` and `execution`, with the production relay endpoint
and models. Local readiness remained `200 OK` after starting with the
SelectorEventLoop and local Redis/Qdrant/PostgreSQL ports. A real `/chat/sync`
request reached the provider and returned `429 window_quota_exceeded`; this is
an external provider rate/window condition and is excluded from harness
accuracy results. Fallback remains disabled.

Repeatable startup: `scripts/start_dev_with_prod_llm.ps1` loads the three role
keys from the production host at process start, keeps local infrastructure on
the development ports, and never writes or prints the credentials.

## Current evidence-supported claim

The current evidence supports the narrower claim that a capability-based
harness can preserve reliability in multi-agent RAG workflows when those
workflows require cross-agent handoff, provenance control, source-boundary
isolation, recovery or completion control.

It does not yet support claims about general model quality, large-scale
scientific QA performance or superiority over an external framework. The next
required replication is the same bare/full comparison on a held-out corpus
with a funded real provider, reporting retrieval recall/MRR, citation
correctness, latency and token cost.

## Artifacts

- `research/routing-harness-matrix-current.json`
- `research/architecture-harness-2x2-current.json`
- `research/corpus-rag-harness-matrix-current.json`
- `evals/ablation/architecture_matrix.py`
