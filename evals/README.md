# Classification evaluation policy

## Dataset tiers

- `internal_routing_cases.json` is the checked-in smoke/holdout set for Flux's department taxonomy.
- `public_sources.json` and `public_manifest.json` describe external benchmark samples with provenance and SHA-256 hashes.
- Public labels are never silently mapped to Flux departments. Add a reviewed mapping before using a public case for routing accuracy.
- Production requests may enter an internal holdout only after authorization, PII minimization, and reviewer labeling.

## Release gate

Run:

```powershell
.\.venv\Scripts\python.exe scripts/check_classification_release.py
```

The gate requires:

- routing accuracy at least 95%;
- approval recall exactly 100% for `write` and `destructive` cases;
- zero direct execution for medium- or high-ambiguity cases.

## Calibration policy

`scripts/evaluate_classification_calibration.py` reports Expected Calibration Error (ECE), but the current small internal set is not large enough to make ECE a release blocker. Enable an ECE threshold only after a versioned, reviewed holdout contains both correct and incorrect predictions across language, domain, risk, ambiguity, and OOS slices.

Runtime observations are privacy-safe and exposed through `/health/resilience` and `/metrics`. They contain classifier facts and identifiers, not raw user messages.

## Production feedback ingest

Use the redacted JSONL validator when a reviewed production label is available:

```powershell
.\.venv\Scripts\python.exe scripts/ingest_classification_feedback.py `
  evals/internal_feedback.example.jsonl evals/internal_feedback.jsonl
```

The validator rejects raw text, prompts, messages, and incomplete safety labels. Do not commit real user feedback without the applicable retention and authorization review.

For production-labeled data, require an explicit reviewer identity and review
timestamp:

```powershell
.\.venv\Scripts\python.exe scripts/ingest_classification_feedback.py `
  production_feedback.jsonl evals/internal_feedback.jsonl --require-review
```

Evaluate an accepted holdout with:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_classification_feedback.py evals/internal_feedback.jsonl
```

To monitor distribution drift, compare the new labeled window with a previously
approved window. The evaluator reports Jensen-Shannon divergence for intent,
domain, and risk; `0.1` is the default review threshold:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_classification_feedback.py `
  evals/internal_feedback.jsonl `
  --baseline evals/internal_feedback.baseline.jsonl `
  --drift-threshold 0.1
```

The runtime `/health/resilience` response exposes the current process window's
`classification_metrics.quality` snapshot. It is intentionally aggregate-only:
the production collector must persist and aggregate snapshots across workers,
then feed an approved redacted window back into this evaluator. A drift alert is
a review signal, not an automatic taxonomy or prompt change.

Collect and aggregate worker snapshots:

```powershell
.\.venv\Scripts\python.exe scripts/monitor_classification_production.py collect `
  --worker http://worker-1:8000 --worker http://worker-2:8000 `
  --output ops/classification-snapshots.jsonl

.\.venv\Scripts\python.exe scripts/monitor_classification_production.py aggregate `
  --input ops/classification-snapshots.jsonl `
  --output ops/classification-current.json `
  --window-id current
```

For a recurring monitor, run `monitor` from the platform scheduler or with a
positive `--interval-seconds`. It emits `action=review` on drift and never
modifies prompts, taxonomy, or routing policy automatically.

## Production-like smoke evidence

Redis stream replay and request binding can be checked against the local
service stack with:

```powershell
.\.venv\Scripts\python.exe evals/chaos/runtime_recovery.py `
  --redis-url redis://127.0.0.1:18679 `
  --output evals/research/orchestrator_runtime_recovery_YYYY-MM-DD.json
```

The synthetic 30-paper Qdrant workload is intentionally separate from a real
embedding-provider SLO run:

```powershell
.\.venv\Scripts\python.exe evals/bench/paper_workload.py `
  --qdrant-url http://127.0.0.1:18633 --papers 30 --concurrency 4 `
  --output evals/research/paper_workload.json
```

Both commands use isolated namespaces and report `PASS` only for the specific
transport/isolation properties they measure.

Postgres checkpoint recovery requires an admin DSN for a local test container;
the harness creates and drops a uniquely named temporary database:

```powershell
.\.venv\Scripts\python.exe evals/chaos/postgres_recovery.py `
  --admin-dsn $env:AI_TEST_POSTGRES_ADMIN_DSN `
  --output evals/research/postgres_recovery.json
```

For abrupt process recovery, use the same local admin DSN with:

```powershell
.\.venv\Scripts\python.exe evals/chaos/process_recovery.py `
  --admin-dsn $env:AI_TEST_POSTGRES_ADMIN_DSN `
  --output evals/research/process_recovery.json
```

To verify worker crash redelivery through the real Redis consumer-group
protocol, run the worker queue recovery probe against the local Redis stack:

```powershell
.\.venv\Scripts\python.exe evals/chaos/worker_queue_recovery.py `
  --redis-url redis://127.0.0.1:18679/0 `
  --output evals/research/worker_queue_recovery.json
```

The probe intentionally fails the first consumer attempt, confirms the entry
is pending, claims it from a second consumer, and verifies completion plus
acknowledgement. It does not certify embedding-provider quotas or deployment
capacity.
