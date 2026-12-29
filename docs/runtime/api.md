# API boundary

`ai.api` is the HTTP transport and request-lifecycle module. It does not classify
requests or coordinate agents; it admits a request, prepares an execution, runs
the orchestrator, and exposes the result.

## Request lifecycle

```text
route → admission → reception → preparation → execution → runner → response
```

- `domains/`: HTTP handlers grouped by business capability (`conversation`, `runs`, `knowledge`, `memory`, `extensions`, `catalog`, `health`).
- `kernel/admission/`: authentication, scope, quota, token budget, and request context.
- `kernel/lifecycle/reception.py`: converts transport input into `InputEnvelope`.
- `kernel/lifecycle/preparation.py`: validates messages, resolves model/context, and selects the graph.
- `kernel/lifecycle/execution.py`: owns leases, concurrency permits, budgets, and `RunSpec` creation.
- `kernel/lifecycle/runner.py`: owns background execution and cleanup.
- `kernel/streaming/`: maps graph events to SSE frames.
- `kernel/schemas.py`: shared transport DTOs.
- `kernel/container.py`: dependency-injection interface for runtime services.
- `kernel/post_turn.py`: post-completion compaction and corpus invalidation.

The orchestrator lifecycle starts only after `kernel/lifecycle/preparation.py` has produced
a validated graph input. Agent selection, planning, execution, validation, and
synthesis belong to `ai.orchestrator`, not this package.
