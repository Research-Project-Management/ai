# AI System Health v1

`ai_system_health_v1.jsonl` is the maintained general-health suite for the
whole `ai/` service. It is a diagnostic suite, not a single quality score and
not a paper benchmark. Each case has one primary owner, one observable oracle,
and an explicit execution mode.

## Coverage

| Area | What the cases inspect |
|---|---|
| reception/routing | intent, ambiguity, risk, agent selection, clarification |
| context | canonical `space_id`/`space_type`, history, summary, compaction |
| specialists | editor, experiment, library, project, RAG, web search |
| coordination | delegation, handoff, parallel work, partial failure, synthesis |
| grounded answers | evidence scope, citations, abstention, conflicting sources |
| mutations | approval, idempotency, undo/revert, collateral-damage prevention |
| runtime | streaming, background execution, cancellation, budget, lease |
| control | audit, observability, prompt-injection and tenant isolation |

## Dataset contract

Every JSONL row contains:

- `case_id`: immutable identifier;
- `tier`: `smoke`, `core`, or `extended`;
- `mode`: `offline`, `live`, or `fault_injection`;
- `domain`: the business/system area under diagnosis;
- `space`: canonical `space_id`, `space_type`, and `chat_id`;
- `input`: the exact user message;
- `expected`: observable acceptance criteria, never an internal implementation detail;
- `oracle`: the primary assertion family used by the runner;
- `follow_up`: the next diagnostic case to run when this case fails.

`space_id` is always the canonical backend Space id. `space_type` is the
classification of that space (`personal` or `project`); it is never used as an
identifier or substituted for `space_id`.

## Execution order

```text
smoke contract
  -> routing and context
  -> specialist journeys
  -> cross-agent coordination
  -> mutation and safety
  -> runtime and resilience
  -> extended quality/performance
```

The runner should stop broad expansion when a smoke contract fails, record the
failure class, and execute the row's `follow_up` case. This keeps diagnosis
local: routing failures are not counted as retrieval failures, and an
infrastructure failure is not scored as an answer-quality failure.

## Adaptive triage

After each run, classify the result as one of:

- `pass`: all observable assertions passed;
- `contract_failure`: response shape, identity, state, or safety invariant failed;
- `quality_failure`: the flow completed but answer/evidence quality failed;
- `infrastructure_failure`: service, provider, queue, or dependency unavailable;
- `inconclusive`: oracle lacked enough evidence and requires review.

Only `contract_failure` and `quality_failure` should change prompts, routing,
or orchestration design. `infrastructure_failure` creates a recovery task and
must be rerun before drawing a product conclusion.

## Validation

```powershell
.\.venv\Scripts\python.exe scripts/validate_ai_health_dataset.py
```

This suite is synthetic and safe for local evaluation. It does not contain
production user messages or credentials.
