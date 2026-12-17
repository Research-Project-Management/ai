# Undo/Revert lifecycle survey

## Scope

This note surveys the lifecycle of user-triggered undo for distributed tool
mutations and compares it with the current Flux implementation. No runtime
change is made by this survey.

## External reference model

The feature is a saga/compensating-transaction capability, not a database
rollback. A completed write is compensated by a new, business-specific write.

- [AWS Saga pattern](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/saga-patterns.html): a saga coordinates local transactions and uses compensation for backward recovery; orchestration is suitable when there are multiple participants.
- [Azure Compensating Transaction pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/compensating-transaction): compensation is application-specific, may not restore the original state under concurrent changes, must be resumable, and each compensating command should be idempotent.
- [Temporal error handling and Saga guidance](https://docs.temporal.io/develop/python/best-practices/error-handling): register compensations with each completed step, execute them in reverse order, tolerate compensation failures, and rely on durable workflow state/retries.
- [MicroProfile LRA](https://microprofile.io/specifications/): long-running actions coordinate loosely coupled participants through compensation and eventually consistent outcomes.

## Canonical lifecycle

```text
declare mutation contract
  -> capture the required pre-state/version
  -> execute the forward backend write
  -> persist the mutation and inverse action durably
  -> expose undo capability and audit data
  -> user requests undo for a turn or selected mutation
  -> authorize space/trace and check concurrency/version
  -> execute inverse actions in dependency-safe order
  -> retry or resume failed compensation
  -> reconcile final state and emit audit/telemetry
  -> mark terminal result and clean only completed journal items
```

The usual order is LIFO, but the inverse order must be defined by business
dependencies; reverse order is a default, not a universal law.

## Responsibility boundary

### Shared resilience layer

Owns the generic mechanism: journal storage, correlation by `space_id` and
`trace_id`, ordering, retries, idempotency handling, status mapping, resume,
audit, and the revert endpoint.

### Agent/domain layer

Owns the business contract for each write: operation, entity, pre-state,
version/ETag, inverse API, dependency order, reversibility, confirmation
requirements, and irreversible side effects. Shared must never infer how a
Project, Library, Experiment, or Editor entity is restored.

### Backend

Owns the actual write and compensating API semantics, including conditional
updates and idempotency behavior.

## Current Flux evidence

The current implementation already has the shared skeleton:

- `src/ai/shared/resilience/mutations.py` provides journal binding, mutation
  recording, revert execution, LIFO traversal, 404 handling, and result states.
- `src/ai/shared/resilience/journal_store.py` provides memory/Redis journal
  storage.
- `src/ai/api/domains/conversation/threads.py` exposes turn revert and optional
  thread rewind with mutation compensation.
- Project tools currently register inverse actions for creation of work items,
  labels, comments, milestones/status updates, and snapshot-based work-item
  updates.

## Gaps before calling the lifecycle closed

1. Every write tool needs an explicit mutation contract; unregistered writes
   must fail the gate rather than silently become non-undoable.
2. The record must include a normalized operation, agent, `space_id`,
   `trace_id`, pre-state/version, inverse action, and idempotency key.
3. Journal persistence must survive a process crash between the forward write
   and mutation registration; an outbox or backend-side operation record is
   required for strict guarantees.
4. Compensation needs conditional/version-aware writes so undo does not
   overwrite a later user update.
5. Compensation failures need durable retry/resume state, alerting, and an
   operator-visible terminal state.
6. Irreversible actions need an explicit contract and user-facing explanation;
   `irreversible` must be a designed outcome, not an accidental omission.
7. Tests must cover every write tool: success, partial failure, retry,
   duplicate undo, concurrent modification, process restart, and mixed
   reversible/irreversible turns.

## Closure criteria

The feature is lifecycle-complete only when all of these are true:

- every mutation is classified and contract-validated;
- every reversible mutation has a tested inverse action;
- every inverse action is idempotent and version/concurrency safe;
- journal and compensation progress are durable and resumable;
- partial failure is visible and recoverable;
- repeated Undo is safe;
- audit links forward and inverse operations by `space_id`, `trace_id`, and
  `mutation_id`;
- integration tests prove the complete flow against a backend-like transport.

## Decision

Keep the generic engine in Shared and define business compensation contracts
per agent. Do not implement more tool-specific undo actions until the shared
contract and coverage gate are finalized.
