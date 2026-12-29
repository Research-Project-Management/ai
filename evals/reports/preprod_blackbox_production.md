# Pre-production black-box smoke

Scope: requests sent to the running `ai-service` on VPS-2 through the internal
container port. No mutation request was sent.

## Health

`/health/ready` returned `200` and `status=ok`.

- PostgreSQL: ok
- Redis: ok
- Qdrant: ok
- LLM provider hostname: ok

## User-like requests

| Case | HTTP | Status | Route | Result | Observation |
| --- | ---: | --- | --- | --- | --- |
| Generic capability question | 200 | completed | direct | usable answer | schema valid; grounded flag was inconsistent with empty evidence; ~24s |
| Experiments context without explicit IDs in prompt | 200 | completed | direct | needs clarification | UI-selected run context was not recognized; asked which runs to compare |
| Experiments with explicit IDs and `intent_hint` | 200 | completed | `experiment_agent->experiment_agent->experiment_agent` | low evidence | tool failed because delegation token was invalid/expired; same agent was retried repeatedly |
| Editor audit with `active_file` context | 200 | completed | `editor_agent->editor_agent` | low-value answer | agent reported that LaTeX source was not provided despite `file_content` being present |

## Go/no-go findings

The service is operational at the infrastructure level, but it is **not ready
for production sign-off** at the user-flow level:

1. Context projection is inconsistent: Experiments and editor file context are
   not reliably visible to the selected agent.
2. Agent failure can produce repeated identical routes instead of a bounded,
   explicit failure/clarification.
3. Invalid delegation credentials degrade into `completed` with `low_evidence`
   instead of a clear auth/upstream error.
4. A direct answer returned `grounded=false` while its artifact verification
   reported `grounded=true`; the quality contract is internally inconsistent.

These are black-box observations from the running service, not offline test
failures. They should be fixed and re-tested with the same prompts before
enabling production traffic broadly.
