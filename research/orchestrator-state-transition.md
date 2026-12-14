# Orchestrator state transition table

The graph route and the durable runtime phase are related but not identical:
the graph selects the next node, while `RuntimeSnapshot` records the lifecycle
phase and rejects invalid transitions.

| Graph boundary | Runtime phase before | Runtime phase after | Owner |
|---|---|---|---|
| request admitted | `created` | `admitted` | initializer/admission |
| classify/context/plan | `admitted` | `planning` | classifier/planner |
| coordinator emits specialist work | `planning` | `dispatched` | coordinator |
| specialist/direct work starts | `dispatched` | `running` | executor/worker |
| worker outputs collected | `running` | `collecting` | termination |
| round bookkeeping complete | `collecting` | `round_completed` | round runtime |
| another round required | `round_completed` | `planning` | planner routing |
| no more work | `round_completed` | `synthesizing` | synthesizer routing |
| final output accepted | `synthesizing` | `completed` | validator |

Any phase may transition to `failed`, `timed_out`, or `cancelled` only when the
corresponding runtime event and reason are recorded. Terminal phases have no
outgoing transitions.

## Graph-level terminal rules

- `direct_executor` may loop through `direct_tool_executor`, but must end at
  `validator`.
- A specialist always returns to `termination` before another planner round or
  synthesis.
- `synthesizer` always returns to `validator`.
- `validator` may end the run or return to `planner` only with structured
  verification feedback and a bounded retry count.
- A planner/selector output is never trusted until its shared contract is
  validated.

## State ownership rules

| State group | Writer | Readers |
|---|---|---|
| `input_envelope`, `messages` | reception/initializer | classifier, context planner |
| `classification_*` | classifier/admission | selector, planner, prompts |
| `context_plan`, `context` | context planner | selector, planner, workers |
| `routing_decision`, `delegation_plan` | selector/planner | coordinator, runtime |
| `active_*`, `agent_outputs` | worker invocation | termination, synthesizer, validator |
| `blackboard`, `entity_ledger` | runtime/harness | coordinator, workers, synthesizer |
| `runtime_snapshot`, `runtime_events` | runtime lifecycle | API, telemetry, recovery |
| `governance_events` | governance | audit/telemetry |
| `final_response`, `verification_feedback` | synthesizer/validator | API, bounded replan |
