# Orchestrator state-transition inventory — 2026-12-15

This is the canonical control-plane transition table for the current root
graph. The API reception layer constructs `InputEnvelope`; it is not a graph
node. `graph.py` is the composition root and `pipeline/` owns executable graph
nodes.

## Request boundary

```text
API request
  -> InputEnvelope (reception)
  -> WorkflowState.input_envelope
  -> initializer
```

The envelope preserves raw messages, normalized messages, channel, stateless
mode, workspace identity, and request context. The initializer projects the
bounded workflow context and resets per-turn accumulators.

## Graph transitions

| Current node | Decision/condition | Next node | Terminal? |
|---|---|---|---|
| START | always | initializer | no |
| initializer | always | classifier | no |
| classifier | always | context_planner | no |
| context_planner | always | selector | no |
| selector | always | selection_plan | no |
| selection_plan | deterministic direct route | direct_executor | no |
| selection_plan | LLM/deferred delegation | planner | no |
| selection_plan | synthesize route | synthesizer | no |
| planner | always | coordinator | no |
| coordinator | validated delegation requiring specialists | specialist `Send` fan-out | no |
| coordinator | direct route | direct_executor | no |
| coordinator | no executable work / synthesis | synthesizer | no |
| specialist | always | termination | no |
| termination | more stages, retry, or reactive replan | planner | no |
| termination | round complete | synthesizer | no |
| direct_executor | pending direct tool calls | direct_tool_executor | no |
| direct_executor | no pending tools | validator | no |
| direct_tool_executor | tool result | direct_executor | no |
| synthesizer | always | validator | no |
| validator | correction required and budget remains | planner | no |
| validator | output allowed | END | yes |

The specialist rows are dynamically materialized from `AgentRegistry`; an
agent name cannot collide with a reserved root node. The coordinator is an
execution boundary that validates a `DelegationPlan`; it does not create an
extra graph superstep.

## Runtime lifecycle

The persisted `RuntimeSnapshot` follows these accepted transitions:

```text
created -> admitted -> planning
planning -> dispatched -> running -> collecting -> round_completed
round_completed -> planning       # follow-up/replan
round_completed -> synthesizing   # no more work
synthesizing -> planning          # validator correction
synthesizing -> completed
planning -> synthesizing          # direct/synthesis path
planning -> completed             # only through lifecycle bridge
any non-terminal phase -> failed | timed_out | cancelled
```

`completed`, `failed`, `timed_out`, and `cancelled` are terminal. No terminal
phase may resume. `advance_runtime` records lifecycle bridge events when a
graph seam skips intermediate implementation steps, while the snapshot still
contains the complete legal phase path.

## Accepted output states

| Output state | Meaning | Evidence surface |
|---|---|---|
| `completed` | validator allowed final response | `final_response`, artifacts/citations, runtime `completed` |
| `interrupted` | checkpoint contains a pending HITL interrupt | API sync response / SSE `hitl.interrupted` |
| `failed` | structured unrecoverable error | `AgentError`/run terminal event |
| `timed_out` | bounded run or stage deadline exceeded | runtime snapshot and run telemetry |
| `cancelled` | user/system cancellation | cancellation registry and terminal event |

`interrupted` is an API projection of a non-terminal checkpoint state, not a
new runtime phase; resuming it must re-enter the checkpointed graph without
replaying completed tool work.

## Verification

- `tests/unit/orchestrator/test_graph_topology.py` verifies the root control
  nodes and route edges.
- `tests/unit/orchestrator/test_runtime_state_machine.py` verifies legal path,
  rejected skips, and terminal irreversibility.
- `tests/unit/orchestrator/test_runtime_lifecycle.py` verifies lifecycle
  bridge events and checkpointed snapshot coercion.
- `tests/integration/test_library_agent.py` and
  `tests/integration/test_project_agent.py` verify the `interrupted` projection
  and resume behavior.
