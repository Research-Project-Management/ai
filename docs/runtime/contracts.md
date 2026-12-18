# Shared contracts

This package is the cross-layer contract surface. The files are grouped by
domain responsibility even though Python modules remain at this package level.

| Domain | Modules | Boundary |
| --- | --- | --- |
| Agent exchange | `agents/definition.py`, `agents/assignment.py`, `agents/result.py`, `agents/handoff.py`, `agents/registry.py` | agent definition, assignment, result, handoff, registry |
| Workflow | `state.py`, `run_control.py`, `session.py` | graph state and execution lifecycle |
| Classification | `classification.py` | task understanding and execution decision |
| Routing | `routing/decision.py`, `routing/planner.py`, `routing/topology.py` | executable route, planner port, execution topology |
| Context | `context.py`, `context_policy.py` | request scope and LLM context-window port |
| Delivery | `input.py`, `output.py` | inbound validation and post-generation output validation |
| Input | `reception.py`, `interaction.py` | normalized input and user interaction |
| Evidence | `citations.py`, `sources.py`, `knowledge.py` | grounded source data |
| Platform | `auth.py`, `errors.py`, `health.py`, `rate_limit.py` | cross-cutting platform contracts |
| Integration | `hooks.py`, `stream.py` | ports and transport-facing contracts |

New code must import from the canonical domain modules. There is no legacy
contract facade in this package. Contracts crossing persistence or process
seams carry `schema_version`; increment it only with an explicit migration.
