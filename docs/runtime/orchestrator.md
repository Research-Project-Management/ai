# Orchestrator module map

The orchestrator is the control plane for request routing and multi-agent
execution. Place code by responsibility, not by the order in which a graph
node happens to call it.

## Canonical packages

| Package | Responsibility |
|---|---|
| `context/` | Context windows, compaction, memory curation, query extraction, and context rendering |
| `governance/` | Admission/routing policy, output policies, integrity guards, and execution quality controls |
| `pipeline/` | All LangGraph nodes and their node-local implementations, arranged by execution flow |
| `prompting/` | Prompt builders for classifier, supervisor, answer, context, and synthesis |
| `pipeline/execution/` | Dispatch, answer/tool execution, specialist workers, and round joins |

## Root files

- `graph.py` assembles and compiles the LangGraph graph.
- `composition.py` owns the orchestrator extension bundle used to inject optional
  runtime integrations into the node container.
- Prompt builders live as one file per node under `prompting/`; shared render helpers live in
  `prompting/sections.py`. Governance policies live in
  `governance/`. Import these canonical modules directly.

## Dependency direction

```text
graph ───> pipeline
   │
   ├── context / prompting / execution
   ├── governance policies and guards
   └── shared contracts

pipeline ───> context / prompting / runtime / governance / shared contracts
```

`shared/contracts` is the canonical location for state and cross-package
contracts (including `shared/contracts/routing/delegation.py` for
`DelegationPlan` and `ExecutionTopology`); do not add a second state or routing
contract under `orchestrator/`.

`pipeline/execution/` is the private execution kernel, not a second root graph.
The LangGraph root owns control-plane routing; execution modules own dispatch,
answer/tool loops, specialist workers, round joins, and recovery policies.
Durable runtime contracts live in `shared/contracts/workflow/runtime/`, while
runtime lifecycle transitions live in `shared/workflow/lifecycle.py`.

## Runtime lifecycle

```text
admitted -> planning -> dispatched -> running -> collecting
                                      ↓
                              round_completed
                               ↙            ↘
                         planning       synthesizing
                                           ↓
                                      completed
```

`RuntimeSnapshot` and `RuntimeEvent` are persisted in workflow state. A task
attempt receives a deterministic idempotency key. Specialist failures are
retried only when their structured `AgentError` is retryable and the bounded
`RetryPolicy` permits another attempt. Stream-level cancellation and failures
also update the checkpoint to `cancelled` or `failed`.

Provider fallback is limited to transient timeout, network, rate-limit, and
server failures. Authentication and other rejected requests surface directly
without spending another provider/key attempt. Streaming may switch providers
only before its first chunk, so a partial answer is never silently replayed.
Specialist retries reuse one task-level idempotency key; a separate
`runtime_attempt_key` identifies each retry for tracing and diagnostics.
The chat deadline is attached to synchronous, SSE, detached `/runs`, and
resume entrypoints. Specialist attempts, provider failover, and each tool's
retry loop consume the remaining request budget; a tool retry cannot restart
its full timeout window. Tool retries are limited to idempotent calls and
transient network, timeout, 408, 429, or 5xx failures; auth and validation
responses fail immediately.

## Placement rules

- The graph exposes `initializer`, `classifier`, `supervisor`, `execution`,
  `synthesizer`, and `validator`. Answer, tool, specialist, and round-join
  nodes are private to `pipeline/execution/`.
- `classifier/` owns classification and bounded context planning.
- `supervisor/` owns deterministic routing, planning, and route validation.
- `execution/` owns dispatch, answer/tool loops, specialist workers, and round joins.
- `nodes.py` owns the dependency-injected node container; `graph.py` remains the
  composition root that wires the StateGraph.
- Policy implementation belongs in `governance/`: `admission.py` normalizes
  the execution decision and projects it into an executable route, and guards
  protect execution/output. The classifier node invokes admission policy
  directly; there is no separate `policy_gate` graph node.
- Classification is intentionally split into three standard control-plane
  concepts: `TaskUnderstanding` describes the request, `ExecutionConstraints`
  applies policy, and `RouteDecision` selects the executable route. The first
  two are grouped in `shared/contracts/classification.py`; the route remains
  in `shared/contracts/routing/decision.py`.
- `ClassificationContext` is a bounded projection of relevant conversation and
  space state. Its `ContextFact` values carry source, scope, confidence, and
  optional expiry metadata. It is passed to the LLM classifier and Supervisor
  prompt and persisted in workflow state; raw unbounded conversation history is
  not used as classifier context.
- Deterministic classification is the default primary path. Optional LLM semantic
  classification is enabled explicitly and falls back to deterministic rules when
  unavailable or invalid; hard preflight/policy checks remain deterministic.
- `dispatcher.py` is the execution boundary invoked from the supervisor route.
  It dispatches the canonical route without adding a redundant root graph node.
