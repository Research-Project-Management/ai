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
| `prompting/` | Prompt builders (`*_prompt.py`, `prompts.py`) for direct and planner workflows |
| `runtime/` | Task execution policies (`policies.py`) and round/plan lifecycle (`round.py`) |

## Root files

- `graph.py` assembles and compiles the LangGraph graph.
- `composition.py` owns the orchestrator extension bundle used to inject optional
  runtime integrations into the node container.
- Prompt builders live in `prompting/prompts.py`; governance policies live in
  `governance/`. Import these canonical modules directly.

## Dependency direction

```text
graph ───> pipeline
   │
   ├── context / prompting / runtime
   ├── governance policies and guards
   └── shared contracts

pipeline ───> context / prompting / runtime / governance / shared contracts
```

`shared/contracts` is the canonical location for state and cross-package
contracts (including `shared/contracts/routing/delegation.py` for
`DelegationPlan` and `ExecutionTopology`); do not add a second state or routing
contract under `orchestrator/`.

`runtime/` is the execution kernel, not a second graph engine. The LangGraph
graph owns workflow routing; runtime contracts record the durable run phase and
the execution seams around dispatch, rounds, completion, and recovery policies.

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

- The graph exposes `initializer`, `classifier`, `supervisor`, `direct`,
  `direct_tools`, `synthesizer`, `validator`, and conditional `termination`
  nodes. Implementations live in focused modules or subpackages.
- `classifier/` owns classification and bounded context planning.
- `planner/` owns deterministic fast routing, supervisor planning, and
  delegation-plan validation.
- `executor/` owns direct response and direct tool invocation.
- `nodes.py` owns the dependency-injected node container; `graph.py` remains the
  composition root that wires the StateGraph.
- Policy implementation belongs in `governance/`: `admission.py` normalizes
  the execution decision and projects it into an executable route, and guards
  protect execution/output. The classifier node invokes admission policy
  directly; there is no separate `policy_gate` graph node.
- Classification is intentionally split into three standard control-plane
  concepts: `TaskUnderstanding` describes the request, `ExecutionDecision`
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
- `coordinator.py` is an execution boundary invoked from the planner dispatch
  edge. It validates a delegation plan without adding a redundant graph
  superstep; specialist invocation remains in `specialist.py`.
