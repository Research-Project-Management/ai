# Orchestration Control Plane Design

## Decision

Treat orchestration as a distinct control-plane group. Domain agents remain
responsible for business work; the control plane owns request lifecycle,
routing, safety, execution control, and result quality.

This is an incremental upgrade of the current graph, not a rewrite.

## Target topology

```text
Reception (outside graph)
    |
    v
Initializer
    |
    v
Execution Classifier
    |
    v
Policy Gate
    |
    v
Selector
    |
    v
Planner
    |
    v
Executor / Domain Capability Group
    |
    v
Execution Control -> Termination
    |
    v
Synthesizer -> Validator -> Response
```

The first implementation step is to extract classification from `turn_init`
into a graph node. The graph may temporarily keep the same runtime behaviour
while the seam is introduced.

## Responsibility matrix

| Module | Owns | Must not own | Main interface |
|---|---|---|---|
| Reception | Envelope creation, request metadata, input validation | Agent choice, planning, domain work | `InputEnvelope -> AcceptedEnvelope` |
| Initializer | Root state creation, context assembly, run defaults | Intent policy, agent selection | `AcceptedEnvelope -> RootState` |
| Execution Classifier | Intent, capabilities, disposition, topology, confidence | Permission decisions, execution, plan steps | `RootState -> ExecutionClassification` |
| Policy Gate | Risk, approval, refusal, evidence requirements | Domain reasoning, plan generation | `ExecutionClassification -> PolicyDecision` |
| Selector | Agent/capability selection | Step-by-step planning, business output | `PolicyDecision -> RoutingDecision` |
| Planner | Ordered/parallel execution plan | Permission decisions, direct execution | `RoutingDecision -> ExecutionPlan` |
| Executor | Execute an approved task through an agent/tool | Global termination, unrelated routing | `ExecutionTask -> TaskResult` |
| Execution Control | Retry, timeout, pause/resume, budgets, trace | Domain interpretation | `TaskResult -> ControlDecision` |
| Termination | Continue, synthesize, stop, or escalate | Producing final prose | `RunState -> TerminationDecision` |
| Synthesizer | Combine approved outputs into response material | New task delegation | `ExecutionTrace -> DraftResponse` |
| Validator | Output policy, schema, citations, completeness | Replanning arbitrary work | `DraftResponse -> ValidatedResponse` |

## Domain and platform groups

```text
AI Company
├── Orchestration Control Plane
│   ├── Reception
│   ├── Context
│   ├── Classification
│   ├── Policy
│   ├── Routing
│   ├── Planning
│   ├── Execution Control
│   ├── Termination
│   └── Output Quality
├── Domain Capability Groups
│   ├── Research
│   ├── Engineering
│   ├── Product
│   ├── Project Management
│   ├── QA
│   └── Security
├── Shared Platform Services
│   ├── Model Gateway
│   ├── Tools
│   ├── Retrieval
│   ├── Memory
│   └── Evidence
└── Governance
    ├── Safety
    ├── Evaluation
    ├── Audit
    └── Human Approval
```

Domain agents receive an `ExecutionTask` and return a `TaskResult`. They do
not decide whether a destructive action is allowed, whether another domain
must be invoked, or when the whole run terminates.

## Seams and dependency rules

- `shared/contracts` defines stable contracts only; it does not import
  `ai.orchestrator`, `ai.agents`, or `ai.api`.
- `orchestrator` may depend on shared contracts and domain-agent adapters.
- Sibling domain agents do not import one another.
- Reception depends on contracts, not on graph internals.
- The graph composes modules; it should not contain classification rules.
- Tests cross the same interfaces as production callers.

## Incremental implementation sequence

1. Keep `InputClassification` backward-compatible and add the execution
   concepts required by routing: disposition and topology.
2. Add a dedicated classifier node with a small graph interface.
3. Add a dedicated policy-gate node; preserve current policy behaviour.
4. Move selector dispatch to consume the policy decision.
5. Separate selector output from planner input.
6. Add explicit `clarify`, `approval`, and `reject` routes.
7. Measure routing accuracy, approval recall, ambiguous false-direct, and
   plan/execution outcomes before enabling more autonomous topologies.

## Non-goals for this iteration

- No new domain agents.
- No dynamic self-modifying graph.
- No unrestricted agent-to-agent delegation.
- No replacement of the existing LangGraph runtime.
- No movement of Reception into the graph.
