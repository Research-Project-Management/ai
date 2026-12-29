# AI service architecture

This document is the placement rule for `src/ai`. A module belongs where its
responsibility lives, not where its caller happens to be.

## Dependency direction

```text
api ────────────────┐
composition ────────┼──> orchestrator ───> harness ───> shared
agents ─────────────┘          │              │
                               └──────────────┘
```

`shared/` is the lowest layer. It may not import `api`, `agents`,
`orchestrator`, or `harness`. Sibling agents may not import one another.
`composition/` is the application composition root and may assemble concrete
adapters from all higher-level packages.

## Package responsibilities

| Package | Owns | Must not own |
| --- | --- | --- |
| `api/` | HTTP/SSE transport, request admission, response serialization | agent business logic or graph policy |
| `composition/` | runtime dependency graph, lifespan, concrete agent assembly | request handling or agent workflow steps |
| `orchestrator/` | root graph and control-plane routing | domain-agent tools and gateway implementations |
| `harness/` | execution governance: budget, approval, air-gap, verification, telemetry | choosing the business agent or HTTP transport |
| `agents/<name>/` | one domain agent and its adapters | sibling-agent imports or root routing |
| `shared/contracts/` | typed cross-layer data and ports | orchestration algorithms or I/O side effects |
| `shared/agent_runtime/` | common invocation/result adaptation for agents | agent selection or domain behavior |
| `shared/workflow/` | reusable tool-workflow primitives | a specific agent's graph or domain rules |
| `shared/persistence/` | concrete persistence adapters | request routing or agent policy |
| `shared/resilience/` | cross-cutting reliability mechanisms | domain-specific tool behavior |

## Orchestrator placement

```text
orchestrator/
├── composition.py          # extension bundle injected into root nodes
├── graph.py                # StateGraph assembly only
├── pipeline/               # graph nodes and node-local implementations
│   ├── classifier/
│   ├── supervisor/
│   ├── execution/
│   ├── synthesizer/
│   ├── validation/
│   ├── nodes.py            # dependency-injected node container
│   └── ...
├── governance/             # admission, routing and integrity policy
├── context/                # context window, compaction and curation
├── prompting/              # prompt construction
└── pipeline/execution/     # private dispatch, workers, tools, and round joins
```

`pipeline/` contains graph execution responsibilities only. Runtime extension
bundles, persistence assembly, and application wiring stay outside it.

Shared contract modules are separated by domain. `contracts/agents/registry.py`
owns the specialist catalog; `contracts/routing/delegation.py` owns the
bounded delegation plan contracts (`DelegationPlan`, `DelegationTask`,
`DelegationTopology`); `contracts/routing/planner.py` owns the planner
port; `contracts/input.py` owns inbound validation; `contracts/output.py` owns
post-generation drafts and validation; and `contracts/context_policy.py` owns
the LLM context-window port. These boundaries replace the former mixed
`orchestration.py` module, so a caller does not import unrelated contracts.

## Agent placement

Every domain agent follows this shape:

```text
agents/<name>/
├── manifest.py             # stable identity and capability metadata
├── entrypoint.py            # AgentDefinition adapter
├── module.py                # domain composition root
├── workflow/                # the agent's internal graph and state
├── capabilities/            # business capabilities such as tools or retrieval
├── adapters/                # external system ports and adapters
└── domain/                  # domain models and ports when needed
```

The root orchestrator invokes only `AgentDefinition.handler`. It does not
import private workflow nodes. The runtime projects root state into
`AgentInvocationState` and accepts only `AgentResult` back.

## Audit rules

- One file has one dominant business responsibility.
- A `contract` module declares types/ports; it does not execute I/O.
- A `node` adapts graph state to one control-plane action; it does not assemble
  the whole application.
- A `workflow` owns state transitions inside one agent; it is not the root
  multi-agent pipeline.
- A `module` or `composition` file may wire dependencies, but must not become a
  dumping ground for domain behavior.
- The root graph uses explicit control-plane nodes: `initializer`, `classifier`,
  `supervisor`, `execution`, `synthesizer`, and `validator`. Answer, tool,
  agent, and round-join workers stay inside the private execution subgraph.
  Routing, route validation, and round joining stay in focused modules under
  `pipeline/supervisor/` and `pipeline/execution/`.

## Design-pattern map

The implementation uses patterns where they reduce coupling or make execution
behavior explicit:

| Pattern | Canonical location | Purpose |
|---|---|---|
| Composition Root | `composition/`, `agents/*/module.py` | Construct concrete dependencies in one place |
| Adapter | `agents/*/entrypoint.py`, `agents/*/adapters/` | Translate external contracts without leaking transport details |
| Registry | `shared/contracts/agents/registry.py`, agent tool/provider registries | Resolve named capabilities without hard-coded branching |
| Strategy | search providers, rerankers, context policies, guards | Swap algorithms behind a narrow port |
| Chain of Responsibility | `harness/governance/policy.py`, fetch ladders, output guards | Apply ordered policy/processing steps with short-circuiting |
| State Machine / Workflow | `orchestrator/pipeline/`, `agents/*/workflow/` | Make transitions and termination conditions explicit |
| Value Object | `shared/contracts/`, agent-local configuration models | Validate immutable data at boundaries |

Do not add a pattern merely to rename a function or wrap one implementation.
Prefer the existing typed ports and return normalized `AgentResult` values so
the orchestrator can synthesize consistently. Output quality is enforced by
the output-guard chain, citation provenance, groundedness checks, and bounded
agent state—not by adding another LLM pass by default.
