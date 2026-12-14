# Agent package standard

Every domain agent is a package under `ai.agents.<name>`. The package owns
domain behavior; the orchestrator owns routing, delegation, rounds, and
synthesis.

## Canonical package shape

```text
<agent>/
├── manifest.py     # stable identity and capability metadata
├── module.py       # composition root
├── entrypoint.py   # external agent handler / seam
├── workflow/       # graph, state, and domain nodes
├── capabilities/   # optional: domain actions such as retrieval or tools
├── verification/   # optional: domain-specific output checks
└── adapters/       # optional: external system adapters
```

`manifest.py`, `module.py`, `entrypoint.py`, and `workflow/` are the stable
seams. The other directories are named by business responsibility and are
added only when that responsibility has its own interface and tests. Runtime
configuration and internal workflow contracts remain local to the agent.
`ai.shared.contracts.agents` remains the cross-agent contract surface.
`ai.orchestrator` never imports agent-internal nodes.

## Invocation rule

```text
orchestrator → AgentDefinition.handler → agent entrypoint → agent workflow → AgentResult
```

An agent workflow may contain many nodes, but those nodes are implementation
steps of one agent, not additional agents. Agents do not call sibling agents
directly; the orchestrator controls delegation and handoff.
