# Experiment agent

The experiment agent owns scientific experiment tracking, run analysis,
statistical evaluation, and reproducibility artifacts.

| Package | Responsibility |
|---|---|
| `manifest.py` | Stable identity and capability metadata |
| `module.py` | Dependency composition for the experiment slice |
| `entrypoint.py` | Root-state adapter and result enrichment |
| `domain/` | Pure experiment business rules, models, scope resolution, and gateway ports |
| `application/` | Experiment service, tool contracts, handlers, and registry |
| `adapters/` | Concrete HTTP clients implementing domain gateway ports |
| `prompting/` | Planner and synthesizer prompt construction |
| `workflow/` | LangGraph state, nodes, graph assembly, and execution sequencing |

The dependency direction is deliberately one-way:

```text
entrypoint/module
        ↓
workflow → application → domain
    ↓          ↓          ↑
prompting   adapters ─────┘
```

`workflow/` owns sequencing, not business rules. `application/` owns the
experiment use cases and invokes domain ports through injected adapters.
`domain/` has no HTTP, LangGraph, or LLM dependencies. There is no local
`policy/` package because approval policy is a shared runtime concern; the
experiment workflow only supplies its tool policy configuration to the shared
policy gate.
