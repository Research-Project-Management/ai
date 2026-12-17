# Editor agent

The editor agent owns LaTeX authoring, analysis, patch proposal, and tabular
document operations. Its public boundary is `AgentDefinition`/`AgentResult`.

| Package | Responsibility |
|---|---|
| `manifest.py` | Stable identity and capability metadata |
| `module.py` | Dependency composition for the editor slice |
| `entrypoint.py` | Root-state adapter and result enrichment |
| `application/` | Editor use cases and execution configuration |
| `prompting/` | Planner, synthesis, and observation prompt builders |
| `workflow/` | Internal editor graph and state transitions |
| `domain/context/` | LaTeX context, structure, citation, and lint rules |
| `domain/patching/` | Anchor resolution and patch validation |
| `domain/tabular/` | Metric parsing and table construction |
| `capabilities/tools/` | LLM-facing tool definitions and handlers |
| `adapters/gateway/` | Flux authoring and document transport adapters |
| `adapters/github/` | GitHub artifact adapter |

Policy enforcement is shared through `ai.shared.workflow.gate`; the editor
provides its HITL policy in `application/config.py`. Workflow owns only state
transitions and orchestration. Editor business rules remain in `domain/`, while
`capabilities/tools/` exposes those rules to the LLM.
