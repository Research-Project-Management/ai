# Editor agent

The editor agent owns LaTeX authoring, analysis, patch proposal, and tabular
document operations. Its public boundary is `AgentDefinition`/`AgentResult`.

| Package | Responsibility |
|---|---|
| `manifest.py` | Stable identity and capability metadata |
| `module.py` | Dependency composition for the editor slice |
| `entrypoint.py` | Root-state adapter and result enrichment |
| `workflow/` | Internal editor graph and state transitions |
| `capabilities/context/` | LaTeX context, structure, citation, and lint analysis |
| `capabilities/patching/` | Anchor resolution and patch validation |
| `capabilities/tabular/` | Metric parsing and table construction |
| `capabilities/tools/` | Editor use cases and tool definitions |
| `adapters/gateway/` | Flux authoring and document transport adapters |
| `adapters/github/` | GitHub artifact adapter |
