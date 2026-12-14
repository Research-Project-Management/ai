# Project agent

The project agent owns research-project work items, team operations, workload
analysis, milestones, and project health reporting.

| Package | Responsibility |
|---|---|
| `manifest.py` | Stable identity and capability metadata |
| `module.py` | Dependency composition for the project slice |
| `entrypoint.py` | Root-state adapter and result enrichment |
| `workflow/` | Internal project graph and state transitions |
| `capabilities/analytics/` | Workload, contribution, and health analytics |
| `capabilities/resolution/` | Project and entity resolution |
| `capabilities/tools/` | Project use cases and tool definitions |
| `adapters/gateway/` | Flux project transport adapters |
