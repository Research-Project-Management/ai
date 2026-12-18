# Project agent

The project agent owns research-project work items, team operations, workload
analysis, milestones, and project health reporting.

| Package | Responsibility |
|---|---|
| `manifest.py` | Stable identity and capability metadata |
| `module.py` | Dependency composition for the project slice |
| `entrypoint.py` | Root-state adapter and result enrichment (`space_id` is canonical) |
| `application/` | Project context hydration and use-case runtime boundary |
| `domain/` | Project context models, entity resolution, and deterministic analytics |
| `prompting/` | Planner and synthesis prompts |
| `workflow/` | Internal project graph, runner, and state |
| `capabilities/tools/` | LLM-facing tool definitions and handlers |
| `adapters/gateway/` | Flux project transport adapters |
