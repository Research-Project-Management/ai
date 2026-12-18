# Flux AI documentation

This is the single home for service design and package responsibility maps.

## Map

- [`architecture/README.md`](architecture/README.md): dependency direction and placement rules.
- [`architecture/glossary.md`](architecture/glossary.md): shared domain vocabulary.
- [`agents/README.md`](agents/README.md): agent package standard and agent map.
- `agents/*.md`: one responsibility map per domain agent.
- `runtime/*.md`: API, orchestrator, workflow, contracts, and shared runtime maps.

Evaluation documentation stays under [`../evals/`](../evals/), next to the
datasets and runners it describes. `evals/external/` is imported upstream
documentation and is not part of Flux's documentation hierarchy.

Root policy files are intentionally kept at the repository root:
`README.md`, `AGENTS.md`, and `CLAUDE.md`.
