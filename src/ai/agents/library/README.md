# Library agent

The library agent owns paper and collection search, citation curation, library
organization, and confirmation-gated library mutations.

| Package | Responsibility |
|---|---|
| `manifest.py` | Stable identity and capability metadata |
| `module.py` | Dependency composition for the library slice |
| `entrypoint.py` | Root-state adapter |
| `workflow/` | Internal library graph, runner, and state transitions |
| `capabilities/analytics/` | Literature and collection analytics |
| `capabilities/tools/` | Library use cases and tool definitions, including item lifecycle |
| `adapters/gateway/` | Flux library transport adapters |
