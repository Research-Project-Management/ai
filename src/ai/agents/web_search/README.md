# Web search agent

The web search agent owns public-web and academic search, safe fetching,
evidence ranking, and grounded external citations.

| Package | Responsibility |
|---|---|
| `manifest.py` | Stable identity and capability metadata |
| `module.py` | Dependency composition for the web-search slice |
| `entrypoint.py` | External-source scope adapter and result mapping |
| `workflow/` | Internal search graph and state transitions |
| `capabilities/fetch/` | SSRF-safe URL fetching and source extraction |
| `capabilities/ranking/` | Evidence scoring, deduplication, and triage |
| `capabilities/search/` | Search providers, cache, and domain scope |
