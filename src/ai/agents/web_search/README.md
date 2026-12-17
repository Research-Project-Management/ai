# Web search agent

The web search agent owns public-web and academic search, safe fetching,
evidence ranking, and grounded external citations.

| Package | Responsibility |
|---|---|
| `manifest.py` | Stable identity and capability metadata |
| `module.py` | Dependency composition for the web-search slice |
| `entrypoint.py` | External-source scope adapter and result mapping |
| `prompting/` | Planner, coverage, and synthesis prompts |
| `workflow/` | Internal search graph and state transitions |
| `capabilities/fetch/` | SSRF-safe URL fetching and source extraction |
| `capabilities/ranking/` | Evidence scoring, deduplication, and triage |
| `capabilities/search/` | Search providers, cache, and domain scope |

## Business contract

`web_search_agent` owns public-web and public-academic discovery. It does not own
orchestrator routing, private-space retrieval, or Flux Library mutations.

| Mode | Allowed source class | Empty-result behavior |
|---|---|---|
| `direct_url` | Explicit URLs, DOI, arXiv, or caller-provided sources | Fetch, report blocked/unavailable, or abstain |
| `web` | Web providers only | Retry web or abstain; never silently switch to scholarly search |
| `scholar` | OpenAlex, arXiv, Crossref | Retry scholarly search or abstain; never silently switch to web |
| `hybrid` | Web and scholarly providers | Combine both classes and preserve provenance |

The workflow distinguishes `results`, `no_results`, `provider_unavailable`, and
`not_applicable`. Coverage is not claim truth: the answer must still pass
claim-level grounding before citations are released.
