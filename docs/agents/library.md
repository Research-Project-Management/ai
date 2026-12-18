# Library agent

The library agent owns paper and collection search, citation curation, library
organization, and confirmation-gated library mutations.

| Package | Responsibility |
|---|---|
| `manifest.py` | Stable identity and capability metadata |
| `module.py` | Dependency composition for the library slice |
| `entrypoint.py` | Root-state adapter |
| `domain/` | Library business rules and item lifecycle invariants |
| `application/` | Library use-case services and operation contracts |
| `capabilities/` | User-facing Library capabilities and analytics |
| `prompting/` | Planner and synthesis prompts for the agent |
| `workflow/` | Internal graph, runner, state, and observation verification |
| `adapters/gateway/` | Flux library transport adapters |

`orchestrator/` selects this agent; `workflow/` runs it; `application/` executes
use cases; `domain/` owns business rules. Tools must not duplicate domain rules
or call transport code outside the application boundary.
