# Orchestrator Dataset Manifest

This file records upstream benchmark references only. No benchmark snapshot is
retained locally or designated as an official baseline. Upstream sources require
separate review and explicit selection before reuse.

| Dataset | Local snapshot | Upstream revision | License | Orchestrator use |
| --- | --- | --- | --- | --- |
| ToolSandbox | Not retained | `c8571d7854316d2e1c5f288e59fe1e34e53f6dd1` | See upstream `LICENSE` | Stateful execution, milestone DAG, clarification, dependency ordering |
| tau2-bench | Not retained | `d92229001ad574251e4696545abcae1e74c3edaf` | See upstream `LICENSE` | User-agent-tool policy, multi-turn state, domain workflows |
| MultiAgentBench/MARBLE | Not retained | `8892e9cfb69282db568e6b018f2b1cd8eec31ba6` | MIT, see upstream `LICENSE` | Coordination topology and milestone collaboration |
| BFCL v4 | Not retained | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` | Apache-2.0, see upstream `README.md` | Tool selection, arguments, parallel calls, multi-turn recovery |

GAIA is intentionally not copied into this repository. Its held-out test set
and access terms require use through the official dataset or leaderboard.

The previous tau2-bench adapter depended on a retained upstream checkout and is
no longer maintained. Any future adapter needs a reviewed, versioned source and
an explicit test contract.

## Source links

- ToolSandbox: https://github.com/apple/ToolSandbox
- tau2-bench: https://github.com/sierra-research/tau2-bench
- MultiAgentBench/MARBLE: https://github.com/MultiagentBench/MARBLE
- BFCL: https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
- GAIA: https://ai.meta.com/research/publications/gaia-a-benchmark-for-general-ai-assistants
