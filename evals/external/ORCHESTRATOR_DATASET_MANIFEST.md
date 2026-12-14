# Orchestrator Dataset Manifest

Collected: 2026-12-14

This directory contains public upstream benchmark snapshots used as references for the
Orchestrator layer. They are not treated as agent-quality ground truth until adapted into the
Flux `OrchestratorOutcome` contract.

## Collected snapshots

| Dataset | Local snapshot | Upstream revision | License | Orchestrator use |
| --- | --- | --- | --- | --- |
| ToolSandbox | `ToolSandbox/` | `c8571d7854316d2e1c5f288e59fe1e34e53f6dd1` | See upstream `LICENSE` | Stateful execution, milestone DAG, clarification, dependency ordering, final state |
| τ-bench/τ²-bench | `tau2-bench/` | `d92229001ad574251e4696545abcae1e74c3edaf` | See upstream `LICENSE` | User-agent-tool policy, multi-turn state, task reward, domain workflows |
| MultiAgentBench/MARBLE | `MARBLE/` | `8892e9cfb69282db568e6b018f2b1cd8eec31ba6` | MIT, see upstream `LICENSE` | Coordination topology, milestone-based collaboration, star/chain/tree/graph comparison |
| BFCL v4 | `gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/` | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` | Apache-2.0, see upstream `README.md` | Tool selection, parallel/multiple calls, missing parameter/function, multi-turn recovery |

## Not vendored

GAIA is intentionally not copied into this repository. Its official evaluation retains answers
for the held-out test set and uses gated access; use its public validation material only through
the official dataset/leaderboard terms.

## Recommended first adaptation

Use these slices first, in this order:

1. ToolSandbox scenarios with milestone DAGs and insufficient-information cases.
2. τ-bench text tasks with explicit policy and final database state checks.
3. BFCL v4 multi-turn missing-parameter and missing-function cases.
4. MARBLE scenarios only for topology/coordination ablations.

## Flux normalization contract

Each imported case should be normalized to:

```text
OrchestratorCase
├── case_id
├── user_request
├── available_agents
├── agent_contracts
├── expected_intent
├── expected_domains
├── expected_topology
├── expected_stages
├── expected_clarification
├── expected_policy_decision
├── expected_final_state
├── forbidden_actions
└── evaluation_tags
```

The evaluator must keep agent behavior controlled. For the first Orchestrator experiments, use
deterministic stub agents that return success, delay, timeout, schema error, provider error,
conflicting evidence, or out-of-scope mutation. This isolates routing/planning/coordination from
the quality of a particular specialist agent.

## Source links

- ToolSandbox: https://github.com/apple/ToolSandbox
- τ²-bench: https://github.com/sierra-research/tau2-bench
- MultiAgentBench/MARBLE: https://github.com/MultiagentBench/MARBLE
- BFCL: https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
- GAIA official page: https://ai.meta.com/research/publications/gaia-a-benchmark-for-general-ai-assistants
