# Delegation contracts live in shared contracts and reuse Execution Topology

`DelegationPlan` and `DelegationTask` were orchestrator-owned and used a private topology vocabulary (`tree`, `review_loop`) that diverged from `ExecutionTopology`, so LLM-emitted values failed validation downstream. They now live in `shared/contracts/routing/delegation.py` and use `ExecutionTopology` as the single vocabulary. The architecture invariant test forbids `orchestrator/contracts.py`, so new cross-package contracts must go in `shared/contracts/`, not back into the orchestrator.
