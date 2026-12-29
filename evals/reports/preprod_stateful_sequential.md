# Multi-Agent Architecture Experiment Report (`offline-s42-profile=bare`)

| Dataset | Architecture | Profile | Cases | pass@1 | pass@1 CI95 | pass^k | pass^k CI95 | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | p50 ms | p95 ms | max ms | Tokens | USD/success | MAST Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :--- |
| `stateful_api` | `sequential_chain` | `bare` | 1 | 1.00 | (1.0, 1.0) | 1.00 | (1.0, 1.0) | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 128 | 128 | 128 | 7220 | n/a | 0 |

## Cost-Accuracy Pareto Frontier
- **`stateful_api`**: `stateful_api:sequential_chain` (acc=1.00, tok=7220)