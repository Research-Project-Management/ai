# Multi-Agent Architecture Experiment Report (`offline-s42-profile=bare`)

| Dataset | Architecture | Profile | Cases | pass@1 | pass@1 CI95 | pass^k | pass^k CI95 | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | p50 ms | p95 ms | max ms | Tokens | USD/success | MAST Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :--- |
| `stateful_api` | `single_flat` | `bare` | 3 | 0.00 | (0.0, 0.0) | 0.00 | (0.0, 0.0) | 0.28 | 0.00 | 0.00 | 1.00 | 0.00 | 45 | 60 | 60 | 4080 | n/a | FM-2.2:1, FM-3.1:3 |

## Cost-Accuracy Pareto Frontier
- **`stateful_api`**: `stateful_api:single_flat` (acc=0.00, tok=4080)