# Multi-Agent Architecture Experiment Report (`live-s139-profile=bare`)

| Dataset | Architecture | Profile | Cases | pass@1 | pass^k | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | p50 ms | p95 ms | max ms | Tokens | MAST Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :--- |
| `stateful_api` | `hub_spoke_l4` | `bare` | 2 | 0.83 | 0.50 | 0.92 | 0.00 | 1.00 | 1.00 | 0.83 | 86959 | 243150 | 243150 | 67474 | FM-3.1:1 |

## Cost-Accuracy Pareto Frontier
- **`stateful_api`**: `stateful_api:hub_spoke_l4` (acc=0.50, tok=67474)