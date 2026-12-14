# Multi-Agent Architecture Experiment Report (`live-s42-profile=bare`)

| Dataset | Architecture | Profile | Cases | pass@1 | pass^k | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | p50 ms | p95 ms | max ms | Tokens | MAST Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :--- |
| `stateful_api` | `hub_spoke_l4` | `bare` | 3 | 0.93 | 0.82 | 0.96 | 0.00 | 1.00 | 0.97 | 0.97 | 39239 | 56302 | 61353 | 247943 | FM-2.3:1, FM-3.1:1 |

## Cost-Accuracy Pareto Frontier
- **`stateful_api`**: `stateful_api:hub_spoke_l4` (acc=0.82, tok=247943)