# Multi-Agent Architecture Experiment Report (`live-s42-profile=bare`)

| Dataset | Architecture | Profile | Cases | pass@1 | pass@1 CI95 | pass^k | pass^k CI95 | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | p50 ms | p95 ms | max ms | Tokens | USD/success | MAST Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :--- |
| `stateful_api` | `hub_spoke_l4` | `bare` | 2 | 0.00 | (0.0, 0.0) | 0.00 | (0.0, 0.0) | 0.00 | 0.00 | 1.00 | 0.00 | 1.00 | 628 | 68864 | 68864 | 0 | n/a | 0 |
| `scientific_qa` | `hub_spoke_l4` | `bare` | 2 | 0.00 | (0.0, 0.0) | 0.00 | (0.0, 0.0) | 0.00 | 0.00 | 1.00 | 0.00 | 1.00 | 328 | 499 | 499 | 0 | n/a | 0 |

## Cost-Accuracy Pareto Frontier
- **`stateful_api`**: `stateful_api:hub_spoke_l4` (acc=0.00, tok=0)
- **`scientific_qa`**: `scientific_qa:hub_spoke_l4` (acc=0.00, tok=0)