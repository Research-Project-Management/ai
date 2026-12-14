# Multi-Agent Architecture Experiment Report (`live-s42-profile=bare`)

| Dataset | Architecture | Profile | Cases | pass@1 | pass^k | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | p50 ms | p95 ms | max ms | Tokens | MAST Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :--- |
| `stateful_api` | `hub_spoke_l4` | `bare` | 6 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 32525 | 57305 | 57305 | 137660 | 0 |
| `scientific_qa` | `hub_spoke_l4` | `bare` | 6 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.67 | 1.00 | 15673 | 103484 | 103484 | 42821 | 0 |

## Cost-Accuracy Pareto Frontier
- **`stateful_api`**: `stateful_api:hub_spoke_l4` (acc=1.00, tok=137660)
- **`scientific_qa`**: `scientific_qa:hub_spoke_l4` (acc=1.00, tok=42821)