# Multi-Agent Architecture Experiment Report (`live-s42-profile=bare`)

| Dataset | Architecture | Profile | Cases | pass@1 | pass^k | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | Tokens | MAST Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `stateful_api` | `hub_spoke_l4` | `bare` | 6 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 137728 | 0 |
| `scientific_qa` | `hub_spoke_l4` | `bare` | 6 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.67 | 1.00 | 38413 | 0 |

## Cost-Accuracy Pareto Frontier
- **`stateful_api`**: `stateful_api:hub_spoke_l4` (acc=1.00, tok=137728)
- **`scientific_qa`**: `scientific_qa:hub_spoke_l4` (acc=1.00, tok=38413)