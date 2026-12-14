# Multi-Agent Architecture Experiment Report (`live-s42-profile=bare`)

| Dataset | Architecture | Profile | Cases | pass@1 | pass^k | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | Tokens | MAST Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `stateful_api` | `single_flat` | `bare` | 2 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 11626 | 0 |
| `stateful_api` | `sequential_chain` | `bare` | 2 | 0.00 | 0.00 | 0.25 | 0.00 | 1.00 | 1.00 | 0.00 | 16882 | FM-3.1:2 |
| `stateful_api` | `hub_spoke_l4` | `bare` | 2 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 24548 | 0 |
| `scientific_qa` | `single_flat` | `bare` | 2 | 0.50 | 0.50 | 0.50 | 0.00 | 1.00 | 1.00 | 0.50 | 5532 | FM-3.2:1 |
| `scientific_qa` | `sequential_chain` | `bare` | 2 | 0.50 | 0.50 | 0.50 | 0.00 | 1.00 | 1.00 | 0.50 | 3640 | FM-3.1:1, FM-3.2:1 |
| `scientific_qa` | `hub_spoke_l4` | `bare` | 2 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 6844 | 0 |

## Cost-Accuracy Pareto Frontier
- **`stateful_api`**: `stateful_api:single_flat` (acc=1.00, tok=11626)
- **`scientific_qa`**: `scientific_qa:sequential_chain` (acc=0.50, tok=3640), `scientific_qa:hub_spoke_l4` (acc=1.00, tok=6844)