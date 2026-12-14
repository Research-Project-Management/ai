# Multi-Agent Architecture Experiment Report (`offline-s42-profile=bare`)

| Dataset | Architecture | Profile | Cases | pass@1 | pass^k | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | Tokens | MAST Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `stateful_api` | `single_flat` | `bare` | 6 | 0.28 | 0.17 | 0.42 | 0.22 | 0.00 | 1.00 | 0.28 | 20610 | FM-1.1:4, FM-2.2:6, FM-3.1:13 |
| `stateful_api` | `sequential_chain` | `bare` | 6 | 0.83 | 0.83 | 0.96 | 0.00 | 1.00 | 1.00 | 0.83 | 35613 | FM-3.1:3 |
| `stateful_api` | `hub_spoke_l4` | `bare` | 6 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 35313 | 0 |
| `scientific_qa` | `single_flat` | `bare` | 6 | 0.39 | 0.17 | 0.39 | 0.00 | 1.00 | 0.83 | 0.27 | 8856 | FM-3.2:11 |
| `scientific_qa` | `sequential_chain` | `bare` | 6 | 0.67 | 0.67 | 0.67 | 0.00 | 1.00 | 0.67 | 0.50 | 8262 | FM-3.1:6, FM-3.2:6 |
| `scientific_qa` | `hub_spoke_l4` | `bare` | 6 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.67 | 1.00 | 12030 | 0 |

## Cost-Accuracy Pareto Frontier
- **`stateful_api`**: `stateful_api:single_flat` (acc=0.17, tok=20610), `stateful_api:hub_spoke_l4` (acc=1.00, tok=35313)
- **`scientific_qa`**: `scientific_qa:sequential_chain` (acc=0.67, tok=8262), `scientific_qa:hub_spoke_l4` (acc=1.00, tok=12030)