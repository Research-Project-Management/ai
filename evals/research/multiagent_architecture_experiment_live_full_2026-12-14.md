# Multi-Agent Architecture Experiment Report (`live-s42-profile=bare`)

| Dataset | Architecture | Profile | Cases | pass@1 | pass^k | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | Tokens | MAST Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `stateful_api` | `single_flat` | `bare` | 6 | 0.67 | 0.50 | 0.69 | 0.00 | 0.50 | 1.00 | 0.67 | 105678 | FM-2.2:3, FM-3.1:6 |
| `stateful_api` | `sequential_chain` | `bare` | 6 | 0.39 | 0.17 | 0.59 | 0.00 | 0.00 | 1.00 | 0.39 | 138027 | FM-1.3:1, FM-2.2:6, FM-3.1:11 |
| `stateful_api` | `hub_spoke_l4` | `bare` | 6 | 0.56 | 0.50 | 0.66 | 0.00 | 0.17 | 1.00 | 0.56 | 141265 | FM-2.2:5, FM-3.1:8 |
| `scientific_qa` | `single_flat` | `bare` | 6 | 0.61 | 0.50 | 0.61 | 0.00 | 1.00 | 0.78 | 0.50 | 31184 | FM-3.2:7 |
| `scientific_qa` | `sequential_chain` | `bare` | 6 | 0.61 | 0.50 | 0.61 | 0.00 | 1.00 | 0.67 | 0.42 | 32031 | FM-3.1:6, FM-3.2:7 |
| `scientific_qa` | `hub_spoke_l4` | `bare` | 6 | 0.94 | 0.83 | 0.94 | 0.00 | 1.00 | 0.67 | 0.92 | 51256 | FM-3.2:1 |

## Cost-Accuracy Pareto Frontier
- **`stateful_api`**: `stateful_api:single_flat` (acc=0.50, tok=105678)
- **`scientific_qa`**: `scientific_qa:single_flat` (acc=0.50, tok=31184), `scientific_qa:hub_spoke_l4` (acc=0.83, tok=51256)