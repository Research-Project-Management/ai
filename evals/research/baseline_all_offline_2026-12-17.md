# Multi-Agent Architecture Experiment Report (`offline-s42-profile=bare`)

| Dataset | Architecture | Profile | Cases | pass@1 | pass@1 CI95 | pass^k | pass^k CI95 | Milestone | Collateral | ClarifyAcc | Coverage | SelectivePrec | p50 ms | p95 ms | max ms | Tokens | USD/success | MAST Failures |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :--- |
| `stateful_api` | `single_flat` | `bare` | 6 | 0.17 | (0.0, 0.4933) | 0.17 | (0.0, 0.4933) | 0.31 | 0.33 | 0.00 | 1.00 | 0.17 | 69 | 169 | 169 | 6870 | n/a | FM-1.1:2, FM-2.2:2, FM-3.1:5 |
| `stateful_api` | `sequential_chain` | `bare` | 6 | 0.83 | (0.5067, 1.0) | 0.83 | (0.5067, 1.0) | 0.96 | 0.00 | 1.00 | 1.00 | 0.83 | 156 | 170 | 170 | 11871 | n/a | FM-3.1:1 |
| `stateful_api` | `hub_spoke_l4` | `bare` | 6 | 1.00 | (1.0, 1.0) | 1.00 | (1.0, 1.0) | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 108 | 140 | 140 | 11771 | n/a | 0 |
| `scientific_qa` | `single_flat` | `bare` | 6 | 0.50 | (0.0617, 0.9383) | 0.50 | (0.0617, 0.9383) | 0.50 | 0.00 | 1.00 | 0.67 | 0.25 | 36 | 40 | 40 | 2952 | n/a | FM-3.2:3 |
| `scientific_qa` | `sequential_chain` | `bare` | 6 | 0.67 | (0.2535, 1.0) | 0.67 | (0.2535, 1.0) | 0.67 | 0.00 | 1.00 | 0.67 | 0.50 | 35 | 39 | 39 | 2754 | n/a | FM-3.1:2, FM-3.2:2 |
| `scientific_qa` | `hub_spoke_l4` | `bare` | 6 | 1.00 | (1.0, 1.0) | 1.00 | (1.0, 1.0) | 1.00 | 0.00 | 1.00 | 0.67 | 1.00 | 43 | 56 | 56 | 4010 | n/a | 0 |

## Cost-Accuracy Pareto Frontier
- **`stateful_api`**: `stateful_api:single_flat` (acc=0.17, tok=6870), `stateful_api:hub_spoke_l4` (acc=1.00, tok=11771)
- **`scientific_qa`**: `scientific_qa:sequential_chain` (acc=0.67, tok=2754), `scientific_qa:hub_spoke_l4` (acc=1.00, tok=4010)