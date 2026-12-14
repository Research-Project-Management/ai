# Experiment agent

The experiment agent owns scientific experiment tracking, run analysis,
statistical evaluation, and reproducibility artifacts.

| Package | Responsibility |
|---|---|
| `manifest.py` | Stable identity and capability metadata |
| `module.py` | Dependency composition for the experiment slice |
| `entrypoint.py` | Root-state adapter and result enrichment |
| `workflow/` | Internal experiment graph and state transitions |
| `capabilities/application/` | Experiment use cases and tool registry |
| `adapters/` | External experiment gateway adapters |
| `domain/` | Experiment domain ports and models |
