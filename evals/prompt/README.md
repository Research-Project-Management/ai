# Flux prompt evaluation

This suite evaluates the direct prompt contract separately from model capability
benchmarks. Public benchmarks are useful references, but the Flux release decision
is based on the reviewed private-style cases in `cases.jsonl`.

## Offline contract gate

```powershell
.\.venv\Scripts\python.exe scripts/check_prompt_release.py
```

The gate renders the current `orchestrator.direct` prompt with each runtime context
and checks identity, capability scope, authority, grounding, injection, and regression
fragments. It does not call a model.

## Live smoke

The live smoke suite reads `.env` through `Settings()` and runs only non-mutating
direct cases against `/chat/sync`:

```powershell
.\.venv\Scripts\python.exe evals/prompt/live_runner.py
```

It never prints keys and never uses the Library mutation tools. Live output should be
stored as protected CI artifacts, not committed as a golden dataset.

## Public benchmark mapping

- IFEval: instruction and output-format diagnostics.
- PromptBench: prompt-variation and adversarial robustness experiments.
- AgentDojo: indirect prompt injection in untrusted documents/tool results.
- QASPER: full-paper evidence grounding.
- ALCE: citation correctness and completeness.
- τ-bench: stateful tool-policy interaction.
- GAIA: broad assistant capability smoke tests.
