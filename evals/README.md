# Evaluation & Ablation Suites (`evals/`)

Reproducible evaluation harnesses for the multi-agent orchestrator, governance capabilities, and long-horizon workspace memory.

---

## 1. Leave-One-Out Multi-Agent Harness Ablation (`evals.ablation`)

Evaluates all 7 `HarnessProfile` presets (`bare`, `without_blackboard`, `without_provenance`, `without_airgap`, `without_governor`, `without_verifier`, and `full`) across outcome metrics (`pass@1`, `pass^k`, latency, token usage, failure modes, Pareto frontier) and white-box `HarnessTelemetry` counters:

```bash
# Fast 5-scenario orthogonal capability isolation check
python -m evals.ablation

# 24-scenario multi-stratum suite (10 single-capability, 8 compound multi-failure, 6 negative controls)
python -m evals.ablation --suite extended

# Seeded stochastic fault-drift evaluation (diverging single-trial pass@1 vs multi-trial pass^k)
python -m evals.ablation --suite extended --stochastic --trials 5 -k 3 --seed 42

# Live LLM end-to-end HTTP /chat/sync ablation across all 7 profiles (requires configured .env LLM)
python -m evals.ablation --live --trials 3 -k 3
```

---

## 2. Offline Regression Benchmark (`evals.regression`)

Runs deterministic end-to-end checks covering routing, citation provenance sanitization, rolling context compaction, tool repeat/spill guards, plan-mode KV-cache prefix stability, sub-agent clarification blocking, and workspace MCP secret scrubbing:

```bash
python -m evals.regression.runner
```

---

## 3. Holdout HTTP Benchmark (`evals.live`)

Executes holdout tasks through FastAPI `/chat/sync` under any selected `--harness-profile`:

```bash
python -m evals.live.runner --harness-profile full
python -m evals.live.runner --live --harness-profile without_provenance --trials 3 -k 3
```

---

## 4. Live Long-Horizon Memory Benchmark (`evals/longmemeval`)

Runs the 12-month longitudinal workspace benchmark across the 5 LongMemEval axes (`IE`, `MSR`, `TR`, `KU`, `ABS`) against a running `ai/` service instance:

```bash
PYTHONPATH=src python evals/longmemeval/runner.py --base-url http://127.0.0.1:18420

# Stress test with 60 distractor notes alongside the golden corpus:
PYTHONPATH=src python evals/longmemeval/runner.py --base-url http://127.0.0.1:18420 --noise-docs 60
```
