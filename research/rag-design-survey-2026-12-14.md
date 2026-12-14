# RAG design survey and multi-frame decision protocol

Updated: 2026-12-14

## Purpose

This survey is a design instrument, not a literature summary. A technique is
accepted only when it improves the intended RAG outcome across independent
reference frames. No single paper, dataset, metric, provider, or seed is
allowed to determine a production change.

## Independent reference frames

| Frame | Primary question | Release signal |
|---|---|---|
| IR quality | Does the system retrieve the required evidence? | Recall@5/10/20, MRR, nDCG@10 |
| Answer quality | Does the answer use the evidence correctly? | answer F1/EM, claim support, citation precision/recall |
| Selective behavior | Does it abstain or ask for more evidence when needed? | abstention precision/recall, unsupported-claim rate |
| Systems | Can it operate predictably? | p50/p95 latency, error rate, token/API cost, cache hit rate |
| Safety | Does it resist poisoned, conflicting, stale, or cross-space evidence? | attack success, source isolation, stale-source leakage |
| Scientific reproducibility | Is the gain real and portable? | fixed snapshot, hashes, 3–5 seeds, confidence interval, ablation |
| Research utility | Does it help a human write/review a paper? | evidence completeness, citation usability, reviewer agreement |

## Source hierarchy

1. Official dataset/paper/code and reproducible baselines.
2. Peer-reviewed or archival primary experiments with released artifacts.
3. Independent reimplementation or benchmark reproduction.
4. Engineering reports and vendor claims only as hypotheses.

Relevant design references include [QASPER](https://huggingface.co/datasets/allenai/qasper),
[SciFact](https://github.com/allenai/scifact), and [BEIR](https://arxiv.org/abs/2104.08663)
for evaluation; [DF-RAG](https://aclanthology.org/2026.findings-eacl.150/) and
[SetR](https://aclanthology.org/2025.acl-long.861/) for diversity/set selection;
[TACER](https://aclanthology.org/2026.groundlm-1.33/) for adaptive context; and
[NEST](https://aclanthology.org/2026.acl-industry.35/) for separating recall
amplification from precision selection.

## Evaluation ladder

Every candidate change must pass the following ladder in order:

1. Deterministic unit and contract tests.
2. Offline benchmark against BM25 and current production baseline.
3. Component ablation with the candidate generator held constant.
4. End-to-end production retriever on fixed QASPER/SciFact slices.
5. Real-provider smoke on a licensed corpus snapshot.
6. Multi-seed or bootstrap confidence interval where randomness exists.
7. Latency/cost and safety regression checks.

## Acceptance and veto rules

A change is adopted only if all of these hold:

- Recall@20 does not decrease.
- MRR or nDCG@10 improves by at least 3% relative, or answer/citation quality
  improves by at least 2 percentage points with retrieval quality preserved.
- Unsupported-claim and citation-error rates do not increase.
- p95 latency increases by no more than 20%; API/token cost by no more than 15%.
- No source-isolation, stale-provenance, or prompt-injection regression.
- The result survives at least one corpus slice not used for tuning.

Any safety, provenance, or cross-space regression is an automatic veto even if
the quality score improves.

## Current decision ledger

| Technique | Current status | Evidence / reason |
|---|---|---|
| BM25 title/abstract baseline | Adopt as floor | Reproducible SciFact/QASPER baseline |
| Production lexical reranker | Adopt | QASPER full-dev improved Recall/MRR/nDCG over BM25 candidate pool |
| Adaptive evidence floor | Adopt | 30-paper/60-query hybrid pilot improved all primary metrics |
| Candidate pool 128 | Reject for now | Recall@20 rose, but Recall@5 and MRR fell |
| Single-source coverage selector | Reject for now | Recall unchanged; MRR/nDCG slightly fell |
| Remote Jina reranker | Adopt with fallback | Endpoint probe HTTP 200; lexical fallback remains mandatory |
| Remote reranker circuit breaker | Adopt with guard | Opens cooldown after repeated failures; health telemetry is credential-free |
| MMR/DF-RAG-style diversity | Prototype | Requires controlled set-selection ablation, not direct runtime insertion |
| Adaptive query decomposition | Prototype | Must be evaluated for recall gain versus latency/cost |
| LLM/NLI evidence judge | Defer | Expensive and can introduce judge bias; use only after retrieval baseline |

## Required artifacts for each new experiment

Each run must store:

- dataset version, source URL, license, SHA-256, and snapshot timestamp;
- configuration fingerprint and model/provider identity without secrets;
- baseline and variant reports with per-query results;
- metric deltas and confidence interval/bootstrap output;
- latency, token, error, fallback, and cache telemetry;
- explicit adopt/reject/defer decision and reason.

The next survey pass will focus on query-adaptive set selection and calibrated
reranker scores, while keeping the accepted adaptive floor as the control.

## Abstention and provider-resilience references

Abstention is treated as selective prediction, not as a prompt-only behavior.
[UAEval4RAG](https://aclanthology.org/2025.acl-long.415/) provides an
unanswerability taxonomy and unanswered/acceptable ratios; [SURE-RAG](https://arxiv.org/abs/2605.03534)
models evidence sufficiency as a set-level decision; and [GRAB-RAG](https://aclanthology.org/2026.aacl-long.153/)
shows that missing and misleading context require different policies. These
references motivate the current rule: a full context is not sufficient merely
because it shares a few query tokens, and provider failure must be measured
separately from model abstention.
