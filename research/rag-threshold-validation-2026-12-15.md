# RAG threshold validation — 2026-12-15

## Scope

This run answers one narrow question: can the current set-level evidence
sufficiency score be converted into a stable release/abstain threshold?
It does **not** calibrate answer correctness or citation entailment; those are
separate events and require answer-level reviewed labels.

The benchmark reference is QASPER, whose questions are answered from full
scientific papers with annotated supporting evidence and an unanswerable
category. The official task uses evidence-level evaluation rather than treating
a single retrieval score as answer confidence:

- [QASPER paper](https://aclanthology.org/2021.naacl-main.365/)
- [QASPER evaluation paper PDF](https://aclanthology.org/2021.naacl-main.365.pdf)
- [SciFact paper](https://aclanthology.org/2020.emnlp-main.609/)
- [Guo et al. calibration study](https://proceedings.mlr.press/v70/guo17a.html)
- [Selective classification / risk-coverage](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)

## Protocol executed

Input: `evals/rag/results/qasper-jina-remote-calibration-50p100q.json`.
The report contains 100 scored QASPER queries and gold paragraph evidence.

For each of 20 deterministic split seeds:

1. hold out 20% of queries;
2. fit the logistic sufficiency calibrator only on the remaining 80%;
3. select the F1 threshold on inner five-fold out-of-fold predictions;
4. fit on the complete training portion;
5. evaluate once on the untouched holdout;
6. bootstrap the holdout metrics 1,000 times for a 95% interval.

Implementation: `evals/rag/validate_sufficiency_threshold.py`.
Artifact: `evals/rag/results/qasper-sufficiency-threshold-repeated-holdout.json`.

## Results

| Quantity | Result |
|---|---:|
| scored queries | 100 |
| repeated holdouts | 20 |
| holdout fraction | 20% |
| selected threshold min | 0.022534 |
| selected threshold median | 0.238290 |
| selected threshold max | 0.489381 |
| mean holdout precision | 0.475702 |
| mean holdout recall | 0.943312 |
| mean holdout F1 | 0.622550 |
| mean false-accept rate | 0.919817 |
| mean coverage | 0.935000 |

The raw top-score sweep is also weak: its best F1 point is the minimum score
(`0.016393`), with precision `0.47`, recall `1.0`, and raw-score ECE `0.42131`.
That means the current score is not a calibrated probability and does not
provide a safe operating point for release/abstain.

## Decision

No numeric threshold is promoted. The result is a measured failure of the
current sufficiency score, not a missing constant:

- `0.45/0.18` were arbitrary historical CRAG bands and remain deleted.
- `0.313149` was an in-sample OOF best-F1 diagnostic and is not validated.
- repeated holdout shows threshold instability and an unacceptable false-accept
  rate for scientific answering.
- runtime continues to use semantic adjudication plus faithfulness and
  claim/evidence support, with fail-closed behavior when verification fails.

The next threshold can only be selected after improving the score/event itself
and adding answer-level reviewed `RELEASE`/`ABSTAIN` labels. The operating point
must then be selected from a documented risk-coverage target and verified on a
paper-disjoint holdout; QASPER retrieval labels alone cannot certify final
answer release quality.
