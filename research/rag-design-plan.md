# Flux RAG design plan

Status: design only; implementation not authorized. Date: 2026-12-12.

Audit follow-up: [implemented Library flow](rag-library-flow-audit.md), [two actual Library PDFs](rag-two-pdf-audit.md) and [source/evidence contract specification](rag-evidence-contracts.md). Same-page extraction and default chunking were executed; contract semantics now incorporate observed failures. No application code changed. Source-integrity reconciliation and runtime answer evaluation remain open.

## Agreed scope

One RAG specialist in Flux's multi-agent system supports both single-paper QA and multi-paper comparison. Text, tables, figures, and equations are in scope. Partial answers are allowed: return supported findings and explicitly identify missing evidence. A partial answer must never imply that all requested papers or facets were covered.

Mission: answer a scoped scientific question using inspectable evidence from authorized documents, reporting what the evidence supports and what remains unresolved.

Out of scope for this slice: autonomous external literature discovery, project mutations, experiment execution, internal multi-agent coordination, and claiming exhaustive literature coverage.

## Evidence behind the design

- [QASPER, NAACL 2021](https://aclanthology.org/2021.naacl-main.365/): questions on full scientific papers with supporting evidence; use its task and labeling approach for single-paper QA. It does not validate multi-paper comparison for Flux.
- [PaperQA official source](https://github.com/future-house/paper-qa): separates retrieval, query-conditioned evidence preparation and cited synthesis. See [source-level survey](paperqa-evidence-survey.md) for observed behavior and limitations. Do not copy its autonomous search scope or treat relevance scores as scientific confidence.
- [ALCE, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.398/) and [evaluation code](https://github.com/princeton-nlp/ALCE/blob/main/eval.py): evaluate citation support and completeness separately from answer quality. Its general-domain results are not Flux acceptance thresholds.

The following contracts, ownership and layout are Flux design proposals, not prescribed standards. Upstream main links are mutable; pin revisions before implementation experiments.

## Reference tasks

| Task | Example | Required outcome |
| --- | --- | --- |
| Single paper | Which dataset and split produced the reported score? | Dataset, split, metric, score and located evidence; identify missing details |
| Table QA | Which row performs best under the stated setting? | Relevant cells plus headers, units, footnotes and comparison direction |
| Figure QA | What trend does Figure 3 show? | Figure/panel locator, axes, legend, conditions; distinguish qualitative trend from exact measurement |
| Equation QA | What does this term mean and under what assumptions? | Equation, symbol definitions and surrounding assumptions; mark any derived explanation |
| Multi-paper comparison | Are A and B evaluated consistently? | Evidence for each paper and each requested facet, including dataset, protocol, metric and limitations |
| Partial evidence | Paper B lacks the requested ablation | Answer supported facets from A/B, name missing facets and avoid concluding equivalence or contradiction |

Different results under different experimental conditions are not automatically contradictory. A quoted third-party result inside a paper must be distinguished from that paper's own result.

## One request, end to end

1. Entry boundary receives question, task kind, authorized source scope, source snapshot and execution limits. Resolve access through platform-owned authorization; source IDs alone are not authorization.
2. `prepare` identifies requested facets. Comparison tasks create a paper-by-facet coverage requirement; ordinary QA need not create an exhaustive matrix.
3. `retrieve` obtains scoped candidate evidence. Fetch neighboring context or source assets when the answer depends on a table, figure or equation. Preserve original locators throughout.
4. `grade` checks relevance, facet coverage, source readability and comparability. It may request focused retrieval of a missing facet. Evidence preparation retains originals alongside any derived summaries.
5. `answer` drafts only supported findings, with explicit gaps and claim-to-evidence links. Distinguish reported findings, cross-source synthesis and derived calculations.
6. `verify` checks source resolution, scope, version, locator validity, citation support and numeric/qualification consistency. A failed check must influence the returned answer outcome.
7. Entry boundary returns a stable result with supported findings, evidence references, gaps and usage. Operational completion is distinct from answer completeness.

Proposed routing:

```text
prepare -> retrieve -> grade -> answer -> verify -> result
              ^          |                  |
              +-- gaps --+                  +-- repairable draft -> answer
```

The graph remains bounded. Initial experimental limits: two retrieval rounds, one answer repair, plus caller deadline/token budget. These are trial settings, not proven production defaults. Stop retrieval on no new evidence. Exhausted budget can produce a partial answer, but does not justify unsupported claims. Cancellation and infrastructure failure remain operational outcomes rather than scientific insufficiency.

Verification failure handling: repair a supported but misworded claim once; remove an unsupported claim and report the gap; return insufficient evidence when no supported answer remains. Retrieval failure during a repair is not an unbounded route back to search.

## Data contracts to design before code

| Record | Required meaning |
| --- | --- |
| Task | Question, QA/comparison intent, requested facets, authorized source references, source snapshot, limits |
| Evidence | Stable ID, document ID/version, modality, page/section/region or block locator, original content/asset reference, extraction quality and transformation provenance |
| Claim | Statement, claim kind, evidence IDs, relevant facet, support verdict and limitations |
| Coverage | Expected paper/facet pairs, observed evidence, missing/unreadable/not-comparable reasons |
| Result | Answer, claims, evidence references, coverage gaps, answer outcome, operational outcome, usage and trace reference |

Proposed answer outcomes: complete, partial, insufficient. Conflicts and non-comparability are findings attached to claims/facets, not exclusive whole-answer statuses. Support verdicts: supported, unsupported, uncertain, contradicted. Relevance score, extraction quality and support verdict must remain separate; no uncalibrated global confidence percentage.

Use the existing AgentResult envelope. Design a typed, versioned RAG evidence payload first, then decide whether the shared envelope needs extension. Keep scientific claim/evidence internals owned by RAG. Do not expose private model reasoning: retain source references, decisions, checks and usage instead.

## Multimodal evidence requirements

| Modality | Preserve | Validate / failure behavior |
| --- | --- | --- |
| Text | Exact span, page/section, qualifications | Citation supports the actual claim, not merely the topic |
| Table | Cells, row/column paths, units, caption, footnotes, page/region | Wrong headers or missing footnotes make affected numeric claims uncertain |
| Figure | Original asset/panel, caption, axes/legend and surrounding text | Do not infer exact values from a low-resolution plot; return qualitative findings or missing precision |
| Equation | Source rendering, extracted expression, numbering, symbol definitions and assumptions | Check extraction ambiguity; label derivations separately from author statements |

Parsing, retrieval and verification are separate failure points. Caption-only retrieval may be useful but cannot establish visual details absent from the caption. Derived summaries/OCR never replace original assets in the audit path. A modality is not declared supported merely because its parser emits text.

## Ownership and provisional code placement

- Library/backend owns canonical document identity, verified bibliographic metadata, access decisions and file versions. Confirm available contracts rather than rebuilding these in RAG.
- Ingestion owns conversion into searchable, located evidence blocks and index version readiness. The inspected Library path uses `PdfProvider` with unpdf and metadata/layout extraction; AI uses a separate Python PDF parser. Compare actual outputs before choosing one canonical artifact; product references to mextract are not proof of the deployed extraction path.
- RAG retrieval owns scoped candidate search and context selection. RAG evidence owns evidence assembly, coverage/comparability and claim support operations.
- Workflow owns sequencing, state and bounded decisions; it calls capabilities.
- Cache owns response reuse, keyed by relevant scope/version/config; authorization must remain valid on a hit. Partial-result caching requires an explicit policy.
- Composition/shared owns injected clients and shared execution primitives. Orchestrator owns delegation and cross-agent follow-up. Future harness consumes public outcomes, evidence and trace events.
- Evaluation remains under repository `evals/`; operational telemetry integrates with existing platform facilities.

Provisional shape, to finalize after data-flow audit:

```text
rag/
  manifest.py
  entrypoint.py
  module.py
  cache/
  capabilities/
    ingestion/
    retrieval/
    evidence/
  workflow/
    graph.py
    state.py
    contracts.py
    prompts.py
    nodes/
    policies/
```

Do not create ten subsystems or extra agent runtime. An evidence capability is justified by the cross-step evidence records and operations; individual files follow confirmed responsibilities, not a predefined file count. Existing grader/verifier logic must be relocated or reused, not duplicated.

## Current gaps confirmed by code inspection

- `workflow/nodes/verify.py` can attach up to three references when no inline citation resolves; this does not establish claim support.
- `workflow/graph.py` always terminates after verify; `entrypoint.py` can emit status ok with verified false. Define separate operational and answer outcomes.
- `workflow/state.py` contains passages/citations but no explicit claim-to-original-evidence mapping.
- Multimodal extraction fidelity, source-version consistency, authorization propagation and numeric comparison behavior still require targeted audits. Do not infer their completeness from directory names or existing tests.

## Delivery plan and review gates

The two-PDF diagnostic is complete. Its implementation order is now concrete:

1. **Source integrity and snapshot binding first:** resolve Library attachment/revision/blob at the backend boundary; investigate the observed Faster R-CNN hash mismatch and raw-staging lineage before certifying its index. Trace the fast-finalize path and promotion worker. Do not auto-repair hashes. Enforce that `READY + checksumVerified` means the stored digest matches downloaded bytes and the canonical key. Distinguish record version, binary identity, extraction artifact and index generation; do not rely on empty attachment/revision `fileHash` fields.
2. **Artifact/locator boundary:** define snapshot and evidence wire records in existing shared contract ownership; add producer mapping from Library extraction and AI ingestion. Reuse original bytes/pages; include original image regions and per-region quality. Neither current plain-text extraction is adequate as the sole multimodal representation. Trace why the two samples have `pdf_fulltext` records but no `AttachmentStructure` rows before deciding whether this is a backfill, feature rollout, or failed completion state.
3. **Extraction recovery experiment:** compare bounded OCR/font recovery for Vietnamese corruption, cell/header reconstruction for merged tables, and original-region processing for figures/equations. Use the exact inspected pages as acceptance fixtures. Select recovery dependencies from measured fidelity/cost, not directory preferences.
4. **RAG evidence decisions:** extend existing grade/coverage operations with scientific facets, comparability and explicit missing reasons; return typed claim/evidence records. Implement bounded answer repair and partial outcomes without adding an internal multi-agent system.
5. **Synthesis and presentation:** preserve evidence IDs when deduplicating citations; reverify changed claims; map snapshot/physical page/printed label/region through SSE to authorized reader resolution. Two same-page regions remain distinct.
6. **Baseline and acceptance:** run the five actual-document cases in the audit, then add a comparable pair and access/version/cache failure cases. Freeze source/config/evaluator snapshots before evaluating the later harness.

Planned change surfaces: backend Library extraction + AI access source mapping; AI shared source/citation wire contracts; RAG ingestion/retrieval/evidence/workflow; orchestrator synthesis/provenance; API stream; frontend citation/reader resolution. Each increment must include producer/consumer mapping and cleanup together, without compatibility facades. Exact schema migration, recovery-engine choice and file-level diff await the respective experiments; do not label those choices finalized.

Audit-derived stop conditions: unresolved binary identity blocks certification for that source; a READY status without populated immutable artifact lineage is operationally complete but evidence-incomplete; degraded modality does not justify unsupported claims; supported facets from other valid evidence may still produce a partial answer. The two current papers are a non-comparable pair, not a positive cross-paper accuracy benchmark.

1. **Task fixtures and ownership audit.** Assemble representative single-paper and comparison cases across all four modalities, including incomplete inputs. Trace one task from Library asset through parser/index to final citation. Deliver gap map and existing/new contract inventory.
2. **Contract and failure design.** Draft records above, examples for complete/partial/insufficient outcomes, comparison matrix, and transition table. Review policy for unsupported claims, modality failures and budgets before implementation.
3. **Baseline and evaluation design.** Run current behavior on a frozen source snapshot with human-reviewed answers, evidence and gaps. Separate parser errors, retrieval misses, interpretation failures and citation failures. Use supplied correct evidence as an oracle diagnostic to isolate retrieval from generation.
4. **Implementation specification.** Produce a concrete file/dependency diff plan, migration of old evidence/citation handling, cache invalidation consequences and rollback approach. Pin external revisions/models/configurations for comparisons. User review before code.
5. **Later implementation, only after authorization.** Establish evidence provenance first; then coverage and partial answers; then verification and bounded repair; then full multimodal comparisons. Each increment must preserve already supported cases.
6. **Release assessment.** Compare baseline, evidence preparation, support verification and combined variants under equal corpus/budget conditions. Measure benefit, latency and cost before rollout.

## Acceptance evidence

Measure by task and modality: extraction fidelity (headers/units/symbols), evidence recall, paper/facet coverage, answer correctness, citation support/completeness, unsupported-claim rate, partial-answer usefulness, correct reporting of gaps, p95 latency and cost. Include human review to calibrate automated judges.

Deterministic release checks: emitted evidence references resolve to an authorized source/version; locators exist; missing facets are not silently presented as complete; execution respects configured bounds. Semantic accuracy thresholds and latency/cost SLOs must be agreed from baseline and usage requirements, not invented from a paper's scores.

For the future harness paper: freeze this agent baseline, source snapshots and evaluator versions; retain public evidence/decision traces and measure harness interventions separately. Improvement caused by a new RAG retriever must not be attributed to the harness.

## Remaining decisions

The source audit additionally requires immutable extraction lineage, distinct in-memory versus persisted index readiness, and evidence-level citation identity through synthesis. Existing Library structure JSON already has figure/table/formula fields; inspect their populated values and fidelity before replacing or duplicating them. Source revision, binary hash, extraction version and index generation must remain distinct. See the contract specification for field semantics, locator coordinates, support decisions and legacy migration constraints.

Scope is confirmed; the remaining issues are implementation inputs: real sample PDFs and comparison tasks, available canonical extraction/metadata contracts, acceptable response time/cost, languages, concurrent request load, retention/location of evidence artifacts and reviewed quality thresholds. Audit existing product/code data first. Approximately 1000 users is not a concurrency or throughput target by itself.

No application code is changed by this plan. Completion of planning does not establish production readiness.
