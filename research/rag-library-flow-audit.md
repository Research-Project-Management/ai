# Library → RAG → citation: audit before implementation

Date: 2026-12-12. Scope: read-only code trace against the later [RAG decision policy](rag-decision-policy-design-2026-12-15.md). No application code changed. No real PDF upload/query was executed; this is an implemented-path audit, not an end-to-end runtime pass. The workspace has concurrent changes, so findings describe files read at audit time.

Follow-up: [two-PDF extraction diagnostic](rag-two-pdf-audit.md) subsequently executed actual Library/storage reads, same-page rendering/extraction and local chunking. It supersedes the earlier pending-sample status, but does not establish successful deployed retrieval or final chat citation navigation.

## Concrete scenario

A user attaches a Library PDF to a paper chat and asks which dataset, split and metric support a reported result. Extend the same scenario to two papers, with one missing a requested ablation. Tables, figures and equations must remain inspectable evidence.

## Observed path

```text
Library attachment + CAS file
  ├─ extraction_requested outbox
  │    → Library PdfProvider → attachment pages → Library search
  └─ paper/chat source resolution + access checks
       → attached_sources (item_id / file_id / source_id)
       → RAG entrypoint → lazy indexing if source absent
       → fetch PDF bytes → Python parser → Markdown chunks
       → hot source cache / Qdrant persistence
       → prepare → retrieve → grade → answer → verify
       → AgentOutput → orchestrator synthesis + citation guard
       → API citations → frontend source card / page navigation request
```

There is also optional eager ingestion through `file.uploaded`: it is gated by `FLUX_AI_EAGER_INGEST_ON_UPLOAD == 'true'`. Do not assume this branch runs in the deployed environment.

### Source anchors

Paths below are relative to this document.

| Boundary | Observed implementation | Source |
| --- | --- | --- |
| Attachment | Ownership checks, CAS reference, attachment revision and extraction outbox | [attachments.service.ts](../../backend/src/modules/library/extraction/services/attachments.service.ts) |
| Library extraction | `PdfProvider` uses unpdf and optional metadata extraction; handler dispatches page text to Library search | [pdf.provider.ts](../../backend/src/modules/library/extraction/providers/pdf.provider.ts), [extraction.handler.ts](../../backend/src/modules/library/extraction/services/extraction.handler.ts) |
| Request scope | Paper service builds authoritative attached source; access service resolves scope and documents | [paper.service.ts](../../backend/src/modules/ai/chat/services/paper.service.ts), [access.service.ts](../../backend/src/modules/ai/access/services/access.service.ts) |
| Optional eager index | Upload listener queues or invokes ingestion; service reads file bytes and calls engine ingestion | [knowledge.listener.ts](../../backend/src/modules/ai/knowledge/processors/knowledge.listener.ts), [ingest.service.ts](../../backend/src/modules/ai/knowledge/services/ingest.service.ts) |
| Lazy index | Entry invokes `ensure_indexed`; indexer checks hot/store presence, fetches bytes and parses | [entrypoint.py](../src/ai/agents/rag/entrypoint.py), [lazy_indexer.py](../src/ai/agents/rag/capabilities/ingestion/lazy_indexer.py) |
| Extraction/index | PyMuPDF4LLM Markdown with text fallback; structure-aware chunker; Qdrant dense/sparse payloads | [parsers.py](../src/ai/agents/rag/capabilities/ingestion/parsers.py), [pipeline.py](../src/ai/agents/rag/capabilities/ingestion/pipeline.py), [chunker.py](../src/ai/agents/rag/capabilities/ingestion/chunker.py), [knowledge.py](../src/ai/shared/persistence/knowledge.py) |
| Answer | Bounded grade retry; verification is followed by END | [graph.py](../src/ai/agents/rag/workflow/graph.py), [verify.py](../src/ai/agents/rag/workflow/nodes/verify.py) |
| Citation output | Passage → citation; synthesis remaps indices; provenance gate sanitizes invalid markers | [knowledge_ports.py](../src/ai/shared/contracts/knowledge_ports.py), [synthesis.py](../src/ai/orchestrator/pipeline/synthesizer/synthesis.py), [provenance.py](../src/ai/harness/verification/provenance.py) |
| Presentation | SSE includes citations; card requests navigation by source ID/page | [sse.py](../src/ai/api/stream/sse.py), [InlineCitation.tsx](../../frontend/src/features/ai/ui/parts/InlineCitation.tsx) |

## Findings against the plan

### 1. Library extraction and RAG extraction are separate paths

Library extraction feeds page indexing for Library search. The inspected RAG lazy path fetches the binary and parses it again; it does not consume that page artifact. The inspected eager path also sends the binary. This is duplicated extraction, not by itself proof of a defect: the outputs may serve different purposes. However, no shared extraction snapshot is carried through these paths to final citations.

Decision before code: Library owns canonical identity, version and verified bibliographic metadata. Define one versioned artifact boundary. Compare actual Library outputs with RAG evidence requirements before choosing reuse, enrichment or replacement; do not remove either parser blindly. Product references to mextract must not substitute for the observed `PdfProvider` implementation.

### 2. Evidence structure is lost before final citation

The PDF adapter retains Markdown and page number in `ParsedPage`; it does not retain image assets, figure regions, table-cell coordinates or equation locators from extraction. The chunker already handles Markdown structure and table preservation, so it is inaccurate to say tables have no support. That support is insufficient to establish faithful scientific table/figure/equation QA.

`_parse_and_chunk` returns title, page count and chunks; `_prepare_document` uses request metadata rather than forwarding parsed PDF metadata. This is a provenance gap, not a recommendation to trust embedded PDF metadata over verified Library metadata.

`RankedPassage.to_citation` reduces evidence to source ID, title, URL, page and a formatted snippet. `CitationItem` has no document version, block/region ID, modality, extraction-quality field or claim relationship. A snippet is a display preview, not a lossless evidence record.

Decision: preserve stable evidence IDs and original locators internally; keep the UI citation concise while making it resolve to the full evidence record. Define table headers/units/footnotes, figure/panel assets and equation/symbol context before implementing multimodal retrieval.

### 3. Index presence does not establish the requested document snapshot

Lazy readiness accepts hot-cache/store presence by space and source ID. Qdrant has `ingestion_version` for ingestion replacement and temporal metadata, so versioning is not wholly absent. But the inspected citation projection does not carry that ingestion version, and the attached-source contract does not bind the request to an immutable Library revision/content hash.

With write-behind enabled, lazy indexing can report `indexed` after hot-cache preparation while persistence remains pending. Background persistence failures are logged. This can serve the current request, but should not be interpreted as durable index readiness.

Decision: distinguish searchable-in-this-turn, persisted, and failed states. Specify source snapshot identity and cache invalidation on replacement/deletion. Existing access checks are present; this audit does not establish cross-user leakage or complete revocation correctness.

### 4. Verification failure does not close the RAG decision loop

`verify.py` returns `verified=result.faithful` while setting `abstain=False`; the graph always routes verify to END. In the normal result path, entrypoint returns `status="ok"`, records verification in artifacts and computes unresolved questions from abstention. Thus this RAG boundary does not enforce the plan's repair/remove/insufficient policy on failed verification.

When the answer has no selected citations, verify may attach up to three distinct sources unless a small list of abstention phrases matches. These are available sources, not demonstrated support for each claim. The outer provenance gate deduplicates citations and removes invalid indices; its implementation is not a semantic entailment check.

Decision: define failure effects before adding nodes. Supported but malformed drafts may be repaired within budget; unsupported claims must be removed or marked missing. Keep operational success separate from answer completeness. Remove ambiguity between suggested sources and citations that support claims.

### 5. Multi-source coverage exists, but it is retrieval coverage

`RetrievalCoverageMatrix` already represents sources × subqueries, with covered/thin/missing states and affinities using lexical and retrieval-provenance signals. The grade node uses this matrix. Reuse this machinery.

This is not proof that the requested scientific facets have been answered, nor that datasets, splits, metrics and experimental conditions are comparable. The reviewed result boundary does not expose the plan's typed complete/partial/insufficient answer outcome with paper-by-facet reasons.

Decision: extend coverage meaning at the evidence/answer boundary. Distinguish missing evidence, unreadable extraction, failed retrieval and non-comparable conditions. Do not treat low lexical affinity as scientific absence.

### 6. Citation presentation is wired; exact source navigation remains unverified

Synthesis remaps local citation indices and SSE serializes citations. The frontend renders snippets and requests page navigation using source ID/page when available. This confirms presentation code, not successful navigation to the correct Library revision/region. Backend stream forwarding, reader resolution and actual page alignment still require an end-to-end trace with a real sample.

## Implementation order proposed after this audit

1. Freeze two representative Library PDFs and trace their item/attachment/file/source IDs, permissions, revisions and extraction outputs. Include one table, one figure, one equation and one intentionally missing comparison facet.
2. Specify source snapshot and extraction artifact contracts, owners and failure states. Compare both extraction outputs on those exact pages; choose parser ownership using observed fidelity.
3. Specify evidence/claim/coverage/result contracts and their mapping through retrieval, synthesis, SSE and reader. Preserve existing workflow nodes and retrieval coverage where suitable.
4. Specify bounded verification decisions and partial-answer behavior, including failures after cache hit and after synthesis.
5. Produce a concrete implementation diff plan and acceptance fixtures. Only then implement; folder reorganization alone cannot repair these gaps.

## Required runtime evidence before claiming completion

- Known claim resolves to the correct authorized PDF revision, page and original block/region.
- Table result retains header, units and footnote qualifications; figure answer distinguishes visual trend from exact measurement; equation explanation retains symbol definitions/assumptions.
- Two-paper comparison reports unsupported facets without suppressing supported findings or claiming equivalence.
- Invalid citation marker and valid marker attached to an unsupported claim are separate failure tests.
- Replaced/deleted/revoked document cannot silently reuse stale evidence; cache-hit and persistent-index paths both checked.
- Extraction failure, pending persistence and retrieval outage remain distinguishable from scientific lack of evidence.

No production quality percentage, latency budget or readiness claim follows from this source audit. Real sample selection, deployment flags and live service availability remain to be checked.
