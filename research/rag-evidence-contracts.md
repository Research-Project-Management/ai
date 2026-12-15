# RAG source and evidence contracts

Design only, 2026-12-12. Companion to the later [decision policy](rag-decision-policy-design-2026-12-15.md), [code-flow audit](rag-library-flow-audit.md) and [two-PDF diagnostic](rag-two-pdf-audit.md). No application schema or code is implemented here. Contract semantics below incorporate observed Library data and same-page extraction failures. Neither current extractor is selected as sufficient for all modalities.

## Existing records and their limits

- [Attachment / AttachmentRevision](../../backend/prisma/schema/library/attachments.prisma): attachment has `version`, current file fields and extraction status; revision has an ID, revision number, file ID/hash and size. Do not assume attachment `version` is a binary revision or that all existing records have complete revision history.
- [FileBlob](../../backend/prisma/schema/files.prisma): content hash, hash algorithm and checksum verification exist. A hash identifies bytes, not permission, bibliographic identity or extraction quality. The audit also found `READY + checksumVerified` on a raw staging key whose stored digest did not match downloaded bytes; the source-of-truth invariant must be enforced in the Files boundary. Do not assume `Attachment.fileId` universally means a FileNode ID; resolve its actual storage semantics at the existing backend boundary.
- `FullTextIndex` is keyed by attachment and page index. `AttachmentStructure` is keyed by attachment and contains figures/tables/formulas JSON and engine/quality fields. These are useful existing assets, but neither key is an immutable extraction snapshot. In the two real samples no structure row existed, while `pdf_fulltext` and `pdf_metadata` records did; treat this as an observed historical-state gap and trace extraction completion/backfill before designing a replacement.
- [AttachedSource](../src/ai/shared/contracts/sources.py) separates item/file/source IDs but does not bind a revision or extraction artifact. [CitationItem](../src/ai/shared/contracts/citations.py) exposes source, page and snippet.
- [Synthesizer](../src/ai/orchestrator/pipeline/synthesizer/synthesis.py) deduplicates citations by source/page/URL. That is insufficient to preserve distinct evidence regions on one page.

## Contract chain

```text
SourceSnapshot → ExtractionArtifact → Evidence → Claim → Citation
                                         ↑                   |
                                         +-------------------+
```

These are record responsibilities, not five new services, runtime layers or folders. An index is a projection of extraction/evidence, not the source of scientific identity. Citation is a presentation reference to evidence supporting a claim.

| Record | Required fields and meaning | Owner |
| --- | --- | --- |
| `SourceSnapshot` | `snapshot_id`, `space_id`, `item_id`, `attachment_id`, `revision_id`, resolved `blob_id`, `content_hash`, `hash_algorithm`, `page_count`; bibliographic metadata reference/version when used | Library + Files boundary resolves authoritative values |
| `ExtractionArtifact` | `artifact_id`, `snapshot_id`, parser name/version, extraction configuration digest, artifact schema version, creation time, page/block manifest, asset references, quality findings | Extraction boundary; physical hosting chosen after sample audit |
| `Evidence` | `evidence_id`, `artifact_id`, `kind`, one or more locators, original content/asset references, related evidence IDs, extraction findings; optional derived content with transform provenance | Ingestion creates source blocks; RAG selects/assembles evidence |
| `Claim` | `claim_id`, statement, `kind`, facet IDs, evidence links with support verdict/limitations; comparison conditions or calculation inputs when applicable | RAG answer/verification |
| `Citation` | response-local `index`, claim IDs, evidence IDs, source snapshot reference and display fields; resolver supplies authorized source locations | Shared output boundary; frontend renders |

`snapshot_id` refers to an immutable source binding, not an arbitrary latest-document lookup. `revision_id` can be absent only for legacy records explicitly identified as unversioned; such a record must still bind verified content bytes. Never invent a revision number. Existing `source_id` may remain a search locator during migration, but must not substitute for snapshot identity.

A snapshot does not grant access. Backend authorization is checked for the current caller and current policy when retrieving evidence and resolving citations, including cached results. Revocation wins over historical accessibility. Blob deduplication across spaces must not merge access scope.

The sample audit found a `checksumVerified=true` blob whose bytes do not match its stored hash and whose object remained under a raw staging key. Therefore snapshot integrity explicitly records expected/observed hashes, verification method/time and `verified | mismatch | unknown`. Only a verified binding can certify production evidence; mismatch blocks that source rather than silently replacing its expected hash. Diagnostic extraction of mismatched bytes is marked uncertified. A record's boolean readiness flag is not a substitute for this check. `Attachment.fileHash` may remain empty even when `FileBlob.contentHash` exists, so the snapshot resolver must read and verify the blob record, not copy attachment metadata.

## Locator rules

- Canonical `page_index` is zero-based physical PDF page order. Display `page_number = page_index + 1`; printed page labels are separate strings. Existing one-based citation `page` is converted at the boundary.
- A locator binds to an artifact and block ID. Multiple locators are allowed for cross-page tables or evidence spanning pages. Never invent a region for text-only extraction.
- When available, `bbox` is `[left, top, right, bottom]` normalized to `[0,1]`, using the displayed CropBox after page rotation, origin top-left. Record the transform from parser coordinates; validate against the rendered original page.
- Text offsets bind to a specific artifact block, use Unicode code-point offsets and half-open intervals. They do not refer to a mutable snippet or the original PDF byte stream.
- Extracted table cells retain row/column header paths, units and footnote links. Figures retain panel/asset, axes, legend and caption links. Equations retain original rendering, expression, numbering and symbol-definition links. Unknown fields remain unknown.
- Summaries/OCR/interpretations carry input evidence IDs and transformation configuration. They never replace originals. Retrying extraction with different output creates a new artifact; do not reuse stale evidence IDs.
- Original labels and inferred context headers are distinct: the audit found a formula fragment propagated as a section label. Inferred labels carry transformation provenance and must not serve as validated section locators.

## Answer and verification rules

Claim kinds: `reported` (author statement/result), `comparison` (cross-source synthesis), `derived` (explicit calculation). Support verdicts: `supported`, `unsupported`, `uncertain`, `contradicted`. Extraction quality, retrieval relevance and support verdict remain separate.

Coverage rows bind `(snapshot_id, facet_id)` to evidence and a reason: supported, not found in inspected evidence, unreadable, retrieval failed, or not comparable. These reasons must not become claims that the paper scientifically lacks a result without an adequate source inspection.

Answer outcome is `complete`, `partial` or `insufficient`. Operational outcome remains separate. A partial answer may report supported findings and specific gaps; failed extraction or index access must not masquerade as a negative scientific finding.

| Verification result | Required effect |
| --- | --- |
| Supported claim + valid locator | Retain with evidence-linked citation |
| Supported evidence but incorrect wording/number/qualification | One bounded draft repair, then recheck |
| Unsupported/uncertain claim after budget | Remove as an asserted finding; report the unresolved facet |
| No supported findings | Insufficient answer; preserve operational failure details separately |
| Source access revoked or snapshot mismatch | Do not expose stale content; fail affected evidence resolution |
| Synthesizer changes scientific statement | Recheck changed claim against the original evidence; index remapping alone is insufficient |

Citations are deduplicated by evidence identity, or displayed as a group preserving all constituent evidence IDs. Two regions on the same page must remain distinguishable. Never attach retrieved sources as supporting citations merely because the draft lacks markers. Display indices are not persistent IDs.

## Placement and migration constraints

Reuse the current shared agent result envelope. Keep cross-service snapshot/citation wire contracts in shared contracts, with no imports from a concrete agent. RAG owns scientific claim/coverage operations and its typed evidence-result payload. Extraction records are defined at the producer/consumer boundary. Exact files follow the concrete diff plan; no duplicate definitions or compatibility facades are proposed.

Introduce versioned evidence payloads through backend, AI, synthesizer, SSE and reader together. Existing page-only citations may be displayed as legacy references but must not be advertised as fully verified evidence. Reindexing requires explicit artifact/index lineage; metadata edits should not automatically force re-extraction of unchanged bytes. A metadata revision is nevertheless required when metadata itself supports a claim.

## Two-PDF audit protocol — executed

Select two active Library attachments in the same authorized scope, preferably comparable scientific papers. Record actual item/attachment/revision/blob identifiers, verified hash, page count and extraction timestamps. Do not substitute `frontend/public/papers` fixtures for Library records.

For each selected physical page, inspect a rendered original and compare (1) persisted Library page/structure artifacts, (2) a read-only rerun of the current Library extractor if needed, (3) the current AI PDF parser output and chunks. Keep stored artifact vs rerun distinct. Record exact parser versions/configurations; do not run ingestion/index writes for this audit.

| Sample | Page | Original fact/region | Stored Library artifact | Library rerun | AI extraction/chunks | Consequence |
| --- | --- | --- | --- | --- | --- | --- |
| PDF A | 2, 7 | Vietnamese text; OA/Kappa table | Text corruption; numeric rows survive | Matches stored text after normalization | Same corruption; table structure retained | Region quality + bounded recovery |
| PDF A/B | A7 / B10 | Figure/axes/legend | No structured assets; B chart text corrupt | Same text limitation | Caption survives; visual structure absent | Located original visual evidence |
| PDF B | 5 | Equation/definitions | Linearized expression | Same | Broken expression/symbols | Preserve crop, validate expression |
| PDF B | 7 | Table 2 conditions/results | Plain row sequence | Same | Multiple source rows packed into one Markdown row | Cell/header alignment validation |
| A versus B | A7 / B7 | OA/Kappa versus mAP | Different evaluation tasks | Confirmed on page | Numeric findings available with caveats | Non-comparable; no numeric winner |

Actual identities, hashes, tool versions, local evidence and limits are recorded in the two-PDF report. This diagnostic exposes failure modes; it is not a production accuracy benchmark. Recovery-engine selection and release thresholds still require evaluation. Source B's hash mismatch and raw-staging lineage block certification of its historical snapshot and require investigation of the fast-finalize/promotion path.
