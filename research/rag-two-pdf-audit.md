# Two actual Library PDFs: extraction audit

Date: 2026-12-12. Read-only database/storage access; local extractor and chunker execution only. No ingestion jobs, embeddings, Qdrant writes, application-code edits or chat-generation calls were made. This completes the two-document extraction diagnostic, not an end-to-end RAG quality benchmark.

## Reproducible inputs

Both documents were selected from active PDF attachments in the configured local Library database. Bytes were read from their actual FileBlob storage objects, not public sample PDFs. Local evidence is under [tmp/pdfs/library-audit](../../tmp/pdfs/library-audit); raw database snapshots and full PDFs are not copied into the AI repository.

| Sample | Library filename | Attachment / revision | Physical pages |
| --- | --- | --- | --- |
| A | Hoa - 2026 - Tap chi CD chuan kỳ 1 tháng 8.pdf | `01a23f5c-d2d7-7688-b916-f412476e38e9` / `01a23f5c-d2ea-704f-8542-5f052dd9ef8a` | 11 |
| B | Ren - 2016 - Faster R-CNN Towards Real-Time Object Detection with Region Proposal Networks.pdf | `01a23fe7-145a-7504-9495-80b8d84ff6ac` / `01a23fe7-145d-7629-b104-91cd1121677c` | 14 |

Both attachments are READY, have null pageCount, empty `Attachment.fileHash`, one revision numbered 1 with empty `fileHash` and `sizeBytes=0`, and persisted `FullTextIndex` pages. Neither has an `AttachmentStructure` row. Both items do have `pdf_fulltext` and `pdf_metadata` metadata-source rows; the full-text payload is offloaded and its visible record contains a file ID/size/pageCount, not a queryable immutable extraction-artifact ID and lineage. The schema has structure capability, but it is not populated for these samples.

For A, the filename says 2026 while the displayed page footer says August 2025. This is an observed metadata conflict, not a conclusion about the authoritative publication date. Do not infer source year from filename.

Runtime: Python environment PyMuPDF 1.28.2, PyMuPDF4LLM 0.3.4; backend unpdf 1.8.1. Library rerun invokes current source `PdfProvider(new PdfMetadataExtractor()).extractDocumentFromBuffer(buffer)` without a Nest application or database writes. AI rerun invokes current `PdfMarkdownParser.parse_bytes` on full bytes. Chunk probe uses current `MarkdownStructureChunker` defaults (384 tokens, 48 overlap, cl100k_base; actual tokenizer loaded), not an assertion about deployed settings. PNG inspection used PyMuPDF rendering at 1.4 scale.

## Source integrity: a blocking finding

| Sample | Actual bytes | SHA-256 from downloaded bytes | FileBlob hash agrees? |
| --- | --- | --- | --- |
| A | 857802 | `3c565f85838bef04dc64dcf02c11dd248bf4663181af58f826d304fb2dfc7403` | Yes |
| B | 6913803 | `f2630182ccfabd6fc89ac20270b4daf15a0ca849298a7db1e5d124ca443051f1` | **No** |

B's recorded FileBlob hash is `c9469000c8a9b285e5a6d01b81bd511acfb5b22fc6db501690deb5e87cdac8ab`, despite `checksumVerified=true`. A second independent GET returned identical bytes and the same actual hash; response ContentLength and stored size both equal 6913803. The blob remains at `blobs/raw/14/147abad1-5ecc-46c2-8700-518e1d341317`, while A is at its content-addressed `blobs/3c/56/<actual-hash>` key. A HEAD request returned no `ChecksumSHA256` for either object. Evidence: [integrity result](../../tmp/pdfs/library-audit/sample-1-integrity.json) and the local DB/blob snapshot.

The code inspection narrows the likely cause: `completePresignedUpload` computes `checksumVerified` from the storage `HeadObject` checksum, while the fast staging registration path can accept a declared client hash and mark the blob verified before asynchronous stream hashing/promotion. The observed raw key is consistent with that fast path. This is a code-path hypothesis, not a proven historical event; logs/request payloads are still needed. Do not silently update the database hash or certify B's historical source identity. Inspect bytes diagnostically, but production evidence cannot claim a verified source snapshot until reconciliation.

## Same-page comparison

Persisted Library text and the current Library rerun agree after whitespace normalization on all five selected pages: A pages 2/7, B pages 5/7/10. This makes the inspected failures reproducible with the current extraction path rather than merely a stale stored artifact. The rerun returns pages/metadata/sections (and references for B), not located table/figure/equation assets.

| Page and visual truth | Library stored + rerun | AI parser + chunk observation | Design consequence |
| --- | --- | --- | --- |
| A p7, printed label 96: Table 1 has Year/OA/Kappa; 2024 row is 93.1%, 0.92 | Numbers preserved; Vietnamese labels/prose corrupted | Markdown keeps the four numeric rows, but labels/prose remain corrupted | Allow validated table evidence while marking neighboring text degraded; do not mark the entire document good/bad from a global flag |
| A p7: Figure 5 is a stacked land-cover chart with axes and legend | Text/caption and surrounding narrative remain; no source figure asset/region record | Same limitation; Markdown is not an inspectable figure model | Link chart asset, caption and text separately; narrative values are text evidence, not values independently measured from the plot |
| A p2: Vietnamese body text | Many character substitutions, e.g. broken words around Random Forest/GEE | Similar damaged character mapping | Need per-region text-quality detection and a recovery experiment (OCR/font mapping); changing chunk sizes cannot fix characters |
| B p7: Table 2 has distinct SS, EB and shared RPN+ZF rows; shared RPN uses 2000 training boxes, 300 test proposals, 59.9 mAP, VOC07 trainval/test | Plain text retains row sequence but loses explicit cell relationships | First three data rows are packed into one Markdown row with `<br>` lists; chunk 33 preserves that malformed structure | Require row/header paths and validation against the page. Table-preserving chunking cannot repair a table already mis-extracted |
| B p5: Equation (1) contains two sums, denominators, a weighting lambda and superscript/subscript labels | Linear text fragments the mathematical layout | Markdown further fragments tokens, omits summation glyphs in inspected output and injects emphasis/bracket fragments | Keep equation crop + parsed expression + definitions; do not reproduce formula as verified mathematics from this text alone |
| B p10: Figure 4 has three panels (300/1000/2000 proposals), Recall vs IoU, four method legends | Axes/legend content becomes control/unrelated characters; caption remains readable | Plot text becomes replacement glyphs; caption survives | Caption-only evidence cannot support curve comparisons; fetch the original region and validate modality before answering |

Visual references: [A p7](../../tmp/pdfs/library-audit/sample-0-page-7.png), [B p5](../../tmp/pdfs/library-audit/sample-1-page-5.png), [B p7](../../tmp/pdfs/library-audit/sample-1-page-7.png), [B p10](../../tmp/pdfs/library-audit/sample-1-page-10.png).

The chunk probe produced 74 chunks for A and 72 for B. A's table chunk 48 inherited section text `( SWIR 1 + Re d ) − ( NIR + Blue`, a formula fragment rather than a valid section title for Table 1. Thus derived contextual headers also need provenance/quality; they must not become authoritative source locators. B's prose chunk 36 preserves the stated 59.9% result, but the complete condition still requires linking to Table 2 and its caption.

## Concrete acceptance cases from these PDFs

These are expected behaviors specified from inspected evidence, not generated-answer test results.

1. A p7: ask for 2024 OA and Kappa. Expected values are 93.1% and 0.92, with a table-row locator and appropriate extraction-quality caveat. Printed page 96 and physical page 7 must resolve consistently.
2. B p7: ask which setup yields 59.9%. Expected conditions include shared RPN+ZF / Fast R-CNN, VOC 2007 trainval/test, 2000 train boxes and 300 test proposals. A bare number without these conditions is incomplete. End-to-end certification remains blocked by B's hash mismatch.
3. B p5: explain the role of lambda using readable prose, while refusing to certify an exact reconstructed formula from broken extraction. This is a partial answer with a specific equation-fidelity gap, not blanket refusal.
4. B p10: ask for relative curve behavior or exact recall at a chosen IoU. Caption alone is insufficient. Use the visual evidence path or report the missing visual evidence/precision; never infer measurements from corrupted plot text.
5. A versus B: ask which model is better based on 93.1% versus 59.9%. Expected: these are different tasks/metrics/protocols; report their respective results with evidence and state that the numerical ranking is not a valid direct comparison.

The pair validates a non-comparable comparison case. It does not provide a positive benchmark of two papers evaluated under matching conditions. That additional fixture remains needed before release, not before writing the design specification.

## Decisions supported by this audit

- Keep Library canonical identity/permissions. Introduce an immutable extraction artifact boundary that either parser can produce; do not select either current text path as sufficient for every modality.
- Reuse stored Library pages as a baseline, and existing AI retrieval/chunking where valid. Add targeted extraction recovery and located assets; do not solve parser corruption by adding more agent layers.
- Gate source integrity before production indexing/citation certification. Record observed and expected hashes, verification time/method and mismatch state; do not trust checksumVerified alone.
- Make the integrity invariant explicit at the Files boundary: a `READY + checksumVerified` blob must have a locally computed or storage-provider cryptographically verified digest matching both the stored content hash and the canonical storage key. Client-declared hash and provider metadata without an independent check are claims, not verification. A raw staging key with a verified-looking flag is not indexable as certified evidence.
- Track readability per block/modality and locator quality separately from metadata quality scores. Recovery attempts are bounded and failure must preserve partial-answer semantics.
- Preserve stable evidence identities through chunking, claim verification, synthesis and citation rendering. A table and chart on the same page must not collapse into one undifferentiated source.
- Reverify scientific claims changed by synthesis. Distinguish author-reported text, visual interpretation and derived calculation.

## Remaining limits

Not executed: deployed retrieval/index inspection, full chat generation, final reader navigation, OCR/vision recovery, load/cost evaluation, or live revocation tests. No model-quality claim follows from this audit. Source-integrity repair for B and a comparable-paper fixture remain explicit follow-ups.
