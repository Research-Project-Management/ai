# Local RAG evaluation corpus

This fixture is a small, reproducible sample retrieved from the Europe PMC
REST API on 2026-12-14. The manifest keeps only records marked `cc by`; the
source query also returned one `cc by-nc` article, which is intentionally not
part of the default corpus. The raw metadata response is retained for audit,
while `manifest.json` is the inclusion decision.

Files:

- `europmc_rag_oa_sample_2026-12-14.json`: raw metadata response, including the
  excluded non-commercial record.
- `manifest.json`: nine included CC-BY records, canonical URLs, retrieval
  timestamps, and source API URLs.
- `pmc_bioc/`: currently retained full-text retrieval artifacts only when the
  official endpoint returns a valid document; abstract metadata remains the
  fallback content for the live smoke runner.

The corpus is an engineering smoke fixture, not a statistically representative
scientific QA benchmark. It is used to verify real-provider ingestion,
retrieval, grounding, and citation projection without publishing a broad
third-party corpus.
