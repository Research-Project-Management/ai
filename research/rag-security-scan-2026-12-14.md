# RAG security scan — 2026-12-14

Command:

```powershell
.\.venv\Scripts\pip-audit.exe --local --cache-dir .tmp\pip-audit-cache --format json --output .tmp\pip-audit.json
```

Initial result: **FAIL / release blocker**. `pip-audit` found four vulnerabilities in
`orjson==3.13.0`:

- CVE-2026-111182 / GHSA-8w9h-qcf8-jg86
- CVE-2026-111186 / GHSA-gxwc-9pfr-x84p
- CVE-2026-111189 / GHSA-xx49-6mph-j9xm
- CVE-2026-120506 / GHSA-x24x-6cph-g679

`orjson==3.13.0` is the latest index release at scan time and the audit feed
reports no fixed version. It is transitive through `langgraph-checkpoint-postgres`,
`langgraph-sdk`, and `langsmith`. `pip check` passes, but dependency consistency
does not override vulnerability status.

Resolution: the deployable dependency path now uses `uv.lock` with
`exclude-dependencies = ["orjson"]` and the official `meteorjson[orjson]`
compatibility package. The built image contains no `orjson` distribution,
imports LangGraph/LangGraph SDK/LangSmith successfully, and `uv pip check`
passes for all 103 installed packages. A fresh local audit after removing the
vulnerable distribution reports **No known vulnerabilities found**.

The rebuilt candidate image was verified as
`flux-ai:rag-meteorjson@sha256:dc7af0803b26a0ce84ab47eda359e9b227f235c506b571ebad1c2a03efa9e174`.
CI and deploy verification now use `uv sync --frozen --extra dev`,
`uv pip check`, and `pip-audit`, so a plain `pip install` path cannot silently
reintroduce the excluded distribution.

This is a time-bounded migration control, not a permanent exemption:
re-evaluate before 2027-05-31 or earlier if an upstream fixed release appears.

The raw machine-readable report is generated at `.tmp/pip-audit.json` during the
release audit. The authoritative advisory for the mixed-array issue is the
[CVE-2026-111186 record](https://www.cve.org/CVERecord?id=CVE-2026-111186).
