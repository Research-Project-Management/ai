# RAG security scan — 2026-12-14

Command:

```powershell
.\.venv\Scripts\pip-audit.exe --local --cache-dir .tmp\pip-audit-cache --format json --output .tmp\pip-audit.json
```

Result: **FAIL / release blocker**. `pip-audit` found four vulnerabilities in
`orjson==3.13.0`:

- CVE-2026-111182 / GHSA-8w9h-qcf8-jg86
- CVE-2026-111186 / GHSA-gxwc-9pfr-x84p
- CVE-2026-111189 / GHSA-xx49-6mph-j9xm
- CVE-2026-120506 / GHSA-x24x-6cph-g679

`orjson==3.13.0` is the latest index release at scan time and the audit feed
reports no fixed version. It is transitive through `langgraph-checkpoint-postgres`,
`langgraph-sdk`, and `langsmith`. `pip check` passes, but dependency consistency
does not override vulnerability status.

Decision: do not promote the candidate until an upstream fixed release is
available or the LangGraph/LangSmith dependency path is replaced and tested.
Do not suppress the findings or pin an older affected version.

The raw machine-readable report is generated at `.tmp/pip-audit.json` during the
release audit. The authoritative advisory for the mixed-array issue is the
[CVE-2026-111186 record](https://www.cve.org/CVERecord?id=CVE-2026-111186).
