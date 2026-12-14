# ToolSandbox dataset snapshot

ToolSandbox does not ship its benchmark scenarios as standalone JSON files. The
official snapshot defines them as executable Python scenario specifications.
For this repository we retain the upstream commit in the manifest and keep the
working tree data-only so external benchmark implementation code is not part
of the Flux evaluation package or lint surface.

- Upstream: https://github.com/apple/ToolSandbox
- Snapshot: `c8571d7854316d2e1c1c5f288e59fe1e34e53f6dd1`
- Evaluation dimensions mapped by this project: tool selection, dependency
  ordering, clarification, multi-turn state, and termination.
- Source-to-case normalization is intentionally deferred to an adapter; this
  file is the auditable provenance record, not a reimplementation of the
  upstream benchmark.
