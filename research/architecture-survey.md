# Multi-agent architecture survey for Flux

Status: first-pass design input, not a final architecture decision.

## Goal

Separate the questions currently mixed inside `ai/`: application request handling, agent organization, orchestration/runtime, governance, knowledge, and infrastructure. The first design decision should be the ownership of each responsibility, not the number of agents.

## Primary references

### OpenAI Agents SDK and evaluations

The OpenAI Agents SDK presents a deliberately small set of primitives: agents, tools, agents-as-tools or handoffs, guardrails, sessions, and tracing. Its evaluation guidance recommends recording model calls, tool calls, guardrails, and handoffs, then turning observed failures into repeatable tests.

- https://openai.github.io/openai-agents-python/
- https://developers.openai.com/api/docs/guides/agent-evals
- https://developers.openai.com/api/docs/guides/responses-multi-agent

Implication for Flux: keep the runtime interface small and make delegation, guardrails, and trace events first-class. A planner should not also own tool implementation or business-domain logic.

### Anthropic multi-agent research system

Anthropic describes an orchestrator-worker pattern: a lead agent decomposes a task, launches independent workers, controls breadth/depth and budgets, and synthesizes results. The report emphasizes observability and the cost of parallel delegation.

- https://www.anthropic.com/research/multi-agent-research-system

Implication for Flux: the current `planner → DelegationPlan → dispatch → synthesis` shape is a valid reference pattern, but it needs explicit budget, evidence, and completion contracts.

### Microsoft AutoGen

AutoGen separates high-level AgentChat teams from a lower-level event-driven runtime. Its documentation describes agents as stateful message-driven units and the runtime as responsible for communication, lifecycle, security boundaries, monitoring, and debugging.

- https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/
- https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/core-concepts/agent-and-multi-agent-application.html
- https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/core-concepts/agent-and-agent-runtime.html

Implication for Flux: distinguish the business agent definition from the runtime that executes it. `agents/<domain>/` should own domain behavior; `orchestrator/runtime/` should own lifecycle and scheduling.

### LangGraph

LangGraph is a low-level graph runtime and does not prescribe one agent architecture. It supports explicit stateful workflows, durable execution, human-in-the-loop, and graph-based control flow.

- https://langchain-ai.github.io/langgraph/

Implication for Flux: LangGraph should remain an implementation mechanism beneath an application-level orchestration model. `RootState` and graph nodes should not become the only definition of the business architecture.

### MCP and A2A

MCP uses a host-client-server architecture for connecting an AI application to tools and data. A2A targets communication between independent agents, including discovery and task delegation, and is complementary to MCP rather than a replacement for it.

- https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/specification/2026-07-28/architecture/index.mdx
- https://developers.googleblog.com/a2a-a-new-era-of-agent-interoperability/
- https://a2a-protocol.org/

Implication for Flux: treat MCP as a tool/data integration seam and A2A as a possible future remote-agent seam. Do not make every internal specialist a network agent prematurely.

### Research papers

- AutoGen: https://arxiv.org/abs/2308.08155
- MetaGPT: https://arxiv.org/abs/2308.00352
- ChatDev: https://aclanthology.org/2024.acl-long.810/
- AgentBench: https://openreview.net/forum?id=zAdUB0aCTQ
- MultiAgentBench: https://aclanthology.org/2025.acl-long.421/
- Sparse communication topology: https://aclanthology.org/2024.findings-emnlp.427/

The common lesson is that role specialization and communication patterns are useful only when the workflow, messages, termination conditions, and evaluation criteria are explicit.

## Reference layer model

```text
Application layer
  API, auth, sessions, streaming, user interaction

Agent organization layer
  executive intent, departments, capabilities, agent contracts

Orchestration/runtime layer
  classification, planning, delegation, topology, dispatch, retry, termination

Governance layer
  policy, scope, approval, provenance, safety, verification, audit

Knowledge layer
  memory, RAG, web search, library, evidence and citations

Infrastructure layer
  LLM gateway, persistence, queues, Redis, Qdrant, PostgreSQL, external adapters
```

## Mapping to current Flux

| Reference layer | Current Flux locations | Open question |
|---|---|---|
| Application | `api/`, `composition/`, `serve.py`, `worker.py` | Is `composition` only wiring, or also policy? |
| Agent organization | `agents/editor`, `project`, `experiment`, `library` | Are these departments or just specialist capabilities? |
| Orchestration/runtime | `orchestrator/` | Should intent classification be separate from planning? |
| Governance | `harness/`, selected `shared/contracts/` | Which decisions belong to harness versus orchestrator? |
| Knowledge | `agents/rag`, `agents/web_search`, `agents/library`, memory/persistence | Which are departments and which are shared capabilities? |
| Infrastructure | `shared/`, `infra/`, gateways, persistence | Which adapters can be replaced without changing domain contracts? |

## Recommended first design decision

Define three kinds of module before changing folders:

1. **Domain department**: owns business decisions and business invariants, for example `project` or `editor`.
2. **Shared capability**: provides reusable behavior to departments, for example RAG, web search, memory, or verification.
3. **Runtime service**: executes plans and enforces lifecycle, for example dispatch, retry, budget, and termination.

Tentative classification:

```text
Departments: editor, project, experiment, library
Capabilities: rag, web_search, memory, citations, retrieval
Runtime: orchestrator, harness, workflow execution
```

This is a hypothesis to review, not an automatic refactor instruction.

## Questions for the design workshop

1. Is the top-level user objective owned by an executive/coordinator role, or directly by the supervisor planner?
2. Is `rag` a department that answers users, or a capability that supplies evidence to departments?
3. Does every delegated task require a typed handoff and evidence packet?
4. Which policies are hard runtime invariants and which are LLM-selectable decisions?
5. Do agents need private memory, shared memory, or both?
6. When should a task use one agent, a workflow, or multiple departments?
7. Is remote agent interoperability a current requirement, or only a future A2A seam?
8. Which traces and metrics define success for each workflow?

## Recommended next step

Do not add more agent roles yet. Create an architecture map and a decision table for the seven questions above. Then choose one representative workflow—research, project planning, or document editing—and design it end-to-end across all layers. Use that vertical slice to validate the architecture before migrating the entire repository.
