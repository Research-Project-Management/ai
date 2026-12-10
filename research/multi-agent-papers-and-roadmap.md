# Multi-agent research and roadmap

## Recommended papers and reports

1. **Large Language Model based Multi-Agents: A Survey of Progress and Challenges** — Guo et al., IJCAI 2024. A broad taxonomy covering agent profiles, communication, cooperation, capability acquisition, applications, and benchmarks. Use it as the map of the field.
   Source: https://ijcai.org/proceedings/2024/890

2. **A Survey on LLM-based Multi-Agent System: Recent Advances and New Frontiers in Application** — 2024 survey. Useful for comparing problem-solving systems with world-simulation systems and for identifying open research gaps.
   Source: https://arxiv.org/abs/2412.17481

3. **AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation** — Wu et al., 2023. Foundational work on conversable agents, tool use, human feedback, and conversation-based orchestration.
   Source: https://arxiv.org/abs/2308.08155

4. **MetaGPT: Meta Programming for Multi-Agent Collaborative Framework** — Hong et al., ICLR 2024. Important reference for role specialization, structured artifacts, and software-team workflows.
   Source: https://arxiv.org/abs/2308.00352

5. **ChatDev: Communicative Agents for Software Development** — Qian et al., ACL 2024. A concrete communication-oriented software-development organization with role-based collaboration and staged workflows.
   Source: https://aclanthology.org/2024.acl-long.810/

6. **Improving Multi-Agent Debate with Sparse Communication Topology** — Li et al., Findings of EMNLP 2024. Shows that all-to-all communication is not automatically optimal; topology and communication budget should be designed and measured.
   Source: https://aclanthology.org/2024.findings-emnlp.427/

7. **MultiAgentBench: Evaluating the Collaboration and Competition of LLM Agents** — Wang et al., ACL 2025. A benchmark for interactive collaboration and competition; useful for moving beyond unit tests toward coordination metrics.
   Source: https://aclanthology.org/2025.acl-long.421/

8. **Cooperation, Competition, and Maliciousness: LLM-Stakeholders Interactive Negotiation** — Abdelnabi et al., NeurIPS 2024. Useful for testing negotiation, conflicting objectives, agreement, and adversarial behavior.
   Source: https://papers.neurips.cc/paper_files/paper/2024/file/984dd3db213db2d1454a163b65b84d08-Paper-Datasets_and_Benchmarks_Track.pdf

9. **Survey on Evaluation of LLM-based Agents** — Yehudai et al., Findings of ACL 2026. Organizes evaluation around capabilities, application benchmarks, generalist agents, and evaluation frameworks; particularly relevant for defining a measurable maturity score.
   Source: https://aclanthology.org/2026.findings-acl.1330/

10. **A Survey on LLM-based Multi-Agent Systems: Workflow, Infrastructure, and Challenges** — Springer, 2024. Useful production-oriented framing across workflow, infrastructure, communication, memory, and deployment challenges.
   Source: https://link.springer.com/article/10.1007/s44336-024-00009-2

## Reading of the current `ai/` system

The repository already resembles a hierarchical, role-specialized workflow system: an orchestrator routes to specialist agents, workflows are graph-based, tools are registered, and the harness supplies handoff state, provenance, scope controls, execution governance, and completion verification. This is closer to a production orchestration platform than to a pure debate ensemble.

The largest research gap is not adding more agents. It is proving that delegation improves outcomes after accounting for cost, latency, failure propagation, and coordination errors.

## Proposed development direction

### 1. Build a coordination evaluation layer first

Create a fixed benchmark with single-agent, centralized multi-agent, and ablated-harness baselines. Record task success, pass@k/pass^k, handoff precision, tool-call validity, recovery rate, latency, token cost, and safety violations. Store full traces for every run.

### 2. Make communication topology explicit

Represent each workflow as a typed graph with allowed edges, message schemas, fan-out limits, deadlines, and a communication budget. Compare supervisor-worker, sequential pipeline, sparse peer review, and debate only on tasks that require them.

### 3. Strengthen contracts and artifact-based handoffs

Require every specialist handoff to carry: objective, evidence, assumptions, unresolved questions, proposed artifacts, confidence, and next action. Validate these contracts before aggregation; reject or repair incomplete handoffs.

### 4. Add failure-aware orchestration

Introduce budgets for retries, delegation depth, wall-clock time, tokens, and external side effects. Classify failures as routing, communication, tool, state, verification, or policy failures. Use targeted recovery instead of generic re-planning.

### 5. Evaluate adversarial and conflicting-agent behavior

Add negotiation/conflict scenarios, malicious tool outputs, prompt injection, stale blackboard entries, contradictory specialist results, and partial outages. Measure whether the harness contains the failure and preserves provenance.

### 6. Optimize for selective multi-agent use

Use a router policy that chooses single-agent execution by default and escalates only when expected quality gain exceeds added cost/risk. This follows the current research guidance that multi-agent architecture should be justified by evaluations, not used by default.

## Suggested order

1. Trace schema and benchmark runner.
2. Baseline and ablation matrix.
3. Typed handoff/artifact contracts.
4. Communication-topology experiments.
5. Adversarial coordination and safety suite.
6. Cost-aware adaptive routing.
