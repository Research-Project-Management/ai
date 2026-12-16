# Orchestrator

The control plane that turns one user turn into a direct answer or a bounded set of specialist tasks, then validates the result.

## Language

**Task Understanding**:
Semantic facts inferred from an input envelope: intent, domains, capabilities, ambiguity, scope, missing information, evidence, and confidence. It never chooses an agent or authorizes an operation.
_Avoid_: Intent result, parse result

**Execution Decision**:
The policy result applied to a Task Understanding: execution mode, disposition, topology, complexity, risk, evidence, approval, and clarification requirements.
_Avoid_: Policy verdict, gate result

**Classification Result**:
The immutable pair of Task Understanding and Execution Decision, produced before route selection. It is the boundary object between classification and governance.
_Avoid_: Classifier output

**Classification Context**:
A bounded projection of relevant conversation and workspace state given to the classifier. Each fact carries provenance, scope, confidence, and optional expiry. It is not the conversation transcript.
_Avoid_: History, chat context

**Route Decision**:
The executable routing plan chosen by the selector or planner: direct response, specialist delegation, or synthesis, with targets and planned stages.
_Avoid_: Plan (reserved for Delegation Plan)

**Delegation Plan**:
The immutable, validated set of Delegation Tasks derived from a delegating Route Decision, with topology and completion criteria.
_Avoid_: Route, workflow

**Delegation Task**:
One bounded unit of work assigned to a single Specialist, with read and write scopes.
_Avoid_: Job, step

**Specialist**:
A registered domain agent (editor, library, project, experiment, rag, web search) invoked only through its agent definition.
_Avoid_: Worker, department, sub-agent

**Execution Topology**:
The shape in which Specialists run for a turn: single, sequential, parallel, hierarchical, or iterative. One vocabulary shared by classification, routing, and Delegation Plans.
_Avoid_: tree, review_loop

**Round**:
One planner-to-synthesis cycle in which a batch of Specialists runs and is synchronized before the next planning decision.
_Avoid_: Turn (a turn may contain several Rounds)

## Research

**Research Request**:
The user's research objective plus the space, project, output, and source scope that constrain the answer.
_Avoid_: Query (a query is only a search expression)

**Research Task**:
One bounded unit of work assigned to one Specialist for a Research Request.
_Avoid_: Job, step, assignment

**Evidence**:
A source-backed excerpt that can support or challenge a Finding.
_Avoid_: Citation (a citation is a presentation reference)

**Evidence Set**:
The Evidence returned for one Research Task, including missing information and conflicts.
_Avoid_: Context, sources

**Finding**:
A bounded conclusion that explicitly references the Evidence supporting it.
_Avoid_: Answer (an answer may contain several Findings)

**Source Proposal**:
A non-mutating proposal to add an external source to the Library.
_Avoid_: Import (acceptance and persistence are Library responsibilities)
