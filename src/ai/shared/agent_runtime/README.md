# Shared agent runtime

This package owns the reusable invocation seam for domain agents.

- `entrypoint.py` adapts the shared `AgentDefinition` contract to one compiled
  domain workflow.
- `observations.py` converts tool observations into bounded runtime signals
  such as verified entity IDs, todos, ambiguity, and all-tools-failed status.
- `workflow/` remains responsible for graph construction, state transitions,
  routing inside an agent, and termination edges.
- Domain agents own their tools, adapters, prompts, and verification rules.

The runtime does not choose which agent to call. That is an orchestrator
responsibility. It only translates the orchestrator state into workflow input
and translates workflow output into the shared `AgentResult` contract.

The standard tool-oriented agents (`editor`, `experiment`, `library`, and
`project`) use `build_tool_agent_entrypoint`. `rag` and `web_search` keep
agent-owned entrypoint adapters because they must perform bounded source-scope
and air-gap preparation before invoking their workflows. They still expose
exactly the same shared `AgentDefinition` and `AgentResult` boundary.
