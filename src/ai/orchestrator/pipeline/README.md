# Orchestrator pipeline

`pipeline/` contains the root orchestration graph's node implementations. It
does not contain specialist-agent internals.

## Canonical node map

| Graph node | Single responsibility | Implementation |
|---|---|---|
| `initializer` | Reset and hydrate one turn's root state | `initializer.py` |
| `classifier` | Produce task understanding and execution policy | `classifier/` |
| `selector` | Apply deterministic admission and select direct/delegated mode | `selector/` |
| `selection_plan` | Materialize the selected route into the shared state | `selector/node.py` |
| `planner` | Plan delegated specialist stages when selection requires it | `planner/` |
| `coordinator` | Validate the planner's delegation plan before dispatch | `coordinator/` |
| `direct_executor` | Generate a direct response or pending direct tool calls | `executor/direct.py` |
| `direct_tool_executor` | Execute approved direct tool calls | `executor/direct_tool_executor.py` |
| `termination` | Synchronize specialist results and decide next round | `termination.py` |
| `synthesizer` | Combine direct or specialist outputs into a draft | `synthesizer/` |
| `validator` | Apply output guards and request re-planning or finish | `validator/` |

The graph order is:

```text
initializer → classifier → selector → selection_plan
                                  ├─ direct_executor → direct_tool_executor ↺
                                  └─ planner → coordinator → specialist agents
                                                                    ↓
                                                           termination ↺
                                                                  ↓
                                                              synthesizer
                                                                  ↓
                                                              validator
```

`workflow` is the graph-level term used inside a specialist. `pipeline` is the
root orchestrator's control-plane package, where nodes make routing and
execution decisions. A specialist must be invoked through its
`AgentDefinition`; the orchestrator must not import its private nodes.
