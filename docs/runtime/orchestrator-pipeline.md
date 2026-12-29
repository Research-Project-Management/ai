# Orchestrator pipeline

The root graph has six control-plane nodes. Execution details stay inside a
private execution subgraph.

## Canonical node map

| Graph node | Single responsibility | Implementation |
|---|---|---|
| `initializer` | Reset state, build request context, plan context | `pipeline/initializer.py` |
| `classifier` | Build task understanding and execution constraints | `pipeline/classifier/` |
| `supervisor` | Choose route, targets, stages, and status | `pipeline/supervisor/` |
| `execution` | Dispatch and run answer, tools, or specialists | `pipeline/execution/` |
| `synthesizer` | Merge specialist outputs into a response draft | `pipeline/synthesizer/` |
| `validator` | Verify output and request re-planning when needed | `pipeline/validation/` |

The graph order is:

```text
initializer → classifier → supervisor → execution
                                      ├─ answer
                                      ├─ tool runner
                                      └─ specialist workers
                                      ↓
                                  synthesizer
                                      ↓
                                   validator
```

The private execution graph contains `dispatcher`, `answer`, `tool_runner`,
dynamic specialist workers, and `round_joiner`. `answer` and `tool_runner` are
one logical execution unit when a model uses tools.
