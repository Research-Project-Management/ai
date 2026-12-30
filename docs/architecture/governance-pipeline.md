# Governance pipeline

`Governance` is the decision-making control plane of the orchestrator. It owns
business rules and their ordering; it does not execute agents, tools, or graph
nodes.

Each root graph owns one [`GovernanceRun`](../../src/ai/orchestrator/governance/run.py)
facade. The facade is the per-run seam for admission, authorization, round
control, and audit creation.

## Spine

```text
classification
    ↓
GovernanceRun.admit()
    ↓
route decision
    ↓
GovernanceRun.authorize_route()
    ↓
execution
    ↓
round control / verification
    ↓
GovernanceAuditEvent
```

## Ownership

| Concern | Owner | Responsibility |
| --- | --- | --- |
| Admission | `governance/admission.py` | Clarification, risk, approval, reject |
| Route authorization | `governance/authorization.py` | Route eligibility and risk propagation |
| Run lifecycle seam | `governance/run.py` | One per-run interface for decisions and audit |
| Pipeline ordering | `governance/pipeline.py` | Calls admission and authorization transitions in order |
| Routing rules | `governance/routing.py` | Deterministic route policies and policy chain |
| Supervisor prompt rules | `governance/policies/supervisor.py` | Supervisor-specific policy text |
| Round control | `governance/control/round.py` | Duplicate rounds and reactive replan |
| Input guard | `governance/guards/input.py` | Message shape and prompt-injection checks |
| Citation guard | `governance/guards/citation.py` | Citation provenance integrity |
| Groundedness guard | `governance/guards/groundedness.py` | Evidence and completion signals |
| Audit | `governance/audit.py` | Creates immutable audit records |
| Audit contract | `shared/contracts/governance.py` | Serializable event/status contract |
| Runtime signals | `governance/control/signals.py` → `harness/governance/signals.py` | In-run cancel, timeout, budget, and halt broadcast |

## Signals are not audit

`ControlSignal` is an imperative runtime message. It can stop or interrupt a
run immediately and is delivered through `RunControlBus`.

`GovernanceAuditEvent` is an immutable historical fact. It records what
decision was made, why it was made, and which policies participated.

```text
Governance policy → ControlSignal → RunControlBus → workers
Governance decision → GovernanceAuditEvent → workflow state / persistence
```

The signal bus remains owned by `harness` because it is runtime infrastructure
shared by the API runner and harness. Governance may emit a policy halt, but it
does not own worker execution or cancellation transport.

## Dependency direction

```text
shared contracts
        ↑
governance policies and guards
        ↑
GovernancePipeline
        ↑
orchestrator nodes / adapters
```

The graph and agents consume Governance decisions. They must not reimplement
admission, route authorization, or output policy rules.
