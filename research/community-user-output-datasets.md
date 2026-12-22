# Community benchmarks for user-facing LLM/agent evaluation

## Scope

This survey covers public datasets and evaluation frameworks that can help evaluate the
AI service as a real user would experience it: request handling, answer quality,
instruction following, tool use, multi-turn behavior, grounding, abstention, and
end-to-end agent outcomes.

The important distinction is that these benchmarks do not all measure the same thing:

- **Response quality** asks whether the answer is useful, correct, coherent, and
  appropriately detailed.
- **Preference** asks which of two answers a human or judge prefers.
- **Instruction compliance** checks explicit, mechanically verifiable constraints.
- **Tool/agent execution** checks calls, arguments, policies, state transitions, and
  final outcomes.
- **RAG faithfulness** checks whether an answer is supported by supplied or retrieved
  evidence.

No single benchmark is sufficient for a production multi-agent API. The service should
run a layered suite and preserve the raw request, response, tool trace, evidence, timing,
and evaluator result for every case.

## Survey

| Benchmark | What it measures | Input format | Expected output / scoring | Black-box API suitability |
|---|---|---|---|---|
| [MT-Bench / FastChat](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge) | Multi-turn open-ended chat quality across challenging categories. The official question file contains a question id, category, `turns`, and optional `reference`. | JSONL-style cases with a list of user turns. The evaluator sends turn 1, then appends the assistant answer before sending turn 2. | Generated answers are judged by a strong judge model, commonly on a numeric quality scale. The published implementation also supports pairwise/agreement analysis. | **Yes.** Send each turn through the public chat endpoint. Keep conversation state exactly as a user would. It is useful for answer structure and continuity, but judge-model bias and benchmark familiarity require a local rubric too. |
| [Chatbot Arena / LMSYS conversation data](https://www.lmsys.org/blog/2023-07-20-dataset/) and [Arena paper](https://arxiv.org/abs/2403.04132) | Human preference in realistic, crowdsourced prompts; evaluates which response users prefer rather than absolute correctness. | A conversation record contains a user prompt and two anonymized model responses (or a prompt used to generate a battle). | Human or model pairwise preference, aggregated with rating/statistical methods such as Elo-style comparisons. | **Yes, with a comparator.** Run the same prompt through the system and a fixed baseline, then blind the two outputs for pairwise judging. It is not a deterministic pass/fail test and should not be the only release gate. |
| [HelpSteer](https://huggingface.co/datasets/nvidia/HelpSteer) | Multi-attribute helpfulness: helpfulness, correctness, coherence, complexity, and verbosity. The dataset contains prompts, responses, and human ratings from 0 to 4. | Rows with `prompt`, `response`, and five integer annotations. | Per-attribute score and aggregate analysis; especially useful for detecting answers that are verbose but not helpful or correct. | **Yes.** Send `prompt` to the API and score the returned answer with the same rubric. Do not treat the reference response as the only acceptable wording. The license is CC-BY-4.0 according to the dataset card. |
| [WildBench](https://allenai.github.io/WildBench/WildBench_paper.pdf) | Challenging real-user tasks selected from large-scale chatbot logs, with task-specific checklists and structured judge explanations. The paper describes 1,024 tasks and WB-Score/WB-Reward. | A user task plus a task-specific checklist/evaluation specification. Some tasks are multi-step or require rich output. | Checklist-grounded LLM judging, score/reward, and explanation; pairwise reward is also supported. | **Yes.** Good primary black-box user suite because cases originate from real user interactions. The judge model must be pinned and its rubric/output retained. |
| [Arena-Hard-Auto](https://github.com/Arena-OSS/arena-hard-auto) and [pipeline description](https://arena.ai/blog/arena-hard) | High-separation challenging prompts derived from live Arena data; optimizes agreement with human preference and model separability. | Static hard prompts, generally sent as one request per model/system. | Pairwise judge decisions against a baseline, aggregated into a score with confidence/statistical analysis. | **Yes, for comparative regression.** It is better at detecting small quality changes than easy prompts. It is not an absolute factuality benchmark and can over-reward style or preference. |
| [IFEval](https://huggingface.co/datasets/google/IFEval) and [paper](https://arxiv.org/abs/2311.07911) | Explicit instruction following using about 500 prompts and 25 types of verifiable instructions, such as required keywords, format, length, or structure. | Prompt plus one or more machine-checkable instruction constraints. | Deterministic heuristic checks at instruction and prompt level; the key signal is whether all constraints were satisfied. | **Yes, very suitable.** Send the prompt to the API, then run the official/verifier-compatible checks on the raw output. It should be a hard contract gate for formatting and explicit user constraints, not a general helpfulness score. |
| [BFCL](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html) and [official repository](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard) | Function/tool selection, argument correctness, parallel calls, irrelevance detection, multi-turn and executable function calling. | A conversation plus a set of tool/function schemas and test cases. Current versions include single-turn, multi-turn, live/non-live, and agentic categories. | AST/structural matching for calls, execution-based outcomes, and category accuracy. The correct result may be a function call or a deliberate no-call. | **Yes, after an adapter.** Expose the system's actual tool schemas and capture tool calls before execution. Map BFCL tools to safe test doubles; never let a benchmark call production mutation tools directly. |
| [$\\tau$-bench](https://github.com/sierra-research/tau-bench) and [paper](https://arxiv.org/abs/2406.12045) | Dynamic user-agent-tool interaction under domain policies. It evaluates whether the agent completes realistic tasks while respecting rules and state. | Domain environment, tool/API definitions, policy guidelines, task, and a simulated user. The interaction is multi-turn and stateful. | Task success, tool-call trajectory, policy compliance, and environment state; the official setup supports tool-calling agents and simulated users. | **Yes, but it needs an environment adapter.** It is one of the closest references for production agent behavior. Use isolated mock domains and deterministic state assertions; do not evaluate only the final prose. |
| [ToolSandbox](https://github.com/apple-aiml-research/ToolSandbox) and [paper](https://arxiv.org/abs/2408.04682) | Stateful conversational tool use, implicit state dependencies, canonicalization, insufficient information handling, and intermediate/final milestones. | A stateful tool environment, tool definitions, conversation, user simulator, and milestone/evaluation rules. | Intermediate and final milestone outcomes over an arbitrary trajectory, including state changes and tool behavior. | **Yes, with substantial harness work.** It is highly relevant to a multi-agent system with shared state, but it cannot be reduced to request/response text comparison. Use it for tool-state and workflow testing after the API adapter exists. |
| [FaithEval](https://github.com/SalesforceAIResearch/FaithEval) and [paper](https://arxiv.org/abs/2410.03727) | Faithfulness to context in three difficult conditions: unanswerable, inconsistent, and counterfactual contexts. The paper describes about 4.9K problems. | Prompt/question plus supplied context designed to test whether the model follows the context rather than outside prior knowledge. | Faithfulness classification/accuracy against the task label; evaluate whether claims stay within the provided context and whether abstention is correct. | **Yes.** Inject the supplied context through the same RAG/context contract used by production. Score claims and abstention separately. This is directly relevant to preventing confident answers unsupported by evidence. |
| [FRAMES](https://huggingface.co/datasets/google/frames-benchmark) and [paper](https://arxiv.org/abs/2409.12941) | End-to-end RAG: factuality, retrieval, and multi-hop reasoning. The dataset card describes 824 questions requiring information from multiple Wikipedia articles, with gold answers and relevant articles. | Multi-hop question, gold answer, reasoning-type labels, and relevant source articles/passages. | Answer accuracy plus retrieval/evidence analysis; the benchmark is designed to separate retrieval and reasoning failure modes. | **Yes, with two modes.** Use an end-to-end mode through the production RAG API, and a diagnostic mode with oracle/relevant documents. Compare answer correctness, evidence coverage, and unsupported claims. |

## What can be sent directly to a black-box API?

### Direct request/response suites

These require only a chat endpoint and a deterministic output recorder:

1. IFEval
2. HelpSteer
3. MT-Bench
4. WildBench
5. Arena-Hard
6. FaithEval (with context injected into the request)
7. FRAMES (with the API's retrieval enabled)

For these cases the adapter should record:

```json
{
  "case_id": "...",
  "messages": [],
  "response_text": "...",
  "status": "completed|error|abstained",
  "route": "...",
  "citations": [],
  "latency_ms": 0,
  "input_tokens": 0,
  "output_tokens": 0,
  "error_code": null
}
```

### API plus tool/environment adapter

These cannot be evaluated correctly by looking only at final text:

1. BFCL
2. $\\tau$-bench
3. ToolSandbox

The adapter must capture the complete trajectory:

```json
{
  "messages": [],
  "tool_calls": [],
  "tool_results": [],
  "state_before": {},
  "state_after": {},
  "policy_violations": [],
  "final_outcome": "success|failure|abstained|unsafe"
}
```

The final prose is only one assertion in this record. A response that sounds correct
but called the wrong tool, used invalid arguments, or mutated state incorrectly must
fail.

## Recommended evaluation stack for this project

The project is a research-project-management multi-agent service, so the benchmark
stack should be organized by observable user contract rather than by agent folder:

| Layer | Dataset/framework | Release signal |
|---|---|---|
| Basic user answer quality | HelpSteer, MT-Bench, WildBench | Helpful, correct, coherent, concise, multi-turn continuity |
| Hard user preference regression | Arena-Hard, Chatbot Arena-style pairwise comparison | New build is not materially worse than the pinned baseline |
| Explicit contract compliance | IFEval | All required output constraints pass deterministically |
| Tool and mutation safety | BFCL, $\\tau$-bench, ToolSandbox | Correct tool, arguments, policy, state, and final outcome |
| RAG grounding | FaithEval, FRAMES | Supported claims, correct abstention, retrieval and multi-hop answer quality |
| Runtime behavior | Project-owned cases | Correct HTTP/SSE status, timeout, fallback, citation schema, and latency |

The public datasets should be treated as **external validation**, not as the complete
product specification. The project still needs a small private regression set covering
its own `space_id`, research-project workflows, undo/idempotency behavior, evidence
format, and multi-agent routing. Public prompts cannot prove those domain contracts.

## Evaluation contract recommended for the black-box runner

Every case should have:

```json
{
  "case_id": "frames_0001",
  "suite": "frames",
  "messages": [{"role": "user", "content": "..."}],
  "context": [],
  "tools": [],
  "expected": {
    "answer": "...",
    "must_abstain": false,
    "required_citations": [],
    "required_tool_calls": [],
    "forbidden_tool_calls": []
  },
  "checks": ["answer_quality", "grounding", "latency", "contract"]
}
```

The runner should separate these outcomes instead of collapsing them into one score:

- `transport_ok`
- `contract_ok`
- `answer_quality`
- `instruction_following`
- `grounding_ok`
- `tool_trace_ok`
- `state_mutation_ok`
- `abstention_ok`
- `latency_ms`
- `cost`

This prevents a fluent answer from hiding a routing/tool/evidence failure.

## Final recommendation

For the first black-box user trial, use **six suites**, in this order:

1. IFEval — deterministic output contract.
2. HelpSteer — helpfulness, correctness, coherence, verbosity.
3. MT-Bench — multi-turn conversation quality.
4. WildBench or Arena-Hard — realistic difficult user requests.
5. FaithEval and FRAMES — evidence, abstention, and RAG.
6. BFCL, then $\\tau$-bench/ToolSandbox — tools, state, and agent workflows.

Chatbot Arena is best used as a pairwise comparison protocol, not as a local
pass/fail dataset. The production decision should be based on the project-owned
contract metrics plus these external suites, with raw outputs retained for manual
review. A single aggregate score would hide exactly the failures that a real user
experiences: wrong route, unsupported claim, missing tool call, unsafe mutation,
unhelpful verbosity, and timeout presented as a successful answer.
