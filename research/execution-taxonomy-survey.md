# Execution Taxonomy for Agent Systems

Ngày khảo sát: 2026-12-11
Phạm vi: intent/task classification cho hệ thống agent, gồm direct answer, tool use, workflow, routing, planner-worker, multi-agent, clarification, HITL và OOS.

## 1. Kết luận ngắn

Không có một chuẩn cộng đồng duy nhất biến request thành nhãn `1 step` hoặc `n step`. Các nguồn uy tín thường tách ít nhất bốn câu hỏi:

1. **User intent/task**: người dùng muốn đạt mục tiêu gì?
2. **Disposition**: hệ thống nên trả lời trực tiếp, gọi tool, chạy workflow, chuyển agent, hỏi lại hay từ chối?
3. **Execution topology**: single-step, loop, sequential, parallel, hierarchical/orchestrator-worker hay human handoff?
4. **Control and risk**: đọc, đề xuất, ghi/xóa; cần clarification, approval hay OOS boundary không?

Anthropic mô tả routing là phân loại input rồi chuyển sang specialized follow-up task; orchestrator-workers là một LLM trung tâm tự chia task, giao worker và tổng hợp kết quả. Đây là cơ sở gần nhất cho pipeline của Flux, nhưng routing không nên bị đồng nhất với toàn bộ planning/execution taxonomy.

Khuyến nghị cho Flux:

```text
Reception
  → InputEnvelope
  → Intent/task classification
  → Disposition + risk/control classification
  → Selector/router
  → Planner / DelegationPlan
  → Executor
  → Termination
  → Synthesizer
  → Validator
```

Classifier nên trả **execution contract**, không chỉ trả tên department:

```text
intent
domains/capabilities
disposition: direct | tool_use | workflow | delegate | clarify | reject
complexity: simple | moderate | complex
topology: single | loop | sequential | parallel | hierarchical
risk: read | propose | write | destructive
control: none | clarification | approval | human_handoff
oos: in_scope | out_of_scope | uncertain
confidence + evidence
```

## 2. Taxonomy đề xuất từ các nguồn

| Disposition | Khi dùng | Topology điển hình | Ví dụ |
|---|---|---|---|
| `direct` | Câu hỏi/greeting đủ rõ, không cần external action | single | “Giải thích InputEnvelope” |
| `tool_use` | Cần một hoặc vài capability có interface rõ | loop hoặc short sequential | tra cứu, tính toán, đọc repository |
| `workflow` | Các bước đã biết trước và có thứ tự/điều kiện ổn định | sequential/parallel DAG | search → retrieve → synthesize → validate |
| `delegate` | Cần specialist hoặc decomposition động | hierarchical/orchestrator-worker | library → project → editor |
| `clarify` | Ambiguous/underspecified hoặc missing authorization | human-in-the-loop | “Tạo task” nhưng thiếu workspace/deadline |
| `reject` | OOS, unsafe, unauthorized hoặc policy violation | terminal/handoff | yêu cầu vượt quyền |

Đây là taxonomy ứng dụng cho routing; không nên tuyên bố là một chuẩn chính thức của ngành. Các paper về planning thường phân loại bên trong planner theo task decomposition, plan selection, external modules, reflection và memory; các framework lại mô tả workflow/topology khác nhau.

## 3. Nền tảng học thuật và paper nên đọc

### 3.1 Tool use và agent loop

- **ReAct: Synergizing Reasoning and Acting in Language Models** — Yao et al., ICLR 2023. Đề xuất xen kẽ reasoning trace và action để cập nhật kế hoạch, gọi external source và xử lý exception. Hữu ích cho `tool_use`/single-agent loop; không tự nó chứng minh cần multi-agent. [Paper/arXiv](https://arxiv.org/abs/2210.03629), [project site](https://react-lm.github.io/).
- **Toolformer: Language Models Can Teach Themselves to Use Tools** — Schick et al., NeurIPS 2023. Nền tảng cho việc model học khi nào và với argument nào nên gọi API/tool. [Paper](https://arxiv.org/abs/2302.04761).
- **MRKL Systems: A Modular, Neuro-Symbolic Architecture That Combines Large Language Models, External Knowledge Sources and Discrete Reasoning** — Karpas et al., 2022. Hữu ích khi tách router/model khỏi module chuyên biệt và tool có tính xác định. [Paper](https://arxiv.org/abs/2205.00445).

### 3.2 Planning, decomposition và planner-worker

- **Plan-and-Solve Prompting** — Wang et al., ACL 2023. Tách “lập kế hoạch” khỏi “giải từng bước”; hữu ích để phân biệt planner với executor. [Paper](https://arxiv.org/abs/2305.04091).
- **Understanding the Planning of LLM Agents: A Survey** — Huang et al., 2024. Taxonomy gồm task decomposition, plan selection, external module, reflection và memory. Đây là nguồn survey nền tảng để thiết kế `DelegationPlan`/replanning. [Paper](https://arxiv.org/abs/2402.02716).
- **A Review of Prominent Paradigms for LLM-Based Agents: Tool Use (Including RAG), Planning, and Feedback Learning** — Li, 2024. Đề xuất một taxonomy thống nhất quanh task/environment, LM roles, evaluator và workflow. [Paper](https://arxiv.org/abs/2406.05804), [research repository](https://github.com/xinzhel/LLM-Agent-Survey).
- **LLM-based Multi-Agents: A Survey of Progress and Challenges** — Guo et al., 2024. Tổng hợp multi-agent roles, communication, cooperation và challenges. [Paper](https://arxiv.org/abs/2402.01680).
- **A survey on LLM-based multi-agent systems: workflow, infrastructure, and challenges** — Springer, 2024. Hữu ích để đối chiếu workflow, infrastructure và coordination ở cấp hệ thống. [Paper](https://link.springer.com/article/10.1007/s44336-024-00009-2).

### 3.3 Clarification, ambiguity và OOS

- **Asking the Right Question at the Right Time: Human and Model Uncertainty Guidance to Ask Clarification Questions** — Testoni & Fernández, EACL 2024. Cho thấy model uncertainty không đồng nhất với human clarification behavior; nên tách `should_clarify` thành quyết định có utility, không chỉ dùng một ngưỡng confidence đơn giản. [ACL Anthology](https://aclanthology.org/2024.eacl-long.16/).
- **Clarify When Necessary: Resolving Ambiguity Through Interaction with LMs** — NAACL Findings 2025. Đề xuất đánh giá khi nào clarification có ích dựa trên entropy/intent distribution và user preference giữa speed với carefulness. [ACL Anthology](https://aclanthology.org/2025.findings-naacl.306/).
- **Building a Dataset for Automatically Learning to Detect Questions Requiring Clarification** — LREC 2022. Tách hai bước: detect input có intelligible/ambiguous không, sau đó tạo clarification question. [ACL Anthology](https://aclanthology.org/2022.lrec-1.502/).
- **Building and Evaluating Open-Domain Dialogue Corpora with Clarifying Questions** — EMNLP 2021. Đặt clarification như một hành động dialogue riêng khi request chưa đủ đặc tả để trả lời đáng tin. [ACL Anthology](https://aclanthology.org/2021.emnlp-main.367/).
- **CLINC OOS: Intent Classification and Out-of-Scope Detection** — Larson et al., EMNLP 2019. Benchmark quan trọng cho closed-set intent + OOS detection; phù hợp thiết kế `oos` và rejection test. [Paper](https://aclanthology.org/2020.emnlp-main.609/).

### 3.4 Human-in-the-loop và agent collaboration

- **LLM-Based Human-Agent Collaboration and Interaction Systems: A Survey** — Findings of ACL 2026. Survey các component: human feedback, interaction type, orchestration, communication và challenges. [ACL Anthology](https://aclanthology.org/2026.findings-acl.1811/).
- **Human-in-the-Loop Reinforcement Learning: A Survey and Position on Requirements, Challenges, and Opportunities** — JAIR 2024. Không chỉ dành cho LLM agents nhưng cung cấp nền tảng về human feedback, oversight và requirements. [Paper](https://mlanthology.org/jair/2024/retzlaff2024jair-humanintheloop/).
- **Ask-before-Plan: Proactive Language Agents for Real-World Planning** — 2024. Đề xuất clarification trước planning cho task mơ hồ, tách clarification/execution/planning. [Paper](https://arxiv.org/abs/2406.12639).

## 4. Giáo trình, lecture và tài liệu học có cấu trúc

Các tài liệu sau phù hợp làm reading path; không phải tất cả đều là giáo trình chỉ dành cho intent classification.

1. **Stanford CS25: Transformers United** — seminar recordings có các bài về generalist agents, tool use, planning và reasoning. [Course/recordings](https://web.stanford.edu/class/cs25/recordings/), [course archive](https://web.stanford.edu/class/cs25/past/cs25-v5/).
2. **Stanford CS348K, Spring 2025 — LLM Agents lecture** — slide trình bày agent loop: high-level plan, self-reflection và action selection. [Lecture PDF](https://gfxcourses.stanford.edu/cs348k/spring25content/media/llmagents/13_agents.pdf).
3. **Stanford CS277 — Agents lecture** — phân loại tool thành knowledge augmentation, capability extension và write actions; nhấn mạnh write action cần safety guardrails. [Lecture PDF](https://web.stanford.edu/class/cs277/assets/lectures/L2.pdf).
4. **DeepLearning.AI — Agentic AI short courses** — các khóa thực hành về iterative multi-step workflows, tool execution, event-driven workflow và human-in-the-loop. [Course catalog](https://www.deeplearning.ai/short-courses/).
5. **Anthropic, Building effective agents** — không phải giáo trình đại học nhưng là tài liệu engineering có hệ thống về augmented LLM, workflows, routing, parallelization, orchestrator-workers, evaluator-optimizer và autonomous agents. [Article](https://www.anthropic.com/research/building-effective-agents).

## 5. Open-source frameworks và pattern tương ứng

License dưới đây là license của repository/code tại thời điểm khảo sát; cần kiểm tra lại dependency và license của từng plugin trước khi ship sản phẩm.

| Framework | Pattern liên quan | Điểm nên học | License/code |
|---|---|---|---|
| [LangGraph](https://github.com/langchain-ai/langgraph) | State graph, routing, cycles, persistence, HITL | Mô hình hóa workflow explicit, checkpoint và interrupt; gần với pipeline Flux | MIT ([license](https://github.com/langchain-ai/langgraph/blob/main/LICENSE)) |
| [AutoGen](https://github.com/microsoft/autogen) | Selector group chat, planner/worker, handoff, HITL | Selector động dựa trên role/history; termination và user proxy | MIT code trong repo; kiểm tra riêng docs/assets ([repo](https://github.com/microsoft/autogen), [selector docs](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/selector-group-chat.html)) |
| [Semantic Kernel](https://github.com/microsoft/semantic-kernel) | Plugins, function/tool calling, planners, orchestration | Boundary giữa application code, plugin và model; phù hợp enterprise integration | MIT ([license](https://github.com/microsoft/semantic-kernel/blob/main/LICENSE)) |
| [CrewAI](https://github.com/crewAIInc/crewAI) | Role-based agents, crews, sequential/hierarchical tasks | Thể hiện rõ role/task/process, hữu ích để so sánh với mô hình “công ty/phòng ban” của Flux | MIT ([license](https://github.com/crewAIInc/crewAI/blob/main/LICENSE)) |
| [LlamaIndex](https://github.com/run-llama/llama_index) | Agent workflows, tools, RAG, event-driven flows | Tích hợp data/retrieval với agent workflow và evaluation | MIT ([license](https://github.com/run-llama/llama_index/blob/main/LICENSE)) |
| [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) | Handoffs, tools, guardrails, tracing | Học contract giữa agent, handoff, guardrail và tracing; không nên xem là taxonomy chuẩn | MIT ([license](https://github.com/openai/openai-agents-python/blob/main/LICENSE)) |

### AutoGen selector pattern

AutoGen `SelectorGroupChat` mô tả rõ một loop: nhận task → model chọn speaker → agent chạy → kiểm tra termination → lặp. Selector có thể dùng prompt, custom selection function và candidate function. Đây là ví dụ tốt cho **dynamic routing trong lúc execution**, khác với initial classifier chỉ chạy một lần.

### LangGraph pattern

LangGraph phù hợp khi muốn biến disposition/topology thành state graph explicit: direct branch, tool loop, sequential workflow, parallel fan-out, approval interrupt và validator đều là node/edge có thể quan sát. Đây là pattern phù hợp nhất để giữ policy deterministic bên ngoài LLM.

## 6. OOS, clarification và HITL nên là control plane

Không nên coi `clarify`, `approval` và `reject` chỉ là các intent ngang hàng với `research` hay `edit`.

Nên mô hình hóa:

```text
task intent        = research | edit | project | experiment | general
execution          = direct | tool_use | workflow | delegate
control decision   = proceed | clarify | approve | reject
```

Lý do:

- Một request `research` có thể chạy direct, tool-use hoặc workflow.
- Một request `edit` có thể hợp lệ nhưng vẫn phải `approve` trước write.
- `OOS` và `reject` là boundary/policy outcomes, không phải business department.
- `clarify` thường được quyết định bởi uncertainty + missing slots + expected value of information.

## 7. Đề xuất thiết kế cho Flux

### 7.1 Contract ở classifier

Giữ `InputClassification` là semantic classification, nhưng mở rộng theo hướng:

```text
intent             business/user intent
domains            department/capability hints
capabilities       required tools or skills
disposition        direct/tool_use/workflow/delegate/clarify/reject
topology           single/loop/sequential/parallel/hierarchical
complexity         estimated execution complexity
risk               read/propose/write/destructive
oos                in_scope/out_of_scope/uncertain
clarification      missing slots + question candidates
confidence         calibrated probability or score
evidence           non-sensitive reasons/features
```

`InputClassification` không nên tự chọn concrete agent nếu chưa qua policy/availability. Concrete routing thuộc `Selector/RoutingDecision`.

### 7.2 Tách node trong graph

Pipeline mục tiêu:

```text
Reception (outside graph)
  ↓
initializer
  ↓
classifier
  ↓
policy_gate
  ↓
selector/router
  ↓
planner
  ↓
executor
  ↓
termination
  ↓
synthesizer
  ↓
validator
```

Nếu muốn thay đổi ít nhất trong pipeline hiện tại, có thể giữ logic đang ở `turn_init` tạm thời nhưng tạo seam rõ:

```text
turn_init:
  envelope normalization
  → classify
  → policy preparation

supervisor/selector:
  routing decision
  → delegation plan
```

Bước refactor sau đó là tách `classifier` node độc lập khi cần observability hoặc retry/clarification riêng.

### 7.3 Quy tắc decision tối thiểu

```text
if oos == out_of_scope:
    reject_or_explain_scope
elif ambiguity/high uncertainty or missing_required_slots:
    clarify
elif risk in {write, destructive} and not approved:
    request_approval
elif disposition == direct:
    direct_response
elif disposition == tool_use:
    tool_loop
elif disposition in {workflow, delegate}:
    planner_then_executor
```

Các rule safety phải deterministic và được đánh giá riêng; không giao toàn bộ quyết định approval cho LLM.

## 8. Evaluation cần thiết

Không dùng một accuracy duy nhất. Tối thiểu cần:

- **Intent macro-F1**: business intent mất cân bằng.
- **Disposition accuracy**: direct/tool/workflow/delegate/clarify/reject.
- **Routing accuracy**: route đúng domain/capability.
- **OOS AUROC/FPR** hoặc OOS false-route rate.
- **Clarification utility**: task success sau clarify, unnecessary-clarification rate.
- **Approval recall**: đặc biệt write/destructive; false negative nguy hiểm hơn false positive.
- **Plan validity**: dependency, coverage, scope và budget.
- **Execution success**: task outcome, không chỉ classification.
- **Calibration/ECE**: confidence có đáng tin không.
- **Cost/latency**: token, tool calls, wall-clock và số agent.

Dataset nên có split theo phiên bản và provenance; public benchmark chỉ đo năng lực chung, không được map cưỡng ép vào taxonomy department nội bộ. Internal holdout cần redaction, gold labels, reviewer agreement và drift monitoring.

## 9. Reading order khuyến nghị

1. Anthropic — Building effective agents, để nắm workflow/routing/orchestrator-workers.
2. ReAct + Toolformer, để hiểu tool loop và action boundary.
3. Huang planning survey + Li taxonomy survey, để thiết kế planner/decomposition.
4. CLINC OOS + clarification papers, để thiết kế reject/clarify control plane.
5. LangGraph docs/source, để chuyển taxonomy thành explicit state graph.
6. AutoGen SelectorGroupChat, để so sánh dynamic speaker/agent selection.
7. Stanford CS277/CS348K và DeepLearning.AI, để học có cấu trúc và làm prototype.

## 10. Giới hạn và lưu ý license

- Paper/arXiv/ACL pages có license của publication hoặc repository riêng; không mặc nhiên được sao chép toàn văn vào codebase.
- Framework license ở trên không bao phủ model provider, dataset, plugin, tool API hay generated data.
- AutoGen docs và repository có thể có license khác nhau giữa code, documentation và examples; cần kiểm tra file LICENSE trước khi redistribute.
- Các framework là reference implementations, không phải bằng chứng rằng một pattern luôn tốt hơn pattern khác. Flux nên benchmark trên task nội bộ trước khi chọn topology mặc định.

## Sources

- [Anthropic — Building effective agents](https://www.anthropic.com/research/building-effective-agents)
- [Anthropic — Multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system)
- [ReAct](https://arxiv.org/abs/2210.03629)
- [Toolformer](https://arxiv.org/abs/2302.04761)
- [MRKL Systems](https://arxiv.org/abs/2205.00445)
- [Plan-and-Solve Prompting](https://arxiv.org/abs/2305.04091)
- [Planning survey](https://arxiv.org/abs/2402.02716)
- [LLM agent paradigms survey](https://arxiv.org/abs/2406.05804)
- [Multi-agent survey](https://arxiv.org/abs/2402.01680)
- [CLINC OOS](https://aclanthology.org/2020.emnlp-main.609/)
- [Clarification under uncertainty](https://aclanthology.org/2024.eacl-long.16/)
- [Clarify when necessary](https://aclanthology.org/2025.findings-naacl.306/)
- [Clarification dataset](https://aclanthology.org/2022.lrec-1.502/)
- [Human-agent collaboration survey](https://aclanthology.org/2026.findings-acl.1811/)
- [Stanford CS25 recordings](https://web.stanford.edu/class/cs25/recordings/)
- [Stanford CS277 Agents lecture](https://web.stanford.edu/class/cs277/assets/lectures/L2.pdf)
- [Stanford CS348K Agents lecture](https://gfxcourses.stanford.edu/cs348k/spring25content/media/llmagents/13_agents.pdf)
- [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [AutoGen SelectorGroupChat](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/selector-group-chat.html)
- [Semantic Kernel](https://github.com/microsoft/semantic-kernel)
- [CrewAI](https://github.com/crewAIInc/crewAI)
- [LlamaIndex](https://github.com/run-llama/llama_index)
- [OpenAI Agents SDK](https://github.com/openai/openai-agents-python)
