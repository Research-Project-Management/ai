# Thiết kế một agent bên trong hệ thống multi-agent

## Phạm vi

Tài liệu này khảo sát các nguồn học thuật và tài liệu framework để trả lời một câu hỏi hẹp: **một agent chuyên biệt bên trong multi-agent nên có những phần nào, ranh giới ở đâu, và đánh giá bằng gì?**

Không coi `agent` là một LLM đơn lẻ. Trong các nguồn được khảo sát, agent thường là sự kết hợp của vai trò/nhiệm vụ, trạng thái hoặc bộ nhớ, khả năng hành động bằng tool, quy trình ra quyết định, và cơ chế kiểm tra kết quả.

## Nguồn học thuật chính

| Nguồn | Đóng góp nên tham khảo | Áp dụng vào agent của Flux |
| --- | --- | --- |
| [A Survey on Large Language Model based Autonomous Agents](https://arxiv.org/abs/2308.11432) | Survey xây dựng khung thống nhất và tổng hợp cách xây dựng, ứng dụng, đánh giá agent. | Dùng làm khung đọc tổng quan: agent không chỉ là prompt; phải xét construction, execution và evaluation. |
| [The Rise and Potential of Large Language Model Based Agents: A Survey](https://arxiv.org/abs/2309.07864) | Tách agent thành ba nhóm lớn: brain, perception, action; bao phủ single-agent, multi-agent và human-agent. | Ánh xạ `brain` vào reasoning/planning, `perception` vào context/retrieval, `action` vào tools/executor. |
| [ReAct](https://arxiv.org/abs/2210.03629) | Xen kẽ reasoning và action; action lấy thêm thông tin từ môi trường, reasoning cập nhật kế hoạch và xử lý ngoại lệ. | Là nền tảng cho vòng `decide -> retrieve/tool -> inspect -> continue/finish`; không cho LLM trả lời một lần không có bằng chứng. |
| [AutoGen](https://arxiv.org/abs/2308.08155) | Agent có thể tùy biến, giao tiếp, kết hợp LLM, human input và tools; hành vi tương tác được lập trình bằng message/code. | Xác định rõ message/task/result contract giữa agent với orchestrator; không truyền state nội bộ tùy tiện. |
| [CAMEL](https://arxiv.org/abs/2303.17760) | Role-playing và inception prompting để giữ agent theo vai trò và mục tiêu trong hợp tác tự động. | `rag_agent` phải có mission, scope và quyền hạn rõ; role không chỉ là chuỗi mô tả trong system prompt. |
| [MetaGPT](https://arxiv.org/abs/2308.00352) | Mã hóa Standardized Operating Procedures; chia vai trò và kiểm tra artifact trung gian để giảm lỗi dây chuyền. | Agent cần workflow/SOP hữu hạn và artifact có schema; không để mọi hành vi nằm trong một agent loop tự do. |
| [Reflexion](https://arxiv.org/abs/2303.11366) | Dùng feedback bằng ngôn ngữ và episodic memory để cải thiện các lần thử sau mà không cập nhật trọng số. | Tách feedback/evaluation khỏi câu trả lời; chỉ thêm memory khi có policy lưu, truy xuất và giới hạn rõ. |
| [AgentBench](https://arxiv.org/abs/2308.03688) | Đánh giá agent trong nhiều môi trường tương tác; chỉ ra long-horizon reasoning, decision-making và instruction following là điểm yếu phổ biến. | Test agent theo task matrix, success criteria, latency/cost và failure categories; không đánh giá chỉ bằng vài câu trả lời đẹp. |

## Nguồn triển khai mã nguồn mở

| Nguồn | Pattern quan trọng |
| --- | --- |
| [LangChain Multi-agent](https://docs.langchain.com/oss/python/langchain/multi-agent) | Phân biệt subagents, handoffs, skills, router và custom workflow; nhấn mạnh context engineering và trade-off model calls/tokens/latency. |
| [LangGraph Workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) | Phân biệt workflow có đường đi định trước với agent có quy trình/tool usage động; state, structured output, tool calling và gate là các primitive rõ ràng. |
| [AutoGen Agents](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/tutorial/agents.html) | Một agent có tên, mô tả, `run`, result; agent có state và có thể sử dụng tools. Tài liệu cũng cảnh báo `AssistantAgent` là kitchen-sink agent cho prototype. |
| [CrewAI Agents](https://docs.crewai.com/en/concepts/agents) và [Tasks](https://docs.crewai.com/en/concepts/tasks) | Tách agent identity/capability khỏi task assignment và expected output; agent có role, goal, tools, memory và quyền delegate. |

## Kết luận thiết kế cho `rag_agent`

Đối với hệ thống của bạn, nên xem `rag_agent` là **một bounded specialist workflow** được orchestrator gọi, không phải một mini-orchestrator thứ hai và cũng không phải một LLM tự do.

```text
external task contract
        |
        v
receive_task
        |
        v
understand_query
        |
        v
retrieve_evidence  --->  retry_or_abstain
        |
        v
assess_evidence
        |
        v
compose_answer
        |
        v
verify_answer
        |
        v
typed agent result
```

### Bảy trách nhiệm nên có

1. **Identity and scope**: agent phục vụ loại nhiệm vụ nào, không phục vụ loại nào.
2. **Input normalization**: nhận task từ orchestrator và chuyển thành query nội bộ.
3. **Evidence acquisition**: gọi retriever/tool với giới hạn và schema.
4. **Evidence assessment**: kiểm tra đủ, liên quan, mâu thuẫn và provenance.
5. **Answer composition**: tạo câu trả lời từ evidence, không tự bổ sung ngoài scope.
6. **Answer verification**: kiểm tra citation, claim support, completion và abstention.
7. **Result publication**: trả `AgentResult` chuẩn hóa; không trả state nội bộ hoặc raw message history.

`receive_task`, `retrieve_evidence`, `assess_evidence`, `compose_answer`, `verify_answer` có thể là node nội bộ của agent. Chúng không tự động trở thành các agent khác. Node chỉ là một bước xử lý có input/output/state transition rõ ràng.

## Boundary với orchestrator

Orchestrator quyết định **có gọi agent nào, giao task gì, ghép kết quả ra sao và kết thúc turn thế nào**. `rag_agent` quyết định **cách giải bài toán retrieval trong phạm vi của nó**.

Contract tối thiểu ở biên:

```text
Orchestrator -> AgentTaskAssignment
Agent        -> AgentResult
```

Nội bộ agent có thể có state riêng như `RagWorkflowState`, `RetrievalQuery`, `RetrievedPassage` và `EvidenceAssessment`. Các type này không nên bị đẩy lên shared contract nếu orchestrator không cần biết chúng.

## Tiêu chí “hiệu quả” cần đo

- task success / answer correctness;
- citation or evidence support rate;
- abstention precision khi không đủ evidence;
- tool/retrieval success rate;
- số lần LLM call và tổng token;
- latency p50/p95;
- failure theo nhóm: routing, retrieval, synthesis, verification, timeout;
- tính tái lập qua trace và typed intermediate artifacts.

## Thứ tự đọc đề xuất

1. ReAct — hiểu agent loop.
2. Hai survey — dựng vocabulary và khung thành phần.
3. MetaGPT — hiểu SOP và artifact trung gian.
4. AutoGen — hiểu message, state và tool trong multi-agent.
5. LangGraph — đối chiếu workflow/agent/state/node ở cấp triển khai.
6. AgentBench — thiết kế test và failure taxonomy.
7. Reflexion — chỉ đọc sau khi agent cơ bản đã có feedback/evaluation ổn định.

## Nguyên tắc không nên sao chép máy móc

- Không thêm planner LLM vào mọi agent nếu workflow đã cố định.
- Không biến mỗi node thành một agent.
- Không dùng memory chỉ vì framework có hỗ trợ; phải có policy lưu/truy xuất và tiêu chí đo.
- Không coi role prompt là contract.
- Không coi một câu trả lời đúng là bằng chứng agent đáng tin; cần test tool, citation, timeout, retry và abstention.

## Đối chiếu bộ khung agent với framework mã nguồn mở

Không có một chuẩn thư mục duy nhất cho mọi framework. Tuy vậy, các primitive lặp lại trong nhiều nguồn là:

| Primitive | Bằng chứng từ nguồn | Kết luận thiết kế có thể dùng chung |
| --- | --- | --- |
| Identity/instructions | OpenAI Agents SDK có `name`, instructions, model, tools, handoffs và guardrails; AutoGen có `name`, `description`, `run` và result. | Agent phải có profile/identity và interface runtime rõ ràng. |
| Tools/actions | OpenAI SDK mô tả agent được trang bị tools; AutoGen `AssistantAgent` có tools; CrewAI tách tools khỏi agent role/goal. | Tools là capability được inject, không nằm lẫn trong orchestrator. |
| Context/state | LangGraph mô tả state và structured output; AutoGen agent có state và message history. | Agent cần state/context policy; không truyền toàn bộ root state cho agent. |
| Workflow/loop | LangGraph phân biệt workflow cố định và agent động; OpenAI Runner chạy loop input → output/handoff/tool → chạy tiếp. | Agent có execution workflow/runner, nhưng không bắt buộc planner LLM. |
| Verification/guardrails | OpenAI SDK tách input guardrails, output guardrails và tool guardrails; guardrail có thể chặn execution bằng tripwire. | Verification và guardrails là trách nhiệm riêng, không ẩn trong prompt. |
| Termination/budget | AutoGen có max-message, token, timeout, handoff và external termination; OpenAI Runner có max turns. | Runtime phải có termination/budget độc lập với reasoning. |
| Observability | OpenAI quickstart nêu trace viewer; CrewAI docs có tracing/observability integrations. | Trace/metrics là lớp vận hành của agent, không phải business tool. |
| Multi-agent relation | OpenAI SDK phân biệt manager-as-tools và handoffs; LangChain phân biệt subagents, handoffs, router, custom workflow. | Agent contract phải độc lập với pattern orchestrator chọn để gọi nó. |

## Bộ khung tối thiểu được chứng minh bởi các nguồn

Từ các primitive trên, bộ khung dùng chung nên là **6 nhóm bắt buộc**, không phải 12 thư mục bắt buộc:

```text
agent/
├── profile/       # identity, scope, capabilities
├── contract/      # task input, result output
├── context/       # context/state policy
├── workflow/      # loop/graph/nodes
├── capabilities/  # tools, retrieval, domain actions
└── runtime/       # guardrails, termination, budget, tracing
```

`memory`, `knowledge`, `verification` không phải lúc nào cũng cần thành package cấp một:

- retrieval có thể là capability trong `capabilities/`;
- memory có thể là một adapter trong `context/`;
- verification/guardrails thuộc `runtime/` nếu dùng chung, hoặc nằm trong `workflow/` nếu là logic domain đặc thù.

Đây là kết luận tổng hợp từ các framework trên, không phải tên gọi bắt buộc của một framework cụ thể. Điểm cần giữ là **mỗi nhóm có một trách nhiệm và một interface**, không phải tạo đủ thư mục cho đẹp.

## Áp dụng vào Flux

`ai/shared/` nên chứa runtime primitive và contract generic. `ai/agents/<name>/` chứa profile, workflow và capabilities domain-specific. `ai/orchestrator/` chỉ chọn pattern gọi agent, giao task, nhận result và tổng hợp. `ai/composition/` lắp dependency và đăng ký agent.

Vì vậy, không nên copy nguyên cấu trúc OpenAI Agents SDK, AutoGen, CrewAI hay LangGraph. Nên copy các interface/primitive mà các nguồn cùng chứng minh: identity, task/result, context/state, tools, loop/termination, guardrails và tracing.
