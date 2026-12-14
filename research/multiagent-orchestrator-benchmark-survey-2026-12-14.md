# Benchmark survey cho orchestrator và multi-agent

Ngày khảo sát: 2026-12-14

## Kết luận

Không nên dùng một benchmark duy nhất để kết luận kiến trúc orchestrator tốt. Cần đo theo các lớp độc lập: classification/routing, tool execution, workflow completion, coordination topology, reliability và cost/latency. Benchmark công khai dùng để kiểm tra năng lực nền; taxonomy agent và các workflow nghiên cứu thật của Flux vẫn phải có tập internal holdout riêng.

## Dataset/benchmark nên dùng

| Benchmark | Đo chính | Giá trị cho Flux | Ưu tiên |
|---|---|---|---|
| [CLINC OOS](https://aclanthology.org/2020.emnlp-main.609/) | Intent và out-of-scope detection | Đo false-route, abstention, clarification và calibration của Reception/Classification | Đã có; tiếp tục dùng |
| [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) | Fine-grained intent classification | Kiểm tra phân biệt intent gần nhau, nhưng không dùng label làm department | Cao |
| [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) | Multilingual intent + slot | Kiểm tra tiếng Việt/đa ngôn ngữ và slot-aware routing | Cao |
| [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) | Function/tool calling, multi-turn và agentic tool use | Đo schema adherence, đúng tool/argument, parallel/multi-call và không gọi tool khi không cần | Cao |
| [ToolSandbox](https://github.com/apple/ToolSandbox) | Stateful, conversational, interactive tool use | Đo state transition, dependency giữa tools và kết quả cuối thay vì chỉ khớp trajectory | Cao |
| [τ-bench](https://github.com/sierra-research/tau-bench) | Tool-agent-user interaction trong workflow nhiều lượt | Đo policy adherence, user interaction và end-state trong domain mô phỏng | Trung bình-cao |
| [MultiAgentBench/MARBLE](https://github.com/ulab-uiuc/MARBLE) | Collaboration/competition của nhiều agent | So sánh star, chain, tree, graph; milestone completion và coordination quality | Cao nhất cho kiến trúc |
| [GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA) | General assistant: reasoning, browsing, files, tools | Đo end-to-end research assistant; không đủ để chẩn đoán riêng orchestrator | Sau khi core ổn |
| [WebArena](https://github.com/web-arena-x/webarena) + [BrowserGym](https://github.com/ServiceNow/BrowserGym) | Web workflow có môi trường thực thi | Đo browser/web research workflow và task completion; chi phí vận hành cao | Giai đoạn sau |
| [AgentBench](https://github.com/THUDM/AgentBench) | Nhiều môi trường agent, multi-turn | So sánh năng lực agent tổng quát; phù hợp external comparison hơn là tuning nhanh | Tham khảo |

BFCL mô tả rõ việc đánh giá function calling từ single-turn tới multi-turn/agentic; ToolSandbox bổ sung stateful interaction; MultiAgentBench là lựa chọn trực tiếp nhất cho câu hỏi “topology nào phù hợp”. [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html), [ToolSandbox paper](https://aclanthology.org/2025.naacl-findings.65/), [MultiAgentBench paper](https://aclanthology.org/2025.acl-long.421/)

## Dataset nào trả lời câu hỏi nào?

| Câu hỏi thiết kế | Benchmark/metric |
|---|---|
| Input có vào đúng intent/domain không? | CLINC OOS, BANKING77, MASSIVE; macro-F1, OOS recall, ECE |
| Có chọn đúng agent/tool và tham số không? | BFCL; tool/argument exact match, invalid-call rate, abstention |
| Context và state có được giữ qua nhiều lượt không? | ToolSandbox, τ-bench; end-state success, state consistency, recovery |
| Sequential/parallel/tree/graph topology nào tốt hơn? | MultiAgentBench; milestone success, coordination quality, message count, duplicate work |
| Nhiều agent có thực sự đáng dùng hơn một agent không? | Internal task set + ablation solo vs multi-agent; quality delta / cost delta |
| Research workflow end-to-end có hoàn thành không? | GAIA, WebArena/BrowserGym, internal paper-task set |
| Runtime có chịu lỗi, retry, worker restart không? | Không có public dataset đủ phù hợp; dùng fault-injection scenarios và trace-based evaluator nội bộ |

## Kế hoạch đo phù hợp nhất cho Flux

### Giai đoạn 1: benchmark rẻ, quyết định nhanh

Giữ nguyên rule baseline hiện có và chạy cùng một test matrix cho ba cấu hình:

1. rule-only;
2. LLM semantic classifier + policy gate;
3. hybrid hiện tại.

Chạy CLINC OOS, BANKING77/MASSIVE sample, `classification_baseline`, `internal_routing_cases` và các case write/destructive. Báo cáo intent/domain accuracy, OOS false-route, approval recall, clarification precision, ECE, p50/p95 latency và chi phí.

### Giai đoạn 2: đo kiến trúc orchestrator

Dùng một tập workflow nội bộ có gold end-state, mỗi workflow chạy với:

- single agent;
- supervisor → specialist;
- coordinator → specialists;
- sequential, parallel và review-loop;
- cùng model, prompt, budget và seed.

Đo task success, milestone success, số lượt gọi LLM, số message giữa agent, duplicate work, handoff failure, retry/recovery, latency và cost. Chỉ giữ multi-agent nếu quality tăng đủ lớn so với single-agent sau khi tính cost/latency.

Sau đó chạy một subset MARBLE để có đối chiếu với benchmark công khai về topology; không suy ra production readiness chỉ từ score benchmark.

### Giai đoạn 3: research assistant end-to-end

Chọn một subset nhỏ GAIA/BrowserGym hoặc tạo 30–50 workflow nghiên cứu có giấy phép và gold rubric: tìm paper, lọc nguồn, trích xuất claim, lập outline, viết bản nháp, kiểm tra citation và sửa theo feedback. Chạy 3–5 repetitions/configuration và giữ holdout không dùng để chỉnh prompt.

## Điều chỉnh nên làm ngay

1. Không tải toàn bộ benchmark lớn ngay. Bắt đầu bằng 50–100 mẫu stratified cho mỗi slice để phát hiện lỗi architecture nhanh.
2. Thêm `architecture_variant`, `topology`, `agent_count`, `seed`, `model_id`, `prompt_version`, `task_success`, `milestone_success`, `tool_calls`, `handoffs`, `retries`, `latency_ms`, `cost` vào evaluation record.
3. Tách `model quality` khỏi `orchestrator quality`: cùng model và cùng task phải có ablation solo/multi-agent.
4. Dùng deterministic checks cho tool schema, state và end-state; chỉ dùng LLM judge cho rubric mở và phải báo cáo judge model/agreement.
5. Pin dataset revision, license, hash, prompt version và environment trong manifest; không crawl web tự do làm benchmark production.

## Đối chiếu với trạng thái hiện tại

Flux đã có CLINC OOS/public classification, classification baseline, internal routing, calibration và live semantic smoke. Phần còn thiếu để đo kiến trúc là benchmark ablation end-to-end: cùng task chạy single-agent so với supervisor/coordinator, có topology và cost/latency/recovery metrics. Vì vậy bước tiếp theo hiệu quả nhất không phải viết thêm prompt ngay, mà là xây `architecture evaluation matrix` nhỏ và chạy MARBLE subset + internal research workflows.

## Nguồn chính

- [BFCL leaderboard and methodology](https://gorilla.cs.berkeley.edu/leaderboard.html)
- [ToolSandbox paper](https://aclanthology.org/2025.naacl-findings.65/)
- [MultiAgentBench paper](https://aclanthology.org/2025.acl-long.421/)
- [GAIA paper and project](https://ai.meta.com/research/publications/gaia-a-benchmark-for-general-ai-assistants)
- [WebArena repository](https://github.com/web-arena-x/webarena)
- [BrowserGym repository](https://github.com/ServiceNow/BrowserGym)
- [AgentBench repository](https://github.com/THUDM/AgentBench)
