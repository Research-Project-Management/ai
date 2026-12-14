# Production Multi-Agent Orchestrator Readiness Survey

Ngày khảo sát: 2026-12-13
Phạm vi: production orchestration cho hệ thống nhiều agent, observability/evaluation, quản trị rủi ro, và benchmark khoa học. Các liên kết dưới đây ưu tiên tài liệu chính thức hoặc paper gốc.

## Executive findings

Một orchestrator production-ready không chỉ là router giữa các LLM. Nó cần một runtime có trạng thái bền vững và resume được, ranh giới side effect rõ ràng, retry/idempotency, human approval cho hành động rủi ro, trace xuyên suốt handoff/tool/retrieval, đánh giá offline lẫn production, và quy trình quản trị rủi ro có thể audit. LangGraph cung cấp các primitive ở cấp graph; Temporal cung cấp durable workflow execution; hai lớp này giải quyết các vấn đề gần nhau nhưng không thay thế nhau hoàn toàn.

Các benchmark hiện có cho thấy cần đo cả task success và hành vi phối hợp/chi phí/độ bền qua nhiều bước. Không nên dùng một điểm cuối hoặc LLM-as-judge đơn lẻ làm release gate.

## Findings từ nguồn primary

### LangGraph: graph state, pause/resume, và deployment

- Persistence dùng **checkpointer** cho snapshot state theo thread, còn **store** cho dữ liệu ứng dụng xuyên thread; các use case được nêu gồm conversation continuity, human-in-the-loop, time travel và fault tolerance. [LangGraph Persistence](https://langchain-ai.github.io/langgraph/concepts/persistence/)
- `interrupt()` dừng graph, lưu state và chờ input bên ngoài; resume phải dùng cùng `thread_id`. Tài liệu production yêu cầu persistent/durable checkpointer. [LangGraph Interrupts](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/)
- Khi resume, node chạy lại từ đầu. Side effect trước interrupt vì vậy phải idempotent hoặc được tách ra/sắp xếp sau approval; đây là một failure mode quan trọng cho tool có mutation. [LangGraph Interrupt rules](https://langchain-ai.github.io/langgraph/concepts/human_in_the_loop/)
- LangGraph deployment docs nêu durable execution, streaming và horizontal scaling là các năng lực runtime production của Agent Server. Đây là claim về capability của nền tảng, không phải bằng chứng rằng một ứng dụng cụ thể đã đạt SLO. [Deployment options](https://langchain-ai.github.io/langgraph/concepts/deployment_options/)

**Đánh giá:** LangGraph phù hợp làm stateful graph/orchestration layer và HITL boundary. Cần kiểm chứng riêng độ bền của checkpointer, duplicate side effects, schema/version migration, và behavior khi worker chết giữa node.

### Temporal: durable execution, replay, activities và retry

- Temporal ghi lại các bước workflow trong Event History; worker khác có thể replay để khôi phục state và không chạy lại các bước đã hoàn thành. [Durable Execution](https://docs.temporal.io/durable-execution)
- Activity là nơi dành cho thao tác dễ fail hoặc không deterministic (API calls, LLM invocations); Activity có retry policy, còn workflow phải deterministic để replay. [Retry Policies](https://docs.temporal.io/encyclopedia/retry-policies) và [Activity Execution](https://docs.temporal.io/activity-execution)
- Activity mặc định retry với exponential backoff; production vẫn phải đặt max attempts/timeouts và phân biệt transient, permanent, và negative business result. [Durable Execution](https://docs.temporal.io/durable-execution)
- Signal/Update/Timer tạo event làm workflow tiến triển; đây là primitive tự nhiên cho approval, webhook, callback, và resume dài hạn. [Tasks](https://docs.temporal.io/tasks)

**Đánh giá:** Temporal là ứng viên mạnh cho workflow durability và operational recovery. LLM/tool calls nên là Activities với timeout, retry classification, idempotency key và compensation. Không được retry cả workflow mù quáng; retry phải ở boundary có thể kiểm soát.

### OpenTelemetry GenAI semantic conventions

- Các operation name chuẩn hiện gồm `invoke_agent`, `invoke_workflow`, `execute_tool`, `chat`, và `embeddings`; đây là vocabulary để correlate graph/agent/tool/model spans. [GenAI attributes](https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/)
- Convention định nghĩa/khuyến nghị provider, request/response model, token usage, tool type, workflow name, input/output messages và retrieval data. Input/output messages có thể chứa PII; tài liệu cảnh báo cần cơ chế filter/truncate. [GenAI attributes](https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/)
- Semantic-convention guidance yêu cầu chọn operation name, ghi target/result phù hợp, chỉ đánh dấu attribute là required khi luôn có, và coi dữ liệu verbose/sensitive là opt-in. [How to write conventions](https://opentelemetry.io/docs/specs/semconv/how-to-write-conventions/)

**Đánh giá:** Trace contract tối thiểu nên có root workflow/agent span, child handoff/tool/retrieval/model spans, correlation/run/thread IDs, model/provider, token counts, latency, status/error, retry attempt, và policy/approval outcome. Nội dung prompt/tool output chỉ capture có kiểm soát, redaction và retention rõ ràng.

### NIST AI RMF

- AI RMF tổ chức quản trị rủi ro qua bốn function: **Govern, Map, Measure, Manage**. Playbook đưa ra actions gợi ý cho từng subcategory nhưng không phải checklist bắt buộc. [NIST AI RMF Playbook](https://airc.nist.gov/airmf-resources/playbook/) và [AI RMF Core](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/)
- GenAI Profile nhấn mạnh khó quy attribution cho một thành phần khi hệ thống gồm nhiều third-party components; orchestrator cần inventory/dependency map và audit trail theo model, tool, agent, data source. [NIST GenAI Profile](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)

**Đánh giá:** Với multi-agent, Govern phải sở hữu risk tolerance, roles, change approval và incident process; Map phải mô tả agent/tool/data flow và hành động không thể đảo ngược; Measure phải có quality/safety/reliability metrics; Manage phải có guardrail, HITL, rollback/kill switch, incident response và decommissioning.

### MLflow, Arize Phoenix và evaluation

- MLflow Tracing mô hình hóa mỗi run thành nested trace gồm LLM call, tool call, retrieval và handoff, cùng input/output/latency/token usage; MLflow hỗ trợ production tracing qua lightweight client và shared tracking server. [MLflow Agent Tracing](https://mlflow.org/agent-tracing/) và [Production tracing](https://mlflow.org/docs/latest/genai/tracing/prod-tracing)
- MLflow evaluation yêu cầu dataset/expectations, scorer và predict function; tài liệu khuyến nghị dùng cả offline dataset để regression và production traces để phát hiện failure thực tế. [LLM and Agent Evaluation](https://www.mlflow.org/docs/latest/llms/llm-evaluate/index.html)
- Phoenix là open-source observability/evaluation tool dùng OpenTelemetry và OpenInference instrumentation; đây là một phương án tương đương nếu muốn backend chuyên AI tracing. [Arize Phoenix docs](https://arize.com/docs/phoenix/)

**Đánh giá:** Observability phải phục vụ cả debugging và release gate. Trace sampling không được làm mất toàn bộ failed/slow/high-risk runs; scorer phải có calibration với human labels, và production sampling phải bảo vệ PII/cost.

## Production readiness gates

Đề xuất coi các mục sau là gates bắt buộc trước production (pass/fail evidence, không chỉ assertion):

1. **Durability & recovery:** persistent checkpoint/event history; resume sau process/worker/DB restart; bounded retention; migration/version compatibility; test crash ở từng boundary.
2. **Determinism & side effects:** mọi LLM/API/tool call nằm ở boundary retryable; mutation có idempotency key/deduplication; compensation hoặc rollback cho workflow không thể đảo ngược; interrupt-resume không tạo duplicate.
3. **Failure policy:** timeout, cancellation, retry with backoff/jitter, max attempts, non-retryable classification, circuit breaker/rate limit; dead-letter/manual recovery path; rõ SLA cho stuck runs.
4. **Safety & authorization:** least-privilege tool credentials, tenant isolation, schema validation, prompt/tool injection defenses, egress policy, approval trước hành động high-impact, kill switch và audit log bất biến.
5. **Observability:** OTel-compatible trace graph với workflow/agent/handoff/tool/model/retrieval spans; correlation IDs; latency, tokens/cost, retries, errors, queue depth, stuck/abandoned runs; redaction/retention/access controls.
6. **Quality release gate:** versioned golden set, adversarial/safety set, task success, tool-call correctness, citation/grounding, refusal/approval correctness, p95 latency, cost/run, retry/duplicate rate; confidence intervals và regression threshold; human review mẫu.
7. **Operations:** SLO/alert/runbook, capacity/load test, backpressure, graceful degradation, model/provider failover policy, canary/rollback, incident drills và ownership.
8. **Governance:** system card/runbook, data/model/tool inventory, risk assessment theo Govern/Map/Measure/Manage, change approval và periodic review.

## Paper/benchmark evaluation gates

Một paper về multi-agent orchestration nên báo cáo tối thiểu:

- **Task and environment:** task definition, state/action/tool API, termination, oracle/verifier, contamination controls, train/dev/test split, seed và versioned code/data.
- **Baselines and ablations:** single-agent/centralized baseline, alternative topologies, no-memory/no-tool/no-HITL ablations, cùng model budget và tool budget.
- **Outcome metrics:** task success/pass rate với verifier; milestone completion; quality/correctness; collaboration quality; failure rate; token/API cost; wall-clock latency; number of turns/tool calls; recovery after injected failure.
- **Statistical validity:** nhiều seeds/runs, confidence intervals hoặc bootstrap, paired comparisons khi phù hợp, failure taxonomy, và phân tích variance giữa topology/model/provider.
- **Reproducibility:** exact prompts/system policies, model snapshot/date, temperature, max steps, tool implementations, hardware/concurrency, code/data/license, raw per-run results và evaluator prompts.
- **Evaluator validity:** human agreement/calibration cho judge, judge bias checks, blinded evaluation, không chỉ báo cáo aggregate LLM-as-judge.

Hai benchmark primary hữu ích để tham chiếu nhưng không nên coi là production certification:

- **AgentBench** đánh giá agent trong 8 môi trường, multi-turn và open-ended, tập trung reasoning/decision-making và failure modes. [Paper](https://arxiv.org/abs/2308.03688) · [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/file/e9df36b21ff4ee211a8b71ee8b7e9f57-Paper-Conference.pdf)
- **MultiAgentBench** tập trung collaboration/competition, milestone-based KPI, và so sánh star/chain/tree/graph protocols cùng cognitive planning. [ACL 2025 paper](https://aclanthology.org/2025.acl-long.421/)

Khoảng trống còn lại: benchmark phổ biến chưa đủ đo durable execution, crash recovery, exactly-once/idempotency, security policy, human approval latency, observability completeness, và economics ở tải production. Đây nên là phần đánh giá riêng của hệ thống.

## Implications for this repository

- Tách rõ **graph orchestration state** khỏi **business/domain data**; mọi resume phải có stable run/thread identity và versioned state schema.
- Chuẩn hóa trace vocabulary theo OTel ngay tại các boundary orchestration, agent handoff, tool, retrieval và model; mặc định không log raw prompt/output nếu chưa có redaction/retention policy.
- Biến failure injection, duplicate prevention, stuck-run recovery, approval/resume, và evaluator regression thành test/eval suites trước khi gọi production-ready.
- Dùng benchmark paper để chọn metric và thiết kế ablation; dùng production gates ở trên để quyết định deploy. Hai loại evidence trả lời hai câu hỏi khác nhau: “có cải thiện trong điều kiện thí nghiệm không?” và “có vận hành an toàn, phục hồi được ngoài production không?”.

## Source quality notes

- LangGraph/Temporal/OTel/NIST/MLflow/Arize links là first-party documentation/specification.
- AgentBench và MultiAgentBench là paper/venue links của công trình gốc; chúng cung cấp phương pháp và benchmark, không phải guarantee về độ tin cậy production.
- Tài liệu OTel GenAI semantic conventions hiện có stability/deprecation caveats; nên pin version và kiểm tra lại trước khi đưa attribute vào compatibility contract.
