# AI Business Context Pipeline

## Mục tiêu

AI cần một context canonical duy nhất cho một user turn. Context này phải trả lời
được bốn câu hỏi business, theo đúng thứ tự:

1. User đang làm việc trong `Space` nào?
2. User đang muốn hoàn thành business objective nào?
3. Objective đó được phép dùng dữ liệu và capability nào?
4. Kết quả nào đủ bằng chứng để trả lời hoặc thay đổi dữ liệu?

`space_id` và `space_type` là scope đã được backend xác thực. Chúng không phải
request context do model, agent hoặc planner được quyền suy diễn lại.

## Pipeline chuẩn

```text
FE/BE request
    │
    ▼
1. Intake
   InputEnvelope: transport + raw/normalized messages
    │
    ▼
2. Resolve Business Context
   BusinessContext: scope + objective + work + evidence + conversation
   (một nơi duy nhất được merge và áp authority)
    │
    ├──► 3. Understand
    │     ClassificationContext (bounded projection)
    │     → ClassificationResult
    │
    ├──► 4. Select
    │     ContextPlan (budget/keys only, không cấp quyền)
    │     → RouteDecision / DelegationPlan
    │
    └──► 5. Execute
          AgentScopedContext (least-privilege projection)
          → AgentResult / Evidence / Mutation proposal
                    │
                    ▼
6. Validate & Respond
   Output guard + evidence check + user-facing response
```

Pipeline public chỉ có sáu stage trên. `ContextPlan` và
`AgentScopedContext` là các adapter nội bộ của `BusinessContext`, không phải
context mới và không được tự merge thêm dữ liệu.

## Canonical contract

`BusinessContext` là business contract của một turn, đặt ở
`shared/contracts/`. Nó gồm các vùng trách nhiệm sau:

| Vùng | Owner | Nội dung | Quyền thay đổi |
|---|---|---|---|
| `request` | API/reception | request/trace/chat/channel/stateless | Chỉ intake |
| `scope` | Backend-admitted API | `space_id`, `space_type`, `page_id`, document scope | Không downstream nào được ghi đè |
| `objective` | classifier/user | intent hint, active topic, dialogue slots, missing slots | Classifier bổ sung facts; không đổi scope |
| `workspace` | domain adapters | editor/project/experiment state | Adapter domain tương ứng |
| `evidence` | retrieval/web/library | attached sources, document IDs, external scope, grounding requirement | Capability owner |
| `conversation` | orchestrator | summary, recent turns, unresolved questions, prior decisions | Orchestrator |
| `memory` | space-memory adapter | verified durable preferences/facts | Memory curator |
| `extensions` | explicit domain adapter | namespaced, non-core values | Chỉ owner namespace |

Quy tắc quan trọng:

- `scope` là immutable value object.
- Request context từ client chỉ là input candidate; sau bước Resolve không còn
  được dùng như authority.
- Model/planner chỉ được chọn dữ liệu cần dùng, không được cấp thêm quyền.
- Agent chỉ nhận projection phù hợp với capability và read/write scope của task.
- Agent output không được mutate `BusinessContext`; nó trả về finding, evidence,
  artifact hoặc mutation proposal.

## Trách nhiệm theo package

| Package | Chịu trách nhiệm | Không được chịu trách nhiệm |
|---|---|---|
| `api/kernel/reception` | Tạo `InputEnvelope`, xác thực request schema | Chọn agent, build prompt |
| `shared/contracts` | Định nghĩa `BusinessContext` và invariant | Merge business state, I/O |
| `orchestrator/context` | Resolve canonical context, ownership, budget/projection | Domain tool logic |
| `orchestrator/pipeline/classifier` | Hiểu objective và constraints | Cấp quyền, chọn dữ liệu tùy ý |
| `orchestrator/pipeline/supervisor` | Chọn route/delegation | Rewrite scope/context |
| `agents/*` | Domain context adapter + business capability | Đọc raw envelope hoặc agent khác |
| `harness` | Governance, approval, budget, air-gap, telemetry | Suy diễn business objective |
| `prompting` | Render projection thành prompt | Đọc global raw context |

## Invariants bắt buộc

1. `BusinessContext.scope` được tạo đúng một lần từ `InputEnvelope.space`.
2. Mọi projection phải giữ `space_id` và `space_type`; thiếu một trong hai là
   invalid, không fallback sang `user`, `me`, `personal` hoặc ID project.
3. Không module nào ngoài `context/resolver` được merge request context với
   stored context.
4. `ContextPlan` chỉ chứa `required_keys`, `optional_keys`, budget và rationale;
   không chứa authorization hoặc business mutation.
5. `AgentScopedContext` phải có `agent`, `task_id`, `read_scope`, `write_scope`
   và `redacted_keys` cho audit.
6. Prompt builder chỉ nhận projection đã được chọn; không nhận `WorkflowState`
   hoặc raw `Mapping` toàn cục.
7. Context update sau classification chỉ được ghi vào vùng do producer sở hữu;
   không được ghi đè `request`, `scope` hoặc conversation authority.

## Mapping từ implementation hiện tại

| Hiện tại | Trạng thái trong thiết kế mới |
|---|---|
| `InputEnvelope` | Giữ làm intake contract |
| `SpaceContext` | Trở thành source của `BusinessContext.scope` |
| `context/resolve.py` | Canonical resolver; không phải merge helper |
| `context/ownership.py` | Duy nhất map business capability/scope → specialist owner |
| `WorkflowContext` phẳng | Chỉ còn projection nội bộ trong giai đoạn migrate; không thêm key mới |
| `ClassificationContext` | Projection bounded từ `BusinessContext` |
| `context/plan.py` + `context/planner.py` | Selector/budget policy, không phải business context |
| `context/select.py` | Agent projection adapter, kiểm tra scope + task scope |
| `request_context` trong prompt/governance | Loại bỏ dần; thay bằng typed projection |

## Migration slices

Thực hiện theo các slice độc lập, mỗi slice phải xanh trước khi sang slice tiếp:

1. Tạo typed `BusinessContext` + resolver và test authority của scope.
2. Đổi initializer dùng resolver; cấm merge trực tiếp ở node khác.
3. Đổi classifier và context planner nhận typed projection.
4. Đổi supervisor/prompting/governance nhận projection tương ứng, không đọc raw
   workflow context.
5. Đổi `AgentScopedContext` thêm read/write scope và migrate từng agent.
6. Xóa các helper đọc `request_context` trực tiếp và flattening không owner.
7. Chạy architecture gates + use-case tests cho personal/project/editor/rag/
   library/experiment/web-search.

## Tiêu chí hoàn thành

- Có đúng một resolver tạo canonical business context.
- Không còn đường đi nào để client hoặc agent ghi đè `space_id/space_type`.
- Mỗi stage có một input/output contract nhỏ, có thể test qua seam của module.
- Agent nhận ít context nhất đủ cho business task, không nhận global workflow state.
- Có thể trace từ request → objective → route → agent task → evidence → response
  bằng `request_id`, `trace_id`, `chat_id`, `task_id`.
