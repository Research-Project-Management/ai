# Audit tổ chức và đặt tên `rag_agent`

## Hệ quy chiếu

- [PEP 8](https://peps.python.org/pep-0008/) quy định module/package dùng tên ngắn, lowercase, có thể dùng underscore; tên class dùng CapWords; tên phải mô tả và nhất quán.
- [Python Packaging User Guide](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/) minh họa việc đặt code importable trong `src/`; repository hiện tại đã theo src layout.
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) nhấn mạnh naming, function length, package và circular-dependency discipline.
- [Bounded Context của Martin Fowler](https://martinfowler.com/bliki/BoundedContext.html), dựa trên DDD, khuyến nghị dùng model và vocabulary nhất quán trong từng context; không ép toàn hệ thống dùng một model cho mọi mục đích.
- [LangGraph workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) phân biệt workflow có đường đi định trước với agent có quy trình động; state, node và structured output nên phản ánh rõ các bước đó.

## Kết luận audit

### Đang đúng

```text
rag/
├── ingestion/
├── retrieval/
└── workflow/
```

Ba package này là ba nhóm business khác nhau:

- `ingestion`: đưa tài liệu vào knowledge store;
- `retrieval`: tìm, xếp hạng và đóng gói evidence;
- `workflow`: điều khiển query-to-answer của agent.

Không nên gộp ba nhóm này vào một package `rag_core`, vì khi đó tên file không còn giúp người đọc biết trách nhiệm.

### Cần chỉnh

1. `workflow/graph.py` đang vừa compile subgraph vừa làm adapter từ root `WorkflowState` sang `AgentResult`. Nên tách `graph.py` và `entrypoint.py`.
2. `workflow/nodes.py` đang chứa nhiều nhóm business: query transformation, retrieval coordination, evidence grading, answer generation và verification. Nên tách theo trách nhiệm, không theo từng hàm nhỏ.
3. `generate_answer` đang bao gồm cả verify. Nên có node `compose_answer` và node `verify_answer` riêng.
4. `supervisor_delegated` là vocabulary của orchestrator, không phải vocabulary nội bộ của RAG. Nên loại khỏi `RagState` hoặc đổi thành context trung lập.
5. `workflow/contracts.py` đang chứa config, verdict và query-transform result. Có thể giữ khi còn nhỏ, nhưng nên tách khi thêm model mới: `config.py`, `evidence.py`, `answer.py`.

## Tên node đề xuất

```text
prepare_query
retrieve_evidence
evaluate_evidence
compose_answer
verify_answer
```

Lý do dùng động từ + object:

- `prepare_query`: chuẩn hóa query và tạo search queries;
- `retrieve_evidence`: gọi retrieval engine và chuẩn hóa passages;
- `evaluate_evidence`: quyết định evidence đủ, retry hay abstain;
- `compose_answer`: tạo draft answer từ evidence;
- `verify_answer`: kiểm tra citation/faithfulness và phát hành answer cuối.

Không dùng các tên sau:

- `transform_query`: đúng kỹ thuật nhưng không nói rõ mục đích business;
- `evaluate_crag`: CRAG là tên implementation/pattern, không phải trách nhiệm;
- `generate_answer`: không thể hiện draft hay final;
- `grader`: tên vai trò kỹ thuật; `evaluate_evidence` rõ hơn;
- `verifier`: quá chung; `verify_answer` thể hiện đối tượng được kiểm tra.

## Cấu trúc đích, mức vừa phải

```text
rag/
├── module.py
├── ingestion/
│   ├── contracts.py
│   ├── pipeline.py
│   ├── parsers.py
│   └── ...
├── retrieval/
│   ├── contracts.py
│   ├── engine.py
│   ├── reranker.py
│   ├── fusion.py
│   └── ...
└── workflow/
    ├── graph.py
    ├── entrypoint.py
    ├── state.py
    ├── config.py
    ├── contracts.py
    ├── prompts.py
    └── nodes/
        ├── query.py
        ├── retrieval.py
        ├── evidence.py
        ├── answer.py
        └── verification.py
```

`module.py` là composition root của RAG. `entrypoint.py` là seam với shared orchestrator. `graph.py` chỉ compile graph. Các file trong `nodes/` là implementation nội bộ của workflow, không phải agent riêng.

## Quy tắc đặt tên

| Loại | Quy tắc | Ví dụ |
| --- | --- | --- |
| package | lowercase, domain noun | `ingestion`, `retrieval`, `workflow` |
| module | lowercase, một trách nhiệm | `reranker.py`, `response_cache.py` |
| class/model | CapWords, tên domain | `RetrievalQuery`, `EvidenceAssessment` |
| protocol | tên capability/role, không bắt buộc `Protocol` suffix | `Reranker`, `AnswerVerifier` |
| function | verb + object | `retrieve_evidence`, `verify_answer` |
| state field | domain noun hoặc trạng thái rõ nghĩa | `retrieval_evidence`, `verification_status` |
| config | capability + `Config` | `RetrievalConfig`, `VerificationConfig` |
| result | action/domain + `Result` | `EvidenceAssessment`, `AnswerVerification` |

## Phán quyết

Không cần thiết kế lại toàn bộ RAG. Cấu trúc domain cấp cao đang đúng. Cần một refactor nội bộ có kiểm soát:

1. tách adapter khỏi graph compiler;
2. tách `nodes.py` theo năm trách nhiệm;
3. đổi tên node theo business responsibility;
4. loại vocabulary của supervisor khỏi RAG state;
5. giữ `ingestion` và `retrieval` như hiện tại, chỉ đổi tên khi tên hiện tại thực sự không mô tả đúng trách nhiệm.
