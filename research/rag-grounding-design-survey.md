# RAG grounding design survey

## Phạm vi

Khảo sát vị trí thiết kế cho quan hệ `claim -> evidence -> citation` trong RAG
khoa học. Tài liệu này phân biệt kết quả có nguồn với quyết định tổ chức nội
bộ của Flux.

## Các hệ quy chiếu

| Hệ quy chiếu | Điều nguồn xác nhận | Hệ quả cho Flux |
|---|---|---|
| Provenance chuẩn | W3C PROV phân biệt entity, activity và agent; provenance mô tả nguồn gốc và trách nhiệm tạo ra dữ liệu. | Evidence không nên bị đồng nhất với citation; cần giữ nguồn gốc và quan hệ dẫn xuất. |
| Scientific QA | PaperQA xử lý hỏi đáp trên tài liệu khoa học với evidence và citation theo trang. | RAG cần giữ vị trí nguồn đủ chi tiết để truy ngược. |
| Citation evaluation | ALCE tách answer correctness khỏi citation quality và đánh giá citation correctness/quality. | Có citation không đồng nghĩa claim đã được hỗ trợ. Cần biểu diễn quan hệ claim-evidence để kiểm tra. |
| OSS RAG implementation | LlamaIndex CitationQueryEngine tạo citation source nodes, giữ metadata và dùng source nodes cho câu trả lời có citation. | Evidence/source node là dữ liệu nội bộ; citation là projection cho output. |
| Harness/runtime | DeepSeek Harness tách workflow contract, runtime engine, run/result và lifecycle; workflow không bị đồng nhất với agent loop. | Mô hình grounding không nên đặt trong workflow graph hoặc runtime; workflow chỉ gọi nó. |
| Flux hiện tại | `shared` độc lập với `agents`; RAG sở hữu retrieval và verification; `shared/citations.py` là transport contract. | Mô hình scientific grounding thuộc RAG; citation transport hiện có thể tiếp tục ở shared. |

## Kết luận được hỗ trợ bởi các nguồn

Các nguồn không áp đặt một đường dẫn thư mục cụ thể. Tuy nhiên, chúng nhất
quán ở các điểm sau:

```text
claim       = mệnh đề cần kiểm chứng
evidence    = nội dung/nguồn dùng để kiểm chứng
citation    = tham chiếu hiển thị hoặc truy ngược tới evidence
```

Vì vậy không nên gộp ba khái niệm thành một object. Cũng không nên coi việc có
citation là bằng chứng rằng claim đã được hỗ trợ.

## Vị trí thiết kế đề xuất cho Flux

Đây là quyết định tổ chức nội bộ dựa trên các ranh giới hiện có, không phải
quy định trực tiếp của các nguồn:

```text
ai/src/ai/agents/rag/grounding/
```

Phân hệ này thuộc RAG vì `claim`, `evidence` và quan hệ hỗ trợ là nghiệp vụ
grounding khoa học, không phải contract chung của mọi agent.

```text
rag/grounding/
  models.py    # Claim, Evidence, Support, SourceLocator
  policy.py    # supported/partial/contradicted/insufficient
  mapper.py    # Evidence -> shared CitationItem
```

`workflow` chỉ điều phối việc tạo và kiểm tra các bản ghi grounding:

```text
retrieve -> evidence candidates
answer   -> claims + draft answer
verify   -> claim/evidence support + decision
mapper   -> user-facing citations
```

## Điều chưa được phép kết luận

- Chưa có nguồn nào chứng minh tên `grounding/` là tên chuẩn bắt buộc.
- Chưa có cơ sở để đưa `Claim` vào `shared`.
- Chưa có cơ sở để đổi toàn bộ citation contract hiện tại.
- Chưa có cơ sở để tách mỗi model thành một folder riêng.

## Nguồn

- [W3C PROV-DM](https://www.w3.org/TR/prov-dm/)
- [PaperQA repository](https://github.com/future-house/paper-qa)
- [ALCE paper](https://aclanthology.org/2023.emnlp-main.398/)
- [LlamaIndex CitationQueryEngine](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/query_engine/citation_query_engine.py)
- [DeepSeek Harness architecture](../../../deekseek/docs/architecture.md)
- [DeepSeek Harness workflow types](../../../deekseek/packages/workflow/workflow/src/types.ts)
