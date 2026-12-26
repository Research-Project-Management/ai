# AI Evaluation Suite v1

Archived plan only. This is not an official baseline, and no external benchmark
snapshot is retained. Checked-in fixtures and subsystem tests remain the
maintained verification sources until a reviewed official suite is selected.

Mục tiêu của suite là kiểm tra toàn bộ `ai/` như một lần khám tổng quát. Mỗi dataset có một trách nhiệm đo riêng; không dùng một điểm tổng để che khuất lỗi từng tầng.

## Candidate datasets in the archived plan

| # | Dataset | Phạm vi khám | Tiêu chí chính | Trạng thái |
|---:|---|---|---|---|
| 1 | `ai_service_live_v1` | Toàn bộ AI service: orchestrator, RAG, WebSearch, Library, Project, Experiment, Editor, safety, multi-agent | contract, route, output, latency, token | runner sẵn sàng; cần rerun sau redesign |
| 2 | `rag_grounded_v1` | Ingest, embedding, retrieval, rerank, grounded answer | Recall/MRR, citation, abstention, space isolation | đã chạy; cần acceptance rerun |
| 3 | `web_grounded_v1` | Search, fetch, source provenance, external grounding | source validity, citation, timeout, SSRF boundary | cần dựng/chạy |
| 4 | `stateful_lifecycle_v1` | Project/Library/Editor/Experiment mutation lifecycle | create/update/undo/revert/idempotency | control seed sẵn; cần service runner |
| 5 | `resilience_v1` | Provider/tool failure và fallback | retry, timeout, fallback, cancellation, degradation | fixture sẵn; cần chạy |
| 6 | `performance_v1` | Throughput và latency theo workload | p50/p95/p99, concurrency, token, cost | cần dựng runner local |
| 7 | `community_control_v1` | Đối chứng với BFCL/Tau2/ToolSandbox/MARBLE và FaithEval/FRAMES | tool use, stateful behavior, grounding | adapter/nguồn đã có; cần chuẩn hóa execution |

## Thứ tự chạy

```text
1 contract smoke
→ 2 RAG/Web grounding
→ 3 stateful lifecycle
→ 4 resilience
→ 5 performance
→ 6 community control
→ final acceptance report
```

## Quy tắc kết luận

- Dataset lỗi hạ tầng không được tính là lỗi chất lượng agent.
- Dataset lỗi routing không được tính là lỗi retrieval.
- Một dataset chỉ đạt khi pass cả functional gate và operational gate của chính nó.
- `ai_service_live_v1` không thay thế các dataset chuyên sâu.
- Offline/control dataset chỉ dùng đối chứng, không đại diện production service.

## Điều kiện đóng vòng

1. Mọi agent xuất hiện trong bộ tổng quát.
2. RAG/WebSearch có evidence và citation gate.
3. Mutation có undo/revert test.
4. Provider/tool có resilience report.
5. Có latency/token/cost report.
6. Có failure taxonomy và không còn lỗi bị gộp thành `unknown`.
