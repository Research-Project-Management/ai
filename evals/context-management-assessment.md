# Đánh giá quản lý context của `ai/`

Ngày khảo sát: 2026-12-10. Phạm vi: đọc mã nguồn và cấu hình benchmark tĩnh; **không chạy benchmark**, vì runner LongMemEval nội bộ có thao tác xóa dữ liệu trong hai workspace/space trước khi nạp corpus (xem `evals/longmemeval/runner.py`, hàm `_cleanup_spaces`). Vì vậy đây là đánh giá năng lực có bằng chứng trong thiết kế và độ sẵn sàng đo, không phải kết quả hiệu năng thực nghiệm.

## Có “level cộng đồng” chuẩn hóa không?

Không tìm thấy một thang level phổ quát được các paper dùng chung để xếp hệ thống context thành Level 1, 2, 3… Các paper định nghĩa benchmark và metric riêng. Do đó không nên gán một “level cộng đồng” giả chính xác. Bảng dưới dùng **mức trưởng thành nội bộ A0–A3** để tóm tắt khả năng đã triển khai và đã đo; nó không phải xếp hạng chính thức của LongMemEval hay cộng đồng.

- **A0 — Chưa có bằng chứng:** chưa thấy cơ chế hoặc bài đo trong phạm vi khảo sát.
- **A1 — Cơ chế hiện hữu:** có triển khai, nhưng chưa có kết quả đo lặp lại theo benchmark phù hợp.
- **A2 — Đã đo cục bộ:** có benchmark/replay nội bộ và số liệu; chưa chứng minh tương đương benchmark chuẩn đầy đủ.
- **A3 — Đo chuẩn hóa:** chạy benchmark công khai đúng giao thức, có kết quả tái lập và breakdown cần thiết.

## Bảng kết quả tĩnh

| Năng lực | Chuẩn / metric tham khảo | Bằng chứng trong `ai/` | Mức hiện tại | Kết luận |
|---|---|---|---|---|
| Nén lịch sử hội thoại | LongMemEval/LoCoMo: QA sau nhiều phiên; tỉ lệ đúng theo độ dài lịch sử | `RollingSummaryCompactor` tạo rolling summary, giữ các turn gần nhất, tránh cắt đôi cặp tool-call; `SlidingWindowContextPolicy` chọn lịch sử theo message/char/token và chèn summary. Có regression case cho rolling compaction theo `evals/README.md`. | **A1** | Có cơ chế và regression coverage được mô tả; chưa có số liệu giữ lại thông tin sau nén. |
| Truy xuất/ghi nhớ dài hạn | LongMemEval: information extraction, multi-session reasoning, abstention; độ đúng theo trục | `evals/longmemeval` có corpus/cases/runner và điểm từng trục IE, MSR, TR, KU, ABS; bộ nội bộ 12 tháng, có tùy chọn noise docs. Scoring hiện là required/forbidden token groups, citation, abstention rules; không phải bộ 500 câu nguyên bản. | **A2 (năng lực đo cục bộ)** | Có harness hữu ích để đo; không có báo cáo run nào được xác minh trong khảo sát này. Không thể suy ra accuracy thực tế. |
| Cập nhật kiến thức / ưu tiên fact mới | LongMemEval Knowledge Update: đúng fact mới, không tái sử dụng fact đã bị thay; stale-memory rate | Corpus có metadata supersedes; runner đưa metadata thời điểm/phiên bản vào ingest. Có trục KU trong test cases. | **A1** | Kịch bản và dữ liệu có hỗ trợ update, nhưng scorer không được xác nhận là chấm riêng lỗi stale fact theo giao thức chuẩn. |
| Suy luận thời gian | LongMemEval TR; LoCoMo temporal/causal consistency | Có trục TR với câu hỏi chuỗi sự kiện và thời điểm trong corpus 12 tháng; runner có thể thêm digest timeline (`with_digest`). | **A1** | Bao phủ một phần bằng case tổng hợp; chưa có điểm thực chạy và chưa phải LoCoMo. |
| Abstention / không bịa khi thiếu dữ kiện | LongMemEval abstention; selective accuracy/precision-recall | Scorer có `expect_abstention`, cụm từ từ chối, kiểm tra citation và phát hiện mức lương bịa trong `evals/longmemeval/scoring.py`. | **A1** | Có heuristic nội bộ, nhưng phrase matching hẹp; chưa có precision/recall hoặc hiệu chuẩn selective prediction. |
| Chịu tải context dài / retrieval phức hợp | RULER, BABILong: accuracy theo số token, nhiều needle, multi-hop, context length | `ContextBudget` thay đổi giới hạn theo model window; policy có giới hạn lịch sử và prune head/tail. Không thấy tích hợp RULER/BABILong trong evals được khảo sát. | **A1** | Budgeting có cơ chế, nhưng chưa đo effective context hay đường cong accuracy-vs-length. |
| Hiệu quả nén / chi phí | LongLLMLingua: chất lượng giữ lại so với token/cost/latency | Harness trace có input/output/total tokens; LongMemEval report lưu usage và latency. Không thấy benchmark nén có đối chứng nguyên bản so với bản compact. | **A1** | Có telemetry nền để tính chi phí; chưa có phép đo tradeoff chất lượng–token–latency. |
| **Tổng hợp** | Không gộp thành một điểm duy nhất | Mã có context budgeting, rolling summaries, memory store và benchmark LongMemEval-aligned tùy biến. Chưa kiểm chứng kết quả chạy nào trong lượt khảo sát. | **A1 về triển khai; A2 về sẵn sàng đánh giá** | Không đủ bằng chứng để nói hệ thống đang “Level X” theo cộng đồng hoặc đưa phần trăm hiệu năng. |

> Mức A2 ở dòng LongMemEval chỉ nói **có benchmark cục bộ**, không khẳng định đã chạy thành công hay đạt điểm nào. Điểm số cần có artifact đầu ra của runner với cấu hình, model và ngày chạy.

## Cách đọc benchmark hiện có

`evals/longmemeval/README` không tồn tại; mô tả suite nằm trong `evals/README.md`. README tuyên bố benchmark nội bộ 12 tháng bao phủ 5 trục LongMemEval. `evals/longmemeval/scoring.py` tính pass/fail bằng chuỗi bắt buộc/cấm, citation và một số quy tắc abstention, sau đó tổng hợp pass-rate/latency theo trục. Cách này phù hợp làm smoke/regression suite có tính xác định, nhưng không tương đương đánh giá đầy đủ của paper: bộ gốc có 500 câu và chấm theo benchmark protocol; bộ trong repo là tập case dự án riêng, nhỏ hơn và scorer token-based có thể bỏ sót diễn đạt đúng hoặc chấp nhận câu trả lời sai có chứa từ khóa.

Ngoài ra, bộ runner gọi `_cleanup_spaces` để xóa knowledge và threads ở hai `space_id` trước và sau ingest. Chỉ chạy khi dùng các space dành riêng cho benchmark và đã xác minh không có dữ liệu cần giữ.

## Chuẩn/paper tham khảo

1. **LongMemEval**, Wu et al., ICLR 2025. Năm trục: information extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention; 500 câu và lịch sử hội thoại có thể mở rộng. Đây là đối chiếu gần nhất với memory dài hạn của hệ thống. [Paper](https://arxiv.org/abs/2410.10813) · [Mã/dữ liệu chính thức](https://github.com/xiaowu0162/LongMemEval).
2. **LoCoMo**, Maharana et al. (2024), đánh giá hội thoại dài hạn đến 35 phiên và khoảng 300 lượt, với hỏi đáp, tóm tắt sự kiện, reasoning thời gian và thành phần đa phương thức. Bổ sung tốt cho timeline/event memory. [Paper](https://arxiv.org/abs/2402.17753) · [Project/dataset](https://snap-research.github.io/locomo/).
3. **RULER**, Hsieh et al., COLM 2024: 13 tác vụ, từ nhiều needle đến multi-hop tracing/aggregation; nên báo accuracy theo độ dài context và tác vụ thay vì một điểm chung. [Paper](https://arxiv.org/abs/2404.06654) · [Code](https://github.com/hsiehjackson/RULER).
4. **BABILong**, Kuratov et al., NeurIPS 2024 Datasets & Benchmarks: reasoning trên facts rải trong văn bản dài, nhiều độ sâu suy luận/context length. Hữu ích để thử giới hạn context có thể sử dụng, nhưng không thay thế benchmark memory hội thoại. [Paper](https://arxiv.org/abs/2406.10149).
5. **LongBench**, Bai et al., ACL 2024: tập đa tác vụ long-context, nên báo theo task/language và macro average. Hữu ích nếu mục tiêu gồm hiểu tài liệu dài, không chỉ memory cá nhân. [Paper](https://arxiv.org/abs/2308.14508) · [Code](https://github.com/THUDM/LongBench).
6. **LongLLMLingua**, Jiang et al., ACL 2024: đánh giá prompt compression qua chất lượng, số token, cost và latency; gợi ý phép đo đối chứng cho compaction. [Paper](https://arxiv.org/abs/2310.06839) · [Code](https://aka.ms/LongLLMLingua).
7. **MemGPT**, Packer et al. (2023): thiết kế quản lý context nhiều tầng, không phải thang xếp hạng; có thể dùng làm đối chiếu kiến trúc memory tiers. [Paper](https://arxiv.org/abs/2310.08560).

## Kết luận và bước đo tiếp theo

Cách diễn đạt chính xác hiện tại: **“`ai/` đã có nền tảng quản lý context và một benchmark memory nội bộ tương thích một phần với LongMemEval; chưa có kết quả benchmark được kiểm chứng trong đánh giá này.”** Không nên báo level cộng đồng hay phần trăm đạt được nếu chưa chạy và lưu kết quả.

Để có bảng thống kê định lượng có thể so sánh:

1. Dùng một space mới, riêng cho benchmark; pin commit, model/provider, prompt và cấu hình; chạy nội bộ LongMemEval với `noise_docs=0` và một stress run có noise.
2. Lưu raw JSON report; báo pass-rate theo IE/MSR/TR/KU/ABS, tổng case, latency trung bình/p95, token/cost nếu provider trả usage. Nêu rõ scoring là token heuristic.
3. Bổ sung scorer semantic/LLM-judge có kiểm tra thủ công trên holdout, đo abstention precision/recall và stale-fact rate cho KU.
4. Chạy benchmark gốc LongMemEval theo giao thức của tác giả để có so sánh cộng đồng; thêm LoCoMo nếu muốn kiểm tra temporal/causal và RULER/BABILong nếu cần đường cong theo chiều dài context.
5. Báo riêng từng trục và Pareto chất lượng–token–latency; tránh ép chúng vào một “level” duy nhất.
