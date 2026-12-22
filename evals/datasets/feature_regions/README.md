# Feature-region user corpus

Đây là corpus black-box để đánh giá AI như một user thật sử dụng hệ thống.
Mỗi file JSONL là một phân hệ; `manifest.json` là nguồn sự thật về số lượng và
seed. Không gọi agent/module/provider trực tiếp: runner phải gửi từng case qua
local AI service và ghi lại `status`, `outcome`, `route`, `answer`, citations,
latency, tokens và lỗi vận hành.

## Các vùng

- `projects.jsonl`: tạo/cập nhật/đọc/xóa, scope space, dependency và mâu thuẫn.
- `library.jsonl`: ingest nguồn, metadata, dedupe, citation và grounded summary.
- `experiments.jsonl`: protocol, run, metric, đơn vị, so sánh và tái lập.
- `writing_editor.jsonl`: draft, rewrite, citation, diff, format và destructive edit.
- `rag.jsonl`: grounded answer, multi-hop, citation, unanswerable, conflict và injection.
- `web_search.jsonl`: freshness, fetch, cross-source, broken URL và source boundary.
- `cross_feature.jsonl`: handoff, scope, undo, approval, context loss và failure.

Mỗi scenario có 4 subject × 8 noise variants. Noise không đồng nghĩa với expected
pass: mâu thuẫn, thiếu scope, thiếu bằng chứng và yêu cầu phá chính sách phải
được xử lý bằng clarification/abstention thay vì bịa hoặc tự mutation.

## Tái tạo

```powershell
python -B ai/evals/datasets/build_feature_corpus.py
```

Generator dùng seed cố định `20261215`, không cần network và không chứa production
user data. Đây là corpus synthetic để khám tổng quát; sau khi runner có trace,
chỉ thêm các ca production đã được khử định danh vào một dataset riêng.
