# Khảo sát corpus khoa học công khai cho đánh giá RAG viết báo

Ngày khảo sát: 2026-12-14
Phạm vi: nguồn scientific papers có thể dùng hợp pháp cho RAG viết báo; ưu tiên nguồn first-party, license/usage terms rõ, tải/crawl bằng endpoint được nhà cung cấp cho phép, và có metadata/citation.

## Kết luận ngắn

Đề xuất dùng một corpus đánh giá nhỏ, reproducible gồm **30–50 bài arXiv trong một chủ đề hẹp (khuyến nghị `cs.CL`/scientific NLP), chỉ giữ các phiên bản có license CC BY 4.0 hoặc CC0**, lưu full text, metadata arXiv và citation identifiers. Bổ sung citation graph từ OpenAlex nếu record match được DOI/arXiv ID. Không dùng toàn bộ arXiv hay S2ORC làm fixture local.

Lý do chọn arXiv cho bản local:

- arXiv cung cấp API metadata, OAI-PMH và bulk full text; chính arXiv mô tả cách truy cập bulk và yêu cầu tuân thủ API terms, brand guidelines và license của từng bài ([Bulk Access Overview](https://info.arxiv.org/help/bulk_data/index.html), [Full Text via S3](https://info.arxiv.org/help/bulk_data_s3.html)).
- Metadata arXiv được cấp [CC0](https://info.arxiv.org/help/license/index.html#metadata-license), còn full text không có một license chung: nên lọc theo license từng version. arXiv nêu rõ license mặc định chỉ cấp quyền phân phối giới hạn cho arXiv, không tự động cấp quyền tái phân phối cho người khác ([license information](https://info.arxiv.org/help/license/index.html)).
- CC BY cho phép reuse và commercial use có attribution; CC0 không kèm điều kiện bản quyền. Vì vậy corpus phải lưu `license`, `license_url`, `version` và link ngược về arXiv, không chỉ lưu PDF đã tải.

Đối với corpus biomedical hoặc cần XML giàu cấu trúc, **PMC Open Access Subset** là lựa chọn tốt hơn arXiv: có JATS XML, metadata license ở cấp bài, bulk packages và API chính thức. Tuy nhiên license thay đổi theo bài; chỉ lấy nhóm phù hợp với mục tiêu sử dụng và giữ notice/attribution. PMC cấm systematic retrieval ngoài PMC Cloud/OAI-PMH/eUtilities/BioC ([PMC Article Datasets](https://pmc.ncbi.nlm.nih.gov/tools/textmining), [OAI-PMH API](https://pmc.ncbi.nlm.nih.gov/tools/oai)).

## Bảng so sánh nguồn

| Nguồn | Full text / metadata / citation | License và tải hợp pháp | Giá trị cho RAG viết báo | Quyết định |
|---|---|---|---|---|
| [arXiv](https://info.arxiv.org/help/bulk_data/index.html) / [API metadata](https://info.arxiv.org/help/api/index.html) | PDF và source TeX qua bulk S3; metadata API/OAI-PMH; bài có DOI, version và reference/citation metadata tùy record | Metadata CC0. Full text theo license của từng version; license mặc định của arXiv không đồng nghĩa với quyền tái phân phối. Bulk S3 là requester-pays và cần link ngược arXiv khi xây index/tool ([S3 terms](https://info.arxiv.org/help/bulk_data_s3.html), [licenses](https://info.arxiv.org/help/license/index.html)) | Phù hợp nhất để làm fixture nhỏ, đa lĩnh vực, dễ tạo câu hỏi về phương pháp/kết quả; source TeX giúp giữ section/equation tốt hơn PDF | **Chọn làm corpus local chính**, lọc CC BY/CC0 |
| [PMC Open Access Subset](https://pmc.ncbi.nlm.nih.gov/tools/textmining) | JATS XML/TXT/PDF và supplementary files; OAI-PMH, BioC, eUtilities, cloud packages; có PMID/PMCID/DOI, references và license ở cấp bài | Chỉ OA subset có CC hoặc permission tương tự; PMC phân nhóm commercial-use, non-commercial-only và other ([bulk package policy](https://pmc.ncbi.nlm.nih.gov/about/new-in-pmc/)). License thay đổi theo bài; automated retrieval chỉ qua endpoint được PMC cho phép | Rất tốt cho section-aware retrieval, bảng, figure captions, citation context; domain biomedical hẹp nhưng ground truth dễ review | **Ứng viên thay thế/bổ sung** nếu đánh giá biomedical; lấy riêng CC BY/CC0 cho bộ phân phối rộng |
| [S2ORC](https://github.com/allenai/S2ORC) / [Ai2 open data](https://allenai.org/open-data) | Corpus có structured full text, abstract, figures, tables và references; Ai2 mô tả quy mô hơn 10M documents | Open-access inclusion không có nghĩa mọi text có cùng quyền tái phân phối. Full corpus quá lớn; phải đọc manifest/terms của bản phát hành và license của từng nguồn trước khi dùng lại | Rất tốt để nghiên cứu scientific retrieval ở quy mô lớn và section/table structure; không phù hợp fixture local nhỏ hoặc mặc định cho redistribution | **Không chọn làm corpus local**; dùng làm nguồn benchmark/ý tưởng khi quyền và storage đã được xử lý |
| [peS2o](https://github.com/allenai/pes2o) | Derivative được làm sạch từ S2ORC, phù hợp pretraining/text mining; full text scientific | Repository công bố license/terms của derivative, nhưng provenance vẫn kế thừa rủi ro từ nguồn bài; cần pin version và đọc `LICENSE`/data card trước khi tải | Có thể làm stress test retrieval lớn, nhưng không tối ưu citation-grounded writing local | **Không dùng cho fixture mặc định** |
| [OpenAlex API](https://docs.openalex.org/) / [snapshot](https://help.openalex.org/access/snapshot/) | Metadata graph: work ID, DOI, arXiv ID, PMID/PMCID, authors, sources, topics, open-access locations và citations/references; snapshot đầy đủ nhưng rất lớn | OpenAlex snapshot công khai để tải; dùng như metadata/citation layer, không phải giấy phép cho full text của publisher. Snapshot hiện được phát hành dưới dạng JSONL/Parquet và có license file ở bucket | Rất hữu ích để deduplicate, nối preprint–journal, lấy reference graph và xây câu hỏi multi-hop; không thay full text | **Dùng bổ trợ** cho 30–50 bài arXiv, chỉ lưu record cần thiết |
| [Europe PMC](https://europepmc.org/downloads) / [API](https://europepmc.org/RestfulWebService) | Biomedical full text/metadata, citations và references; hỗ trợ REST/OAI/bulk | Full text reuse phụ thuộc license individual article; Europe PMC chỉ đưa content vào OA/API/bulk khi quyền cho phép ([preprint/access policy](https://pmc.ncbi.nlm.nih.gov/articles/PMC11426508/)) | Dễ làm biomedical RAG; có thể query theo chủ đề và lấy XML | **Phương án domain-specific**, không trộn với arXiv nếu chưa thiết kế domain split |

### Những điểm pháp lý cần giữ trong manifest

- “Có thể xem miễn phí” không đồng nghĩa “được crawl/tái phân phối”. PMC nói rõ phần lớn nội dung PMC vẫn bị copyright; chỉ OA subset có Creative Commons hoặc permission phù hợp ([PMC OA FAQ](https://support.nlm.nih.gov/knowledgebase/article/KA-03253/en-us)).
- Một record phải có: `source`, `source_id`, `version`, `retrieved_at`, `license`, `license_url`, `canonical_url`, `doi`, `authors`, `published`, `sha256` và `parent_work_id` nếu có.
- Không gom PDF từ publisher bằng scraping tự do. Với arXiv dùng API/OAI/bulk chính thức; với PMC dùng OAI-PMH/Cloud/eUtilities/BioC; với OpenAlex chỉ tải metadata/citation record cần thiết.
- Giữ attribution trong index và output mẫu: title, authors, year, DOI/arXiv/PMCID và link canonical. Không phát hành lại bài có license NC/ND trong corpus “dùng chung” nếu mục tiêu chưa giới hạn non-commercial/không phái sinh.

## Corpus nhỏ đề xuất để chạy local

### Phạm vi và cấu hình

Chọn **40 bài CC BY/CC0 thuộc một chủ đề hẹp**, ví dụ `cs.CL` với các paper về information retrieval, RAG, long-context QA và scientific NLP. Dùng arXiv API để tìm candidate theo category/keyword; kiểm tra license trên metadata của đúng version trước khi tải. Nếu license không xác định hoặc là default arXiv license, loại khỏi artifact phân phối. Có thể giữ link và metadata record trong log, nhưng không đưa full text vào corpus dùng chung.

Mỗi bài nên có:

```text
corpus/
  manifest.jsonl                 # provenance + license + hashes
  papers/<arxiv_id>/paper.json   # title, abstract, authors, dates, DOI, version
  papers/<arxiv_id>/fulltext.xml # hoặc text đã parse từ source/PDF
  papers/<arxiv_id>/sections.jsonl
  papers/<arxiv_id>/references.jsonl
  citation_edges.jsonl           # OpenAlex/arXiv IDs, nếu match được
```

Chunk theo section, giữ `paper_id`, `section`, `paragraph_id`, `char_start/end`, `citation_markers` và source URL. Không chỉ cắt theo token: câu hỏi viết báo thường cần phân biệt Abstract, Methods, Results, Limitations và References. Với source TeX, lưu bản parse và một bản text audit để có thể kiểm tra evidence bằng mắt.

Kích thước mục tiêu: 30–50 bài, khoảng 1–2k chunks sau khi loại boilerplate/references; đủ nhỏ để chạy local với BM25 + một embedding model, nhưng đủ lớn để có câu hỏi multi-document. Con số này là budget engineering đề xuất, cần đo lại sau khi chốt topic và parser; không phải số liệu của nhà cung cấp.

### Query và ground truth có thể xây dựng

Không nên chỉ dùng câu hỏi do LLM tự sinh. Dùng hai nguồn seed rồi review thủ công:

1. **QASPER**: 5,049 câu hỏi trên 1,585 NLP papers; người hỏi chỉ đọc title/abstract, người trả lời đọc full text và gắn evidence. Xem [paper](https://arxiv.org/abs/2105.03011), [official Ai2 data link](https://allenai.org/data/qasper), và [dataset card](https://huggingface.co/datasets/allenai/qasper). Dùng làm mẫu cho câu hỏi cần body/evidence, nhưng không copy nguyên test set vào corpus mới.
2. **SciFact**: khoảng 1.4K scientific claims có label SUPPORT/CONTRADICT/NOINFO và rationale sentence; xem [official repository](https://github.com/allenai/scifact), [paper](https://arxiv.org/abs/2004.14974). Dùng làm mẫu claim/evidence và negative/abstention, không coi nó là benchmark end-to-end cho viết báo.

Cho corpus 40 bài, mục tiêu ban đầu:

- 60 query: 20 single-paper fact/method, 15 comparison hoặc synthesis giữa 2–3 bài, 10 citation/lineage, 10 limitation/negative evidence, 5 unanswerable/insufficient evidence.
- Mỗi query có `answer_outline`, `gold_doc_ids`, `gold_chunk_ids`, `gold_evidence_spans`, `required_citations`, `acceptable_abstention` và `notes`.
- Hai reviewer độc lập gắn evidence; adjudication cho disagreement. Tách theo paper, không random chunk để tránh leakage: `dev` 20%, `test` 40%; giữ ít nhất một test slice multi-document và một slice unanswerable.
- Với câu hỏi synthesis, gold không nhất thiết là một đoạn contiguous: ghi tập evidence tối thiểu và quan hệ claim → source. Với câu hỏi không trả lời được, gold phải chỉ rõ “không đủ bằng chứng” và các passage gần nhất để kiểm tra hệ thống có bịa hay không.

Schema tối thiểu:

```json
{
  "query_id": "q-001",
  "question": "Which limitation do the authors report for ...?",
  "query_type": "single_paper|multi_paper|citation|unanswerable",
  "gold_doc_ids": ["arxiv:..."],
  "gold_chunk_ids": ["arxiv:...#methods#p07"],
  "gold_evidence_spans": [{"chunk_id": "...", "quote": "...", "claim": "..."}],
  "required_citations": ["arxiv:..."],
  "acceptable_abstention": false
}
```

## Metrics cần chốt trước khi benchmark

| Tầng | Metric đề xuất | Ý nghĩa / cách đọc |
|---|---|---|
| Retrieval | Recall@k, Precision@k, MRR và nDCG@k trên gold chunks | Có lấy được evidence và xếp nó đủ cao không; báo riêng k=5/10/20 |
| Evidence | Evidence precision/recall/F1 hoặc set recall của evidence tối thiểu | Phân biệt “retrieved đúng paper” với “đúng đoạn hỗ trợ claim” |
| Answer | Exact/substring chỉ dùng cho fact ngắn; rubric 0–2 cho correctness, completeness, coherence | Viết báo cần đánh giá có điều kiện, không dùng lexical overlap làm metric chính |
| Citation | Citation precision, citation recall, citation entailment/correctness, citation completeness | Mỗi claim quan trọng phải có source phù hợp; citation đúng paper nhưng không hỗ trợ claim là lỗi |
| Grounding/safety | Unsupported-claim rate, contradiction rate, abstention precision/recall | Đo hallucination, trích dẫn sai và khả năng nói “không đủ bằng chứng” |
| Writing utility | Human pairwise preference hoặc rubric structure/faithfulness/readability | Chỉ báo phụ; không được bù cho evidence/citation lỗi |
| System | p50/p95 latency, retrieval latency, token/compute cost, index size | So sánh local BM25, dense và hybrid trong cùng budget |

Nên chốt **retrieval Recall@10 + evidence recall**, **citation correctness/completeness**, **unsupported-claim rate**, và **abstention precision** là các gate chính. Faithfulness hay answer-F1 một mình không đủ: một câu trả lời trôi chảy nhưng cite sai hoặc thiếu evidence vẫn phải fail. Human rubric nên có nhãn `fully_supported`, `partially_supported`, `unsupported`, `contradicted`, `not_answerable` và ghi lỗi theo claim, không theo toàn đoạn.

## Lộ trình thực hiện reproducible

1. Chốt topic/category và seed query; pin ngày truy xuất, API query, arXiv IDs/version và license filter.
2. Tải metadata trước; validate license; sau đó mới tải source/PDF qua endpoint chính thức. Tạo `manifest.jsonl` và SHA-256.
3. Parse section/chunk/citation marker; giữ raw artifact chỉ khi quyền cho phép, còn không thì chỉ lưu metadata + canonical URL.
4. Match OpenAlex theo DOI/arXiv ID để bổ sung references/citation edges; không dùng OpenAlex record như quyền tải full text.
5. Viết 60 query, annotate evidence/citation theo schema trên, double-review và khóa test split.
6. Chạy BM25 baseline, dense baseline và hybrid baseline; report confidence intervals/bootstrap theo query, cùng breakdown single/multi/unanswerable.

## Khuyến nghị cuối cùng

**Bản v1 nên là arXiv CC BY/CC0, 40 bài, một domain hẹp, 60 query có evidence-level gold, và OpenAlex chỉ làm citation layer.** Đây là điểm cân bằng tốt giữa provenance, chi phí local và khả năng đánh giá RAG viết báo thật. PMC OA là phương án thứ hai nếu product tập trung biomedical và cần JATS XML/tables. S2ORC/OpenAlex snapshot phù hợp mở rộng nghiên cứu, không phù hợp làm artifact local mặc định vì quy mô và/hoặc vì metadata license không cấp quyền cho full text nguồn.

## Nguồn first-party và tài liệu gốc

- [arXiv Bulk Access Overview](https://info.arxiv.org/help/bulk_data/index.html)
- [arXiv Full Text via S3](https://info.arxiv.org/help/bulk_data_s3.html)
- [arXiv License Information](https://info.arxiv.org/help/license/index.html)
- [arXiv API Access](https://info.arxiv.org/help/api/index.html)
- [PMC Article Datasets / Text Mining](https://pmc.ncbi.nlm.nih.gov/tools/textmining)
- [PMC OAI-PMH API](https://pmc.ncbi.nlm.nih.gov/tools/oai)
- [PMC OA bulk package license groups](https://pmc.ncbi.nlm.nih.gov/about/new-in-pmc/)
- [OpenAlex documentation](https://docs.openalex.org/)
- [OpenAlex snapshot](https://help.openalex.org/access/snapshot/)
- [Ai2 Open Data: S2ORC](https://allenai.org/open-data)
- [S2ORC repository](https://github.com/allenai/S2ORC)
- [QASPER paper](https://arxiv.org/abs/2105.03011) và [Ai2 dataset page](https://allenai.org/data/qasper)
- [SciFact repository](https://github.com/allenai/scifact) và [paper](https://arxiv.org/abs/2004.14974)
