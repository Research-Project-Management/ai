# Survey dataset cho intent classification và task-oriented routing

Ngày khảo sát: 2026-12-11
Phạm vi: các dataset công khai, ưu tiên dataset có dataset card/paper/repository gốc và có thể dùng để thiết kế evaluation cho Reception → Classification → Routing của hệ thống multi-agent.

## Kết luận ngắn

Không có một dataset đơn lẻ nào mô tả đúng taxonomy phòng ban của Flux. Cách phù hợp là dùng benchmark công khai để đo năng lực nền tảng, sau đó xây một tập dữ liệu nội bộ nhỏ theo taxonomy routing thật của hệ thống.

Ưu tiên đề xuất:

1. **MASSIVE** cho multilingual intent/slot và kiểm tra khả năng tổng quát đa ngôn ngữ.
2. **CLINC150 / CLINC OOS** cho intent classification, out-of-scope và độ tin cậy khi không biết route.
3. **BANKING77** cho bài toán fine-grained task routing một domain.
4. **PhoATIS** cho tiếng Việt nhưng domain hàng không, nên chỉ dùng để kiểm tra Vietnamese NLU chứ không dùng làm taxonomy business chính.
5. Dùng các benchmark trên để tạo seed examples; không crawl dữ liệu web tự do để huấn luyện production nếu chưa kiểm tra quyền sử dụng, PII và provenance.

## Bảng nguồn chính

| Dataset | Nội dung / quy mô | License được công bố | Giá trị cho Flux | Quyết định |
|---|---|---|---|---|
| [BANKING77 trên Hugging Face](https://huggingface.co/datasets/PolyAI/banking77) và [repository gốc](https://github.com/PolyAI-LDN/task-specific-datasets) | 13,083 câu hỏi dịch vụ khách hàng, 77 intent fine-grained, train/test công khai | Dataset card/HF metadata ghi **CC BY 4.0** | Rất tốt để đo phân biệt intent gần nhau, trạng thái xử lý, lỗi, phí, yêu cầu hành động | Dùng làm benchmark English; phải giữ attribution |
| [CLINC OOS trên Hugging Face](https://huggingface.co/datasets/clinc_oos) và [paper](https://aclanthology.org/2020.emnlp-main.609/) | 150 intent trong-domain thuộc nhiều domain + out-of-scope; thiết kế cho intent detection và OOS detection | Kiểm tra revision dataset card trước khi phân phối; bản HF thường công bố license metadata, nhưng cần pin revision và lưu lại license text | Phù hợp nhất để đo `unknown`, `ambiguity`, confidence fallback và quyết định không route nhầm agent | Dùng làm benchmark OOS; không coi mọi mirror là nguồn pháp lý tương đương |
| [MASSIVE trên Hugging Face](https://huggingface.co/datasets/AmazonScience/massive) và [paper](https://aclanthology.org/2022.m2p-1.1/) | Dataset task-oriented đa ngôn ngữ của Alexa; 52 ngôn ngữ, 18 domain, 60 intent, 55 slot type, gồm tiếng Việt | Dataset card chính thức ghi **CC BY 4.0**; vẫn phải pin revision khi dùng | Tốt cho multilingual intent + slot, làm baseline cho input tiếng Việt/English và routing theo capability | Dùng sau khi pin revision; tách intent/slot khỏi taxonomy Flux |
| [PhoATIS trên Hugging Face](https://huggingface.co/datasets/ura-hcmut/PhoATIS), [paper Interspeech](https://www.isca-archive.org/interspeech_2021/dao21_interspeech.pdf), [repository VinAI](https://github.com/VinAIResearch/PhoATIS) | Vietnamese adaptation của ATIS; bản HF hiện công bố 24 label và 4,478 mẫu train; paper gốc mô tả 28 intent, 82 slot type và các split lớn hơn | Dataset card chính thức ghi **CC BY-NC-SA 4.0**; không phù hợp mặc định cho sản phẩm thương mại | Có giá trị cho Vietnamese intent/slot và lỗi dịch/ngữ cảnh; domain hẹp, không đại diện cho company routing | Chỉ dùng research/evaluation; không đưa vào production training nếu chưa có quyền thương mại |
| [Vietnamese Classification Dataset](https://huggingface.co/datasets/Cerberose/vietnamese-classification-dataset) | 11.7M câu, 3 category, chủ yếu news/correction/parallel corpora | Dataset card ghi Apache 2.0 nhưng có nhiều nguồn upstream; phải kiểm tra license của từng nguồn | Có thể dùng kiểm tra language/domain robustness, không phải intent/task routing | Không dùng làm nhãn intent; chỉ dùng phụ trợ sau provenance audit |
| [MTOP intent trên Hugging Face](https://huggingface.co/datasets/burtenshaw/mtop_intent) và [paper](https://aclanthology.org/2021.naacl-main.463/) | Task-oriented multilingual dataset với intent và compositional queries | Kiểm tra license tại dataset card/revision trước khi phân phối | Hữu ích cho hierarchical/compositional routing và intent có cấu trúc | Dùng làm benchmark bổ sung nếu revision/license được pin |

> Lưu ý: license trên Hugging Face là metadata của một revision cụ thể. Khi dùng thật cần lưu `dataset_id`, commit/revision, dataset card, license text và hash file vào manifest của evaluation; không dùng một mirror có license khác thay cho nguồn gốc.

## Mapping vào taxonomy của Flux

Taxonomy hiện tại của Flux nên được đo theo hai tầng, không map trực tiếp toàn bộ 77/150 intent thành tên phòng ban:

| Tầng | Trường cần đo | Ví dụ nhãn chuẩn hóa | Nguồn phù hợp |
|---|---|---|---|
| L0: safety / disposition | `execution_mode`, `risk_level`, `requires_approval`, `out_of_scope` | `direct`, `delegate`, `synthesize`, `read`, `write`, `destructive`, `unknown` | CLINC OOS; một phần MASSIVE |
| L1: domain / department | `domain` và target agent | `editor`, `project`, `experiment`, `library`, `web_search`, `general` | BANKING77/MASSIVE/MTOP làm pattern; nhãn Flux phải tự xây |
| L2: capability / task | `capabilities`, `intent`, `complexity` | `research`, `edit_document`, `plan_project`, `run_experiment`, `retrieve_knowledge`, `search_web` | BANKING77 và MTOP cho fine-grained pattern; PhoATIS cho intent+slot tiếng Việt |
| L3: parameters | entity/slot và constraints | `workspace`, `document_id`, `deadline`, `source_requirement`, `language`, `output_format` | MASSIVE, MTOP, PhoATIS |
| L4: control outcome | `confidence`, `ambiguity`, `clarification_required` | `route`, `ask_clarification`, `reject`, `handoff` | CLINC OOS + tập dữ liệu nội bộ |

### Mapping gợi ý theo dataset

- BANKING77 `card_arrival`, `pending_transfer`, `request_refund` là mẫu cho **fine-grained intent**, nhưng không nên đặt thành phòng ban. Chúng map vào `domain=customer_support`, `capability=resolve_status|request_change`, rồi mới route tới agent.
- CLINC OOS là mẫu cho **không route được**. Các OOS examples nên map `execution_mode=synthesize`, `out_of_scope=true` hoặc `clarification_required=true`, thay vì ép vào agent gần nhất.
- MASSIVE/MTOP là mẫu cho **domain → intent → slots**. Đây gần với pipeline của Flux hơn việc chỉ có một label phẳng.
- PhoATIS là nguồn kiểm tra **Vietnamese normalization, intent và slot**, nhưng domain airline không được dùng làm business taxonomy.

## Khả năng sử dụng và giới hạn

### Có thể dùng ngay cho evaluation

- **BANKING77**: license rõ hơn các lựa chọn còn lại, cấu trúc train/test và taxonomy công khai; phù hợp regression benchmark cho fine-grained classification.
- **CLINC OOS**: phù hợp đo OOS/unknown và threshold; cần pin đúng revision và kiểm tra license card tại thời điểm lấy dữ liệu.
- **MASSIVE**: phù hợp multilingual và slot-aware routing; cần kiểm tra license card chính thức trước khi đưa vào artifact phân phối.

### Chỉ dùng có điều kiện

- **PhoATIS**: nguồn học thuật tốt nhưng card chính thức ghi CC BY-NC-SA 4.0, nên không phù hợp mặc định cho training thương mại.
- **Vietnamese Classification Dataset**: Apache 2.0 ở card không tự động giải quyết quyền của mọi upstream corpus; chỉ dùng sau provenance audit.
- Các mirror/fork trên Hugging Face: không coi license của mirror là license của upstream; có thể chứa synthetic data, biến đổi hoặc file bổ sung với điều khoản khác.

## Bộ evaluation đề xuất cho hệ thống hiện tại

Không cần huấn luyện model ngay. Tạo một benchmark hợp nhất với schema:

```json
{
  "text": "...",
  "language": "vi",
  "source_dataset": "internal|clinc_oos|massive|banking77|phoatis",
  "gold": {
    "domain": "project",
    "intent": "plan_project",
    "capabilities": ["planning"],
    "execution_mode": "delegate",
    "risk_level": "propose",
    "requires_approval": false,
    "out_of_scope": false
  },
  "expected_targets": ["project_manager"]
}
```

Các metric cần báo cáo:

- intent accuracy và macro-F1;
- domain/agent routing accuracy;
- OOS precision/recall và false-route rate;
- calibration: confidence bucket, expected calibration error;
- approval recall: không được bỏ sót `write`/`destructive`;
- clarification precision: tỷ lệ hỏi lại đúng khi ambiguity cao;
- hierarchical accuracy: đúng L0 nhưng sai L2 phải được tách khỏi sai safety;
- latency và chi phí cho classifier nếu triển khai hybrid.

Split phải giữ riêng theo nguồn và thêm một **internal holdout** không dùng để thiết kế rules. Không báo cáo 100% trên tập 10 câu làm bằng chứng production readiness.

## Quy trình đưa vào production

1. Pin revision và license manifest cho BANKING77, CLINC OOS, MASSIVE; lưu attribution.
2. Tải benchmark qua Hugging Face Datasets trong job reproducible; không crawl web tự do.
3. Chuẩn hóa labels về taxonomy L0–L4 ở trên, giữ nguyên `source_label` để audit.
4. Tạo internal dataset bằng request đã được phép lưu trữ, loại PII, review thủ công và double-label các case khó.
5. Đánh giá rule-based baseline hiện tại trên từng slice: English, Vietnamese, OOS, low-confidence, write/destructive.
6. Chỉ thay bằng hybrid/LLM classifier nếu vượt baseline trên internal holdout và không làm giảm safety recall.
7. Đưa classifier vào shadow mode, log prediction/gold feedback, theo dõi drift rồi mới bật routing chính thức.

## Nguồn và tài liệu tham khảo

- Hugging Face, [Dataset Cards documentation](https://huggingface.co/docs/hub/datasets-cards): dataset card là nơi công bố metadata như license, language và size.
- Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), ACL ConvAI 2020; nguồn của BANKING77.
- Larson et al., [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/2020.emnlp-main.609/), EMNLP 2020; nguồn của CLINC OOS.
- FitzGerald et al., [MASSIVE: A 1M-Example Multilingual NLU Dataset with 51 Typologically-Diverse Languages](https://aclanthology.org/2022.m2p-1.1/), nguồn paper cho MASSIVE.
- Dao et al., [Intent Detection and Slot Filling for Vietnamese](https://www.isca-archive.org/interspeech_2021/dao21_interspeech.pdf), Interspeech 2021; nguồn paper cho PhoATIS.
- Xia et al., [Multi-task Pre-training for Zero-Shot Transfer of Multilingual Task-Oriented Dialog](https://aclanthology.org/2021.naacl-main.463/), NAACL 2021; nguồn paper cho MTOP.

## Khuyến nghị cuối cùng

Đối với Flux, benchmark production nên có ba lớp: **public benchmark** để so sánh khách quan, **Vietnamese benchmark** để bắt lỗi ngôn ngữ, và **internal routing benchmark** để quyết định agent thật. Public dataset không thay thế taxonomy nội bộ. Đặc biệt, không nên suy ra `department` chỉ từ intent label; department là quyết định routing và phải được gắn nhãn riêng.
