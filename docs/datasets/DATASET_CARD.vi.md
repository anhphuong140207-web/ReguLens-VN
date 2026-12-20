# ReguLens VN — Thẻ Dữ Liệu (Dataset Card — Tiếng Việt)

> **Trạng thái kiểm định (`VERIFIED`):** Mọi tập dữ liệu dưới đây được kiểm tra tự động qua [tests/test_dataset_and_resource_validation.py](../../tests/test_dataset_and_resource_validation.py) (`100%` UTF-8 Unicode NFC, `0` lỗi mojibake, `0` trùng ID, `0` rò rỉ dev/test). Corpus sản xuất và corpus nghiên cứu được tách biệt tuyệt đối.

## 1. Danh mục tập dữ liệu

| Tập dữ liệu | Đường dẫn | Vai trò & Trạng thái | Quy mô | Ngôn ngữ | Bản quyền / Phân phối |
|---|---|---|---|---|---|
| **ReguLens-VN-120 Golden QA** | `Datasat_in_my_RAG/golden_qa.json` | Đánh giá nghiên cứu (`Dev-30` + `Test-90`) — `VERIFIED` | 120 câu (`82` SH, `26` MH, `12` OOS) | Tiếng Việt | MIT (nhãn tự xây dựng) |
| **Corpus Nghiên cứu** | `results/benchmarks/paper_regulens_corpus.jsonl` | Benchmark truy xuất & E2E (phi sản xuất) — `VERIFIED` | 250 chunk theo Điều (15 mục tiêu BLLĐ 2019 / NĐ 145/2020 + 235 nhiễu) | Tiếng Việt | Văn bản QPPL không thuộc đối tượng bảo hộ quyền tác giả (Điều 15 Luật SHTT) |
| **Bộ kiểm thử tuân thủ 15+6** | `tests/{fast,balanced,deep,holdout}/`, `ground_truth.json` | Kiểm thử FAST/BALANCED/DEEP + Holdout — `VERIFIED` | 15 test chính (`6` FAST, `6` BALANCED, `3` DEEP = 12 sub-query) + 6 holdout | Tiếng Việt | MIT |
| **Corpus Sản xuất chuẩn** | `data/legal_corpus.jsonl` | Kho bằng chứng sản xuất — **`BLOCKED` (`DATA-005`)** | 7 bản ghi chuẩn (`7/7` URL HTTPS, `0/7` `source_page`) | Tiếng Việt | Văn bản QPPL công cộng |
| **Bản nháp OCR & Candidate** | `data/review/` | Cách ly chờ người duyệt (không vào sản xuất) | `5,713` + `11,061` bản ghi candidate | Tiếng Việt | Hàng đợi rà soát nội bộ |
| **Tập SOTA đa miền ngoài** | *Không phân phối lại* (`experiments/external_datasets/` nằm trong `.gitignore`) | Đánh giá tổng quát hóa đa miền (`LiHuaWorld`, `MultiHop-RAG`, `2WikiMultiHopQA`) | `442` / `400` / `400` chunk (`149` / `120` / `120` câu truy xuất) | Tiếng Anh | Theo giấy phép gốc — tải từ nguồn upstream |
| **Hybrid-SQuAD (split RAP-RAG)** | *Không đủ dữ liệu nguồn* | Ghi nhận **`BLOCKED_DATASET_UNAVAILABLE`** | — | Tiếng Anh | `semantic-systems/hysqa` thiếu đáp án test & KG ngoài |

## 2. Phân tách `Dev-30` / `Test-90` & Kiểm tra chống rò rỉ

| Tập | Single-Hop | Multi-Hop | Out-of-Scope | Tổng | Trùng lặp (`Dev ∩ Test`) | Dòng không chuẩn NFC | Điều chuẩn thiếu trong corpus |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Dev-30`** *(chỉ dùng tinh chỉnh)* | 25 | 2 | 3 | **30** | **0** | **0** | **0** |
| **`Test-90`** *(độc lập hoàn toàn)* | 57 | 24 | 9 | **90** | **0** | **0** | **0** |
| **Tổng cộng** | **82** | **26** | **12** | **120** | **0** | **0** | **0** |

### Ghi nhận kiểm toán mâu thuẫn nhãn/corpus
- **`TEST_C4_009`** (*"Cách tính tiền lương làm thêm giờ ban đêm đầy đủ theo pháp luật hiện hành thế nào?"*) mang nhãn `out_of_scope` trong `golden_qa.json`, nhưng đoạn nhiễu `ND145:57` trong `paper_regulens_corpus.jsonl` thực tế có chứa công thức tính lương làm thêm giờ ban đêm. Chúng tôi **giữ nguyên nhãn gốc** (không tự ý sửa tập test) và công bố minh bạch trong [AUDITED_BENCHMARK_REPORT.md](../../experiments/audited_v2/AUDITED_BENCHMARK_REPORT.md).

## 3. Tách biệt An toàn Sản xuất (`DATA-005`)
- `data/legal_corpus.jsonl` đạt kiểm tra `https://` `source_url`, SHA-256 PDF, SHA-256 văn bản, UTF-8 và không trùng lặp, nhưng cả 7 bản ghi từ PDF scan đều chưa có truy vết số trang `source_page`. Do đó cổng `src/integrity.py` duy trì trạng thái **fail-closed (`BLOCKED`)** và không kích hoạt index sản xuất.
- Mọi bản ghi OCR/candidate tuyệt đối không được tự động duyệt hay đưa vào nguồn pháp lý chính thức.

## 4. Hướng dẫn tải dữ liệu bên thứ ba để tái lập Cross-Domain Benchmark
1. **LiHuaWorld:** Tải thư mục `extracted/*.txt` và `query_set.json` từ kho `HKUDS/MiniRAG` đặt vào `experiments/external_datasets/LiHuaWorld/`.
2. **MultiHop-RAG & 2WikiMultiHopQA:** Tải các tệp `data_multihoprag_chunks*.json` và `data_2wikimultihopqa*.json` từ nguồn benchmark gốc (`KennyCaty/NeuroPath`) đặt vào `experiments/external_datasets/NeuroPath_RAP_RAG/`.
3. Chạy `uv run pytest tests/test_dataset_and_resource_validation.py -v` để xác minh toàn vẹn dữ liệu trước khi chạy benchmark.
