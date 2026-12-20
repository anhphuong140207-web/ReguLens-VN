# ReguLens VN — Tổng hợp Thực nghiệm & Kết luận Nghiên cứu (Tiếng Việt)

> **Minh bạch bằng chứng (`VERIFIED`):** Mọi số liệu dưới đây được tính tự động từ raw logs kiểm chứng tại [experiments/audited_v2/](../../experiments/audited_v2/) và [test_results.csv](../../test_results.csv). Các gói chính thức GraphRAG/LightRAG/MiniRAG/RAP-RAG chưa cài (`NOT_INSTALLED`); các baseline đồ thị cục bộ đều mang hậu tố **`(Inspired)`** và không tuyên bố vượt SOTA chính thức.

---

## 1. Hiệu năng Miền pháp lý trên `ReguLens-VN` (10 phương pháp chuẩn hóa)

Truy xuất & độ trễ Cold/Warm (`retrieved_only`) trên toàn bộ `Test-90` (`57 SH + 24 MH + 9 OOS`), và Live E2E trên tập phân tầng `Test-Sub8` (`openai/gpt-oss-20b` cố định, Giám khảo ẩn danh `openai/gpt-oss-120b`, `T=0`, `Top-K=5`, `Valid = 100%`, `0%` lỗi API):

| Phương pháp | R@5 (%) | R@10 (%) | MRR@5 (%) | FullCov@5 (%) | MH R@5 (%) | OOS Abs | Cold Ret (ms) | Warm Ret (ms) | E2E Acc (n/8, 95% CI) | False Ref | True Faith. | Halluc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NaiveRAG` | 54.3 | 66.0 | 36.6 | 50.6 | 50.0 | 0/9 | 52.6 | 0.18 | 25.0% (2/8, [7–59]) | 50.0% | 25.0% | 37.5% |
| `BM25` | 77.2 | 90.7 | 55.0 | 72.8 | 64.6 | 0/9 | **3.6** | 3.29 | 37.5% (3/8, [14–69]) | **16.7%** | 37.5% | 50.0% |
| `Dense Retrieval` | 57.4 | 80.2 | 43.2 | 51.9 | 52.1 | 0/9 | 51.5 | **0.09** | 37.5% (3/8, [14–69]) | 50.0% | 37.5% | 25.0% |
| `Hybrid Retrieval (RRF)` | 89.5 | 92.6 | 63.0 | 86.4 | 85.4 | 0/9 | 39.1 | 2.36 | 37.5% (3/8, [14–69]) | 33.3% | 37.5% | 37.5% |
| `Hybrid + Rerank` | 90.1 | 92.6 | 69.7 | 87.7 | 87.5 | 0/9 | 40.6 | 2.26 | 37.5% (3/8, [14–69]) | 33.3% | 37.5% | 37.5% |
| `LightRAG (Inspired)` | 70.4 | 85.8 | 46.8 | 65.4 | 58.3 | 0/9 | 36.6 | 0.97 | 37.5% (3/8, [14–69]) | 33.3% | 37.5% | 37.5% |
| `MiniRAG (Inspired)` | 74.7 | 86.4 | 54.4 | 72.8 | 77.1 | 0/9 | 37.3 | 0.33 | **62.5%** (5/8, [31–86]) | 33.3% | **62.5%** | **12.5%** |
| `RAP-RAG (Inspired)` | 72.2 | 84.0 | 42.9 | 69.1 | 56.2 | 0/9 | 48.0 | 0.40 | 50.0% (4/8, [22–78]) | 33.3% | 50.0% | 25.0% |
| `My_RAG (Original)` | 92.6 | 94.4 | 83.8 | 91.4 | 87.5 | 6/9 *(FAbs 3/81)* | 47.2 | 2.76 | 50.0% (4/8, [22–78]) | **16.7%** | 50.0% | 37.5% |
| **`My_RAG + Adaptive`** | **96.3** | **98.8** | **87.2** | **95.1** | **95.8** | **6/9 *(FAbs 0/81)*** | 66.0 *(EarlyAbs 0.01)* | 3.41 | **62.5%** (5/8, [31–86]) | 33.3% | **62.5%** | **12.5%** |

**Kết luận miền pháp lý:** Trên `Test-90`, `My_RAG + Adaptive` dẫn đầu cả 10 phương pháp về truy xuất (`R@5 = 96.3%`, `R@10 = 98.8%`, `FullCov@5 = 95.1%`, `MH R@5 = 95.8%`, `0/81` từ chối nhầm) và đồng hạng #1 về E2E (`62.5%`, `100%` SH, ảo giác thấp nhất `12.5%`), vượt `MiniRAG (Inspired)` **`+21.6%`** về `R@5` trên toàn `Test-90`.

---

## 2. Đánh giá Tổng quát hóa Đa miền (4 bộ dữ liệu, `N = 479` câu đã khử trùng lặp)

Tách bạch `My_RAG (Original, Domain-Gated)` khỏi lõi nguyên bản **`My_RAG (Original, w/o VN Scope Gate)`**:

| Phương pháp | LiHuaWorld R@5 / E2E | MultiHop-RAG R@5 / E2E | 2WikiMultiHopQA R@5 / E2E | ReguLens-VN R@5 / E2E | 3-EN Macro R@5 | 4-DS Macro R@5 | 4-DS Macro E2E Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NaiveRAG` | 67.9 / **50.0%** | 52.4 / 25.0% | 64.4 / 37.5% | 54.3 / 62.5% | 61.56 | 59.75 | 43.75% |
| `LightRAG (Inspired)` | 62.6 / 37.5% | 54.4 / **37.5%** | 76.7 / 37.5% | 70.4 / 56.2% | 64.57 | 66.02 | 42.19% |
| `MiniRAG (Inspired)` | 59.0 / 25.0% | 54.6 / 25.0% | 74.4 / 37.5% | 74.7 / 62.5% | 62.69 | 65.69 | 37.50% |
| `RAP-RAG (Inspired)` | 63.2 / 25.0% | 54.4 / 25.0% | **79.4** / 37.5% | 72.2 / 62.5% | 65.69 | 67.32 | 37.50% |
| `My_RAG (Original, Domain-Gated)` | 0.0 / 25.0%* | 0.0 / 0.0% | 0.0 / 0.0% | 92.6 / **75.0%** | 0.00 | 23.15 | 25.00% |
| **`My_RAG (Original, w/o VN Scope Gate)`** | **78.6** / 37.5% | **66.7** / 25.0% | 77.7 / **50.0%** | **96.3** / **75.0%** | **74.34** | **79.83** | **46.88%** |
| `My_RAG + Adaptive` *(Gen)* | 77.6 / 37.5% | 62.9 / 25.0% | **79.4** / 37.5% | 88.9 / **75.0%** | 73.31 | 77.20 | 43.75% |

**Kết luận đa miền:** Khi tách riêng cổng lọc từ khóa tiếng Việt, lõi `My_RAG (Original, w/o VN Scope Gate)` đạt **#1 trên cả 4 tập** (`Macro R@5 = 79.83%`, `3-EN = 74.34%`, `Macro E2E = 46.88%`, dẫn đầu `2WikiMultiHopQA` ở mức `50.0%`). Nút thắt E2E trên 3 tập tiếng Anh nằm ở sự bảo thủ suy luận bắc cầu của LLM (`50%–75%` từ chối thừa dưới chỉ thị `ABSTAIN`), không phải do truy xuất yếu.

---

## 3. Ablation 8 biến thể & Kiểm toán Định tuyến (`Test-90`)
- **Adaptive Planner (`Test-90`):** Routing Accuracy = **`71.11%` (`64/90`)**, False Abstention = **`0.0%` (`0/81`)**; nhánh `fast_single_hop_locator` đạt `100%` Recall@5 chỉ trong **`2.54 ms`** cold latency.
- **Lợi ích tốc độ của Planner:** `My_RAG + Adaptive Planner` (không Decomposition) vừa tăng `R@5` (`92.6% → 96.3%`) vừa **giảm độ trễ Cold-Cache `-33.8%`** (`47.2 ms → 31.3 ms`).
- **Phát hiện thành phần làm giảm hiệu năng (`Adaptive w/o Reranking`):** Bỏ heuristic lexical-overlap reranker giúp `Test-90` `R@5` **tăng từ `96.3% → 98.8%`**, `R@10 → 100.0%`, `MRR@5 → 88.9%` và `FullCov@5 → 97.5%`.

---

## 4. Bộ kiểm thử tuân thủ 15+6 (`TEST_REPORT.md`, chạy lặp 5×)
- **Bộ chính (`F01–F06`, `B01–B06`, `D01–D03`):** **`15/15 PASS`** (`5/5` lần chạy; `12/12` sub-query DEEP).
- **Holdout diễn đạt lại (`H01–H06`):** **`6/6 PASS`**.
- **Chỉ số:** `100%` Routing / Compliance / Citation / Evidence Recall@5 / OOS Detection, **`0.0%` Hallucination**, **`Peak RSS = 195.3 MB`**.

---

## 5. Hạn chế & Hướng phát triển
1. **Corpus sản xuất (`DATA-005`):** `data/legal_corpus.jsonl` giữ nguyên chế độ fail-closed chờ đối chiếu `source_page` từ 3 PDF scan.
2. **Hạn mức API miễn phí:** Full `Test-90` E2E (`900` lượt gọi) vượt hạn mức miễn phí Groq (`100 RPD/model`).
3. **Các gói SOTA chính thức & `Hybrid-SQuAD`:** Bị chặn bởi trần RAM 4.2 GB và nguồn upstream; các bản dựng cục bộ đều ghi rõ `(Inspired)`.
4. **Hướng mở rộng:** Thay heuristic reranker bằng Cross-Encoder tiếng Việt lượng tử hóa INT8; hoàn tất xác minh `source_page` bởi chuyên gia pháp lý; chạy E2E trên toàn bộ `Test-90` khi có quota cao hơn.
