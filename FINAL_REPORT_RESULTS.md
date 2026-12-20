# Báo Cáo Kết Quả Thực Nghiệm Hệ Thống RAG (`ReguLens VN`) — Bản Đối Chứng Hai Chiều Đầy Đủ

> **Lưu ý đồng bộ:** Tài liệu này là bản sao đầy đủ sẵn sàng sao chép của [PAPER_BENCHMARK_REPORT.md](file:///d:/RAG/experiments/reports/PAPER_BENCHMARK_REPORT.md). Toàn bộ bảng LaTeX chuẩn `booktabs` được lưu tại [paper_tables.tex](file:///d:/RAG/experiments/reports/paper_tables.tex), log thô tại [bidirectional_raw_logs.json](file:///d:/RAG/experiments/results/bidirectional_raw_logs.json) và [experiment_raw_logs.json](file:///d:/RAG/experiment_raw_logs.json).

---

## 1. Bảng 1 — Thống kê 4 Bộ dữ liệu & Chi phí Tài nguyên (`VERIFIED`)

| Bộ dữ liệu | Miền & Ngôn ngữ | Chunks | RetQs | E2EQs | Dense Idx (`s`) | Graph Idx (`s`) | Peak RSS (`MB`) | Trạng thái |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`LiHuaWorld`** *(HKUDS/MiniRAG)* | Nhật ký hội thoại (EN) | 442 | 150 | 8 | 64.72 | 0.43 | 357.4 | `VERIFIED` |
| **`MultiHop-RAG`** *(NeuroPath)* | Tin tức đa nguồn (EN) | 400 | 120 | 8 | 59.29 | 0.56 | 517.3 | `VERIFIED` |
| **`2WikiMultiHopQA`** *(NeuroPath)* | Wikipedia đa bước (EN) | 400 | 120 | 8 | 63.48 | 0.18 | 372.0 | `VERIFIED` |
| **`ReguLens-VN`** *(`Datasat_in_my_RAG`)* | Pháp luật Lao động (VI) | 250 | 90 | 16 | 40.24 | 0.14 | 456.6 | `VERIFIED` |
| **`Hybrid-SQuAD`** *(RAP-RAG split)* | QA + KG lai (EN) | — | — | — | — | — | — | **`BLOCKED`** *(thiếu đáp án test & KG ngoài)* |

- **Cố định Strict Parity:** `MiniLM-L12-v2` (offline, CPU, `batch_size=1`), `Top-K=5`, `temperature=0`, `seed=42`, generator `qwen/qwen3.8-27b`, giám khảo chéo họ `openai/gpt-oss-120b` (`172` lượt gọi Groq, `127,762` prompt + `6,043` completion tokens, `Valid = 100.0%`). Các gói SOTA chính thức (`graphrag`, `lightrag-hku`, `minirag`, `rap-rag`) ghi nhận **`BLOCKED`** (chưa cài trong `.venv`, vượt ngân sách 4 GB RAM & 8,000 TPM); bản tái lập đồ thị `NetworkX` cục bộ mang hậu tố `_Inspired`.

---

## 2. Bảng 2 — Kết quả Đối chứng Hai Chiều (`Method × Dataset`, `qwen/qwen3.8-27b`)

| Dataset | Phương pháp | R@5 (%) | MRR@5 (%) | nDCG@5 (%) | MH Cov (%) | E2E Acc (%) | EM (%) | F1 (%) | Faith. (%) | Halluc. (%) | E2E Lat (`s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LiHuaWorld** | `NaiveRAG` | 58.79 | 51.99 | 51.03 | **40.00** | **50.00** | **50.00** | **50.00** | **100.00** | **0.00** | 0.96 |
| **LiHuaWorld** | `LightRAG_Inspired` | 62.50 | 52.29 | 52.48 | 20.00 | 37.50 | 37.50 | 37.50 | **100.00** | **0.00** | 0.48 |
| **LiHuaWorld** | `MiniRAG_Inspired` | 58.96 | 48.03 | 49.08 | 16.67 | 25.00 | 25.00 | 25.00 | 87.50 | 12.50 | **0.31** |
| **LiHuaWorld** | `RAP-RAG_Inspired` | 63.12 | 54.15 | 54.02 | 20.00 | 25.00 | 25.00 | 25.00 | 87.50 | 12.50 | 0.61 |
| **LiHuaWorld** | `My_RAG_Method (Original)` | 0.00 | 0.00 | 0.00 | 0.00 | 25.00* | 25.00* | 25.00* | **100.00** | **0.00** | 0.00* |
| **LiHuaWorld** | **`My_RAG_General + Adaptive`** | **75.10** | **68.90** | **67.68** | 23.33 | 37.50 | 37.50 | 37.50 | 87.50 | 12.50 | 0.33 |
| **MultiHop-RAG** | `NaiveRAG` | 50.35 | 58.71 | 46.59 | 23.33 | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | 0.43 |
| **MultiHop-RAG** | `LightRAG_Inspired` | 54.44 | 63.29 | 50.93 | 27.50 | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.31 |
| **MultiHop-RAG** | `MiniRAG_Inspired` | 54.65 | 63.14 | 51.32 | **30.00** | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | 0.38 |
| **MultiHop-RAG** | `RAP-RAG_Inspired` | 54.44 | 65.38 | 52.24 | 27.50 | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | 0.31 |
| **MultiHop-RAG** | `My_RAG_Method (Original)` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **100.00** | **0.00** | 0.00* |
| **MultiHop-RAG** | **`My_RAG_General + Adaptive`** | **61.32** | **76.54** | **60.09** | 29.17 | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | **0.31** |
| **2WikiMultiHopQA** | `NaiveRAG` | 65.00 | 90.44 | 68.03 | 38.33 | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.43 |
| **2WikiMultiHopQA** | `LightRAG_Inspired` | 76.67 | 97.92 | 79.90 | 54.17 | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.29 |
| **2WikiMultiHopQA** | `MiniRAG_Inspired` | 74.38 | 97.50 | 78.69 | 51.67 | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.32 |
| **2WikiMultiHopQA** | `RAP-RAG_Inspired` | 79.38 | 99.17 | 82.81 | 57.50 | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | **0.26** |
| **2WikiMultiHopQA** | `My_RAG_Method (Original)` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **100.00** | **0.00** | 0.00* |
| **2WikiMultiHopQA** | **`My_RAG_General + Adaptive`** | **83.75** | **100.00** | **86.43** | **62.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.29 |
| **ReguLens-VN** | `NaiveRAG` | 57.41 | 43.23 | 44.68 | 33.33 | 62.50 | — | 24.95 | 87.50 | 12.50 | 0.49 |
| **ReguLens-VN** | `LightRAG_Inspired` | 70.37 | 46.81 | 50.96 | 41.67 | 56.25 | — | 23.39 | **93.75** | **6.25** | 0.53 |
| **ReguLens-VN** | `MiniRAG_Inspired` | 74.69 | 54.40 | 58.14 | 70.83 | 62.50 | — | 25.03 | **93.75** | **6.25** | **0.41** |
| **ReguLens-VN** | `RAP-RAG_Inspired` | 72.22 | 43.11 | 49.46 | 45.83 | 62.50 | — | 25.18 | **93.75** | **6.25** | 0.48 |
| **ReguLens-VN** | **`My_RAG_Method (Original)`** | 94.44 | 83.95 | 86.00 | 87.50 | **75.00** | — | **29.11** | **93.75** | **6.25** | 0.42 |
| **ReguLens-VN** | **`My_RAG_General + Adaptive`** | **98.15** | **87.59** | **89.55** | **95.83** | **75.00** | — | 29.09 | **93.75** | **6.25** | 0.51 |
| **4-DS Macro Avg** | `NaiveRAG` / `LightRAG_I` / `MiniRAG_I` / `RAP-RAG_I` / **`My_RAG_Gen+Adap`** | 57.9 / 66.0 / 65.7 / 67.3 / **79.6** | 61.1 / 65.1 / 65.8 / 65.5 / **83.3** | 52.6 / 58.6 / 59.3 / 59.6 / **75.9** | 33.8 / 35.8 / 42.3 / 37.7 / **52.7** | **43.8** / 42.2 / 37.5 / 37.5 / **43.8** | — | — | 96.9 / **98.4** / 95.3 / 95.3 / 95.3 | 3.1 / **1.6** / 4.7 / 4.7 / 4.7 | 0.58 / 0.40 / **0.35** / 0.41 / 0.36 |

---

## 3. Bảng 3 — Ablation Study trên 4 Bộ dữ liệu (`Recall@5 / nDCG@5 / MH Cov`, %)

| Biến thể | `LiHuaWorld` | `MultiHop-RAG` | `2WikiMultiHopQA` | `ReguLens-VN` (+OOS) |
|---|---:|---:|---:|---:|
| **`My_RAG_General` (Full)** | 75.10 / 67.92 / 23.33 | 60.21 / 59.54 / 28.33 | **84.79** / **86.70** / **62.50** | **98.15** / 89.10 / **95.83** (66.7) |
| **`My_RAG_General + Adaptive`** | 75.10 / 67.68 / 23.33 | 61.32 / 60.09 / 29.17 | 83.75 / 86.43 / **62.50** | **98.15** / **89.55** / **95.83** (66.7) |
| `w/o Hybrid & Anchor` | 52.92 / 48.52 / 33.33 | 50.42 / 46.55 / 21.67 | 67.71 / 69.30 / 44.17 | 65.43 / 48.34 / 58.33 (66.7) |
| `w/o Graph Expansion` | **81.46** / **70.95** / **46.67** | **65.49** / **62.43** / **35.83** | 78.75 / 83.26 / 55.83 | 96.91 / 88.36 / 87.50 (66.7) |
| `w/o Abstention Gate` | 75.10 / 67.92 / 23.33 | 60.21 / 59.54 / 28.33 | **84.79** / **86.70** / **62.50** | **98.15** / 89.10 / **95.83** (**0.0**) |
| `My_RAG_Method (Orig. Legal)` | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 94.44 / 86.00 / 87.50 (66.7) |

---

## 4. Kết luận chính & Tham chiếu Biểu đồ / LaTeX

1. **`My_RAG_Method (Original)`** dẫn đầu tuyệt đối trên `ReguLens-VN` (`75.0%` E2E Acc, `100.0%` MH Acc trên `qwen/qwen3.8-27b`; và `56.25%` → `62.50%` trên `openai/gpt-oss-20b`), nhưng thất bại hoàn toàn ngoài miền (`0.0%` Recall@5) do cổng phạm vi pháp lý tiếng Việt từ chối 100% câu hỏi tiếng Anh.
2. **`My_RAG_General + Adaptive`** tổng quát hóa vượt trội ở **tầng Truy xuất trên cả 4/4 tập dữ liệu** (Macro `R@5 = 79.58%` vs `67.29%` của `RAP-RAG_Inspired`, Macro `nDCG@5 = 75.94%` vs `59.63%`, `E2E Lat = 0.36s`, `Peak RSS ≤ 517 MB`), nhưng trên **E2E tiếng Anh** vẫn bị nút thắt **từ chối quá mức (`over_abstain_with_ev`: 14/16 lỗi)** do prompt `ABSTAIN` kiểu pháp lý quá chặt kết hợp cắt ngữ cảnh ngắn (`460/420/340/220/220` ký tự dưới hạn mức `8,000 TPM`).
3. **Biểu đồ & LaTeX:** Xem [fig1_method_x_dataset_comparison.png](file:///d:/RAG/experiments/reports/figures/fig1_method_x_dataset_comparison.png), [fig2_accuracy_latency_ram_pareto.png](file:///d:/RAG/experiments/reports/figures/fig2_accuracy_latency_ram_pareto.png), [fig3_ablation_4datasets_ndcg.png](file:///d:/RAG/experiments/reports/figures/fig3_ablation_4datasets_ndcg.png), và mã LaTeX đầy đủ tại [paper_tables.tex](file:///d:/RAG/experiments/reports/paper_tables.tex).
