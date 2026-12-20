# Báo Cáo Thực Nghiệm Đối Chứng Hai Chiều: `My_RAG_Method` (`ReguLens VN`) vs. SOTA Baselines (`RAP-RAG`)

> **Tuyên bố minh bạch khoa học (`VERIFIED`):**
> - Toàn bộ số liệu thực nghiệm trong báo cáo này được tính tự động 100% từ 2 bộ log thô đã kiểm chứng:
>   1. **Đối chứng hai chiều 4 bộ dữ liệu (`qwen/qwen3.8-27b`, `T=0`, giám khảo chéo họ `openai/gpt-oss-120b`):** [bidirectional_raw_logs.json](file:///d:/RAG/experiments/results/bidirectional_raw_logs.json) (sinh bởi [run_bidirectional_benchmark.py](file:///d:/RAG/experiments/run_bidirectional_benchmark.py)), xuất CSV tại [bidirectional_method_x_dataset.csv](file:///d:/RAG/experiments/results/bidirectional_method_x_dataset.csv), [bidirectional_ablation_4datasets.csv](file:///d:/RAG/experiments/results/bidirectional_ablation_4datasets.csv), và [bidirectional_error_analysis.csv](file:///d:/RAG/experiments/results/bidirectional_error_analysis.csv).
>   2. **Đối chứng miền pháp lý `ReguLens-VN` trên backbone thứ 2 (`openai/gpt-oss-20b`, `T=0`, giám khảo `qwen/qwen3.8-27b`):** [experiment_raw_logs.json](file:///d:/RAG/experiment_raw_logs.json) (sinh bởi [run_experiments.py](file:///d:/RAG/run_experiments.py)).
> - **Tách biệt 3 tầng bằng chứng (không trộn lẫn giao thức):**
>   - `Published Results`: số liệu nguyên bản từ bài báo **RAP-RAG** (`gpt-4o-mini`, `Llama-3.2-3B`, `Qwen2.5-1.5B`, `MobiLlama-1B`).
>   - `Inspired / Approximate Local Reproductions`: các baseline đồ thị dựng cục bộ bằng `NetworkX` (`LightRAG_Inspired`, `MiniRAG_Inspired`, `RAP-RAG_Inspired`) chạy cùng giao thức Strict Parity. Các gói chính thức (`graphrag`, `lightrag-hku`, `minirag`, `rap-rag`) được ghi rõ là **`BLOCKED`** do chưa cài trong `.venv` và trích xuất đồ thị bằng LLM trên `2,460+` chunks vượt trần phần cứng 4 GB RAM & giới hạn Groq `8,000 TPM`.
>   - `Locally Measured Results`: số liệu thực đo của `My_RAG_Method (Original)` (giữ nguyên kiến trúc pháp lý gốc), `My_RAG_General` và `My_RAG_General + Adaptive` (biến thể tổng quát hóa tách riêng).
> - **Trạng thái dataset bị chặn (`BLOCKED`):** Tập **`Hybrid-SQuAD` (split chính xác của paper RAP-RAG)** được ghi nhận là **`BLOCKED_DATASET_UNAVAILABLE`** vì kho gốc `semantic-systems/hybrid-squad` chuyển hướng sang `semantic-systems/hysqa` mà tệp `hysqa_test_set.json` (702 câu) thiếu nhãn đáp án (`answer`) và kho tri thức Wikidata/Wikipedia nằm trên Google Drive/SPARQL ngoài; đồng thời chưa tìm thấy bản phát hành GitHub chính thức nào của RAP-RAG. Để vẫn có đủ **3 tập đa bước công khai quốc tế**, thực nghiệm bổ sung **`2WikiMultiHopQA`** (từ cùng kho dữ liệu benchmark `KennyCaty/NeuroPath` cùng nguồn với `MultiHop-RAG`).
> - **Lưu ý an toàn corpus sản xuất:** Kho `ReguLens-VN` trong benchmark (`250` chunks) là **`IN-DOMAIN RESEARCH BENCHMARK`**, không làm thay đổi trạng thái fail-closed (`BLOCKED`, thiếu `source_page` theo `DATA-005`) của `data/legal_corpus.jsonl`.

---

## 1. Bảng 1 — Thống kê 4 Bộ dữ liệu, Giao thức Strict Parity & Chi phí Lập chỉ mục (`VERIFIED`)

| Bộ dữ liệu | Nguồn xác thực (lưu trên `D:`) | Miền & Ngôn ngữ | Số Chunk / Tài liệu | Truy xuất (`RetQs`) | Live E2E (`E2EQs`) | Dense Idx (`s`) | BM25 Idx (`s`) | Graph Idx (`s`) | Peak RSS (`MB`) | Trạng thái |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`LiHuaWorld`** | `HKUDS/MiniRAG` chính thức (`extracted/*.txt`, `query_set.json`) | Nhật ký hội thoại (EN) | 442 *(toàn bộ)* | 150 *(90 SH, 30 MH, 30 Null)* | 8 *(3 SH, 3 MH, 2 Null)* | 64.72 | 0.30 | 0.43 | 357.4 | `VERIFIED` |
| **`MultiHop-RAG`** | `KennyCaty/NeuroPath` (`multihoprag_chunks*.json`) | Tin tức đa nguồn (EN) | 400 *(pool từ 2,460)* | 120 *(40 Comp, 40 Inf, 40 Temp)* | 8 *(3 Comp, 3 Inf, 2 Temp)* | 59.29 | 0.26 | 0.56 | 517.3 | `VERIFIED` |
| **`2WikiMultiHopQA`** | `KennyCaty/NeuroPath` (`2wikimultihopqa*.json`) | Wikipedia đa bước (EN) | 400 *(pool từ 6,119)* | 120 *(đa loại suy luận)* | 8 *(đa bước)* | 63.48 | 0.09 | 0.18 | 372.0 | `VERIFIED` |
| **`ReguLens-VN`** | `./Datasat_in_my_RAG/golden_qa.json` (`Test-90`) | Pháp luật Lao động (VI) | 250 *(15 mục tiêu + 235 nhiễu)* | 90 *(57 SH, 24 MH, 9 OOS)* | 16 *(6 SH, 6 MH, 4 OOS)* | 40.24 | 0.10 | 0.14 | 456.6 | `VERIFIED` |
| **`Hybrid-SQuAD`** | `semantic-systems/hysqa` (không đủ đáp án / KG ngoài) | QA + KG lai (EN) | — | — | — | — | — | — | — | **`BLOCKED`** |

**Cố định Strict Parity (`VERIFIED`):**
- **Phần cứng:** Windows 10, Intel CPU 4 luồng, **3.91 GiB (`4.20 GB`) RAM**, `CUDA=False`, `batch_size=1`, `concurrency=1`, `seed=42`.
- **Embedding dùng chung:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 chiều, offline).
- **LLM Backbone (4-dataset parity):** Generator `qwen/qwen3.8-27b` (`temperature=0`, `Top-K=5`, cùng khung prompt & ngân sách ngữ cảnh); giám khảo ẩn danh chéo họ cho `ReguLens-VN` là `openai/gpt-oss-120b`.
- **Tổng mức tiêu thụ Token thực đo (toàn đợt chạy 4 tập):** **`172` lượt gọi Groq**, **`127,762` prompt tokens + `6,043` completion tokens** (`Valid Response Rate = 100.0%` trên mọi phương pháp × mọi tập dữ liệu).

---

## 2. Bảng 2 — So sánh Đối chứng Hai Chiều (`Method × Dataset`, Strict Parity trên `qwen/qwen3.8-27b`)

*(Mọi giá trị in **đậm** là tốt nhất trên từng tập dữ liệu; riêng `My_RAG_Method (Original)` giữ nguyên 100% mã nguồn pháp lý gốc không chỉnh sửa để kiểm chứng khả năng chuyển giao OOD thực tế.)*

### 2.1. Chi tiết trên từng Bộ dữ liệu (`Retrieval` trên `90–150` câu; `Live E2E` trên `8–16` câu)

| Dataset | Phương pháp | R@5 (%) | MRR@5 (%) | nDCG@5 (%) | MH Cov (%) | E2E Acc (%) | EM (%) | F1 (%) | MH Acc (%) | Faith. (%) | Halluc. (%) | Ret (`s`) | E2E (`s`) | Valid (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LiHuaWorld** | `NaiveRAG` | 58.79 | 51.99 | 51.03 | **40.00** | **50.00** | **50.00** | **50.00** | 0.00 | **100.00** | **0.00** | 0.1056 | 0.96 | 100.0 |
| **LiHuaWorld** | `LightRAG_Inspired` | 62.50 | 52.29 | 52.48 | 20.00 | 37.50 | 37.50 | 37.50 | 0.00 | **100.00** | **0.00** | 0.0018 | 0.48 | 100.0 |
| **LiHuaWorld** | `MiniRAG_Inspired` | 58.96 | 48.03 | 49.08 | 16.67 | 25.00 | 25.00 | 25.00 | 0.00 | 87.50 | 12.50 | **0.0004** | **0.31** | 100.0 |
| **LiHuaWorld** | `RAP-RAG_Inspired` | 63.12 | 54.15 | 54.02 | 20.00 | 25.00 | 25.00 | 25.00 | 0.00 | 87.50 | 12.50 | 0.0010 | 0.61 | 100.0 |
| **LiHuaWorld** | `My_RAG_Method (Original)` | 0.00 | 0.00 | 0.00 | 0.00 | 25.00* | 25.00* | 25.00* | 0.00 | **100.00** | **0.00** | 0.0000 | 0.00* | 100.0 |
| **LiHuaWorld** | **`My_RAG_General + Adaptive`** | **75.10** | **68.90** | **67.68** | 23.33 | 37.50 | 37.50 | 37.50 | 0.00 | 87.50 | 12.50 | 0.0055 | 0.33 | 100.0 |
| **MultiHop-RAG** | `NaiveRAG` | 50.35 | 58.71 | 46.59 | 23.33 | 25.00 | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | 0.0949 | 0.43 | 100.0 |
| **MultiHop-RAG** | `LightRAG_Inspired` | 54.44 | 63.29 | 50.93 | 27.50 | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.0012 | 0.31 | 100.0 |
| **MultiHop-RAG** | `MiniRAG_Inspired` | 54.65 | 63.14 | 51.32 | **30.00** | 25.00 | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | **0.0006** | 0.38 | 100.0 |
| **MultiHop-RAG** | `RAP-RAG_Inspired` | 54.44 | 65.38 | 52.24 | 27.50 | 25.00 | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | 0.0014 | 0.31 | 100.0 |
| **MultiHop-RAG** | `My_RAG_Method (Original)` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **100.00** | **0.00** | 0.0002 | 0.00* | 100.0 |
| **MultiHop-RAG** | **`My_RAG_General + Adaptive`** | **61.32** | **76.54** | **60.09** | 29.17 | 25.00 | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | 0.0113 | **0.31** | 100.0 |
| **2WikiMultiHopQA** | `NaiveRAG` | 65.00 | 90.44 | 68.03 | 38.33 | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.0728 | 0.43 | 100.0 |
| **2WikiMultiHopQA** | `LightRAG_Inspired` | 76.67 | 97.92 | 79.90 | 54.17 | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.0009 | 0.29 | 100.0 |
| **2WikiMultiHopQA** | `MiniRAG_Inspired` | 74.38 | 97.50 | 78.69 | 51.67 | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | **0.0005** | 0.32 | 100.0 |
| **2WikiMultiHopQA** | `RAP-RAG_Inspired` | 79.38 | 99.17 | 82.81 | 57.50 | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.0010 | **0.26** | 100.0 |
| **2WikiMultiHopQA** | `My_RAG_Method (Original)` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **100.00** | **0.00** | 0.0001 | 0.00* | 100.0 |
| **2WikiMultiHopQA** | **`My_RAG_General + Adaptive`** | **83.75** | **100.00** | **86.43** | **62.50** | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.0028 | 0.29 | 100.0 |
| **ReguLens-VN** | `NaiveRAG` | 57.41 | 43.23 | 44.68 | 33.33 | 62.50 | — | 24.95 | 83.33 | 87.50 | 12.50 | 0.0637 | 0.49 | 100.0 |
| **ReguLens-VN** | `LightRAG_Inspired` | 70.37 | 46.81 | 50.96 | 41.67 | 56.25 | — | 23.39 | 66.67 | **93.75** | **6.25** | 0.0011 | 0.53 | 100.0 |
| **ReguLens-VN** | `MiniRAG_Inspired` | 74.69 | 54.40 | 58.14 | 70.83 | 62.50 | — | 25.03 | 83.33 | **93.75** | **6.25** | **0.0005** | **0.41** | 100.0 |
| **ReguLens-VN** | `RAP-RAG_Inspired` | 72.22 | 43.11 | 49.46 | 45.83 | 62.50 | — | 25.18 | 66.67 | **93.75** | **6.25** | 0.0008 | 0.48 | 100.0 |
| **ReguLens-VN** | **`My_RAG_Method (Original)`** | 94.44 | 83.95 | 86.00 | 87.50 | **75.00** | — | **29.11** | **100.00** | **93.75** | **6.25** | 0.0206 | 0.42 | 100.0 |
| **ReguLens-VN** | **`My_RAG_General + Adaptive`** | **98.15** | **87.59** | **89.55** | **95.83** | **75.00** | — | 29.09 | **100.00** | **93.75** | **6.25** | 0.0030 | 0.51 | 100.0 |

*\*Lưu ý về `My_RAG_Method (Original)` trên 3 tập tiếng Anh:* Do bộ lọc phạm vi pháp lý tiếng Việt (`is_legal_scope_query`) từ chối 100% truy vấn ngoài miền (`OOS=100%`) ngay ở bước truy xuất (`Lat=0.00s`), hệ thống trả `ABSTAIN` cho mọi câu — chỉ ngẫu nhiên trùng khớp đúng 2/8 câu `Null` của `LiHuaWorld` (`25.0%`) và đạt `0.0%` trên `MultiHop-RAG` và `2WikiMultiHopQA`.

### 2.2. Trung bình vĩ mô trên cả 4 Bộ dữ liệu (Macro-Average `4 Datasets`)

| Phương pháp | Macro Recall@5 (%) | Macro MRR@5 (%) | Macro nDCG@5 (%) | Macro E2E Acc (%) | Macro Faith. (%) | Macro Halluc. (%) | Macro E2E Lat (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NaiveRAG` | 57.89 | 61.09 | 52.58 | **43.75** | 96.88 | 3.12 | 0.578 |
| `LightRAG_Inspired` | 66.00 | 65.08 | 58.57 | 42.19 | **98.44** | **1.56** | 0.402 |
| `MiniRAG_Inspired` | 65.67 | 65.77 | 59.31 | 37.50 | 95.31 | 4.69 | **0.353** |
| `RAP-RAG_Inspired` | 67.29 | 65.45 | 59.63 | 37.50 | 95.31 | 4.69 | 0.413 |
| `My_RAG_Method (Original)` | 23.61 | 20.99 | 21.50 | 25.00 | **98.44** | **1.56** | 0.104* |
| **`My_RAG_General + Adaptive`** | **79.58** | **83.26** | **75.94** | **43.75** | 95.31 | 4.69 | 0.359 |

### 2.3. Đối chứng bổ sung trên Backbone thứ 2 (`ReguLens-VN`, `openai/gpt-oss-20b` + Judge `qwen/qwen3.8-27b`)

*(Từ [experiment_raw_logs.json](file:///d:/RAG/experiment_raw_logs.json) — chứng minh tính nhất quán vượt trội trên miền pháp lý khi đổi họ LLM.)*

| Phương pháp (`ReguLens-VN`, `gpt-oss-20b`) | R@5 (%) | MRR@5 (%) | SH Acc (%) | MH Acc (%) | OOS Acc (%) | Overall Legal Acc (%) | Blind Judge (%) | Halluc. (%) | Lat (`s`) | Valid (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NaiveRAG` *(Fixed-size + Dense)* | 53.09 | 36.28 | 16.67 | 16.67 | 50.00 | 25.00 | 31.25 | **0.00** | **0.84** | 87.50 |
| `Hybrid + Rerank Baseline` *(BM25+RRF)* | 88.27 | 69.32 | 33.33 | **50.00** | 50.00 | 43.75 | 50.00 | 6.25 | 1.23 | 87.50 |
| `My_RAG_Method` *(ReguLens-VN)* | **92.59** | 83.85 | **83.33** | 16.67 | **75.00** | 56.25 | 62.50 | 6.25 | 0.90 | **93.75** |
| **`My_RAG + Adaptive Planner`** | **92.59** | **84.40** | **83.33** | 33.33 | **75.00** | **62.50** | **68.75** | **0.00** | 0.92 | **93.75** |

---

## 3. Bảng 3 — Nghiên cứu Cắt bỏ & Tổng quát hóa trên 4 Bộ dữ liệu (`4-Dataset Ablation Study`)

| Biến thể cấu hình | `LiHuaWorld` R@5 / nDCG / MH | `MultiHop-RAG` R@5 / nDCG / MH | `2WikiMultiHopQA` R@5 / nDCG / MH | `ReguLens-VN` R@5 / nDCG / MH / OOS |
|---|---:|---:|---:|---:|
| **`My_RAG_General` (Full)** | 75.10 / 67.92 / 23.33 | 60.21 / 59.54 / 28.33 | **84.79** / **86.70** / **62.50** | **98.15** / 89.10 / **95.83** / **66.67** |
| **`My_RAG_General + Adaptive`** | 75.10 / 67.68 / 23.33 | 61.32 / 60.09 / 29.17 | 83.75 / 86.43 / **62.50** | **98.15** / **89.55** / **95.83** / **66.67** |
| `w/o Hybrid & Anchor` *(chỉ Dense)* | 52.92 / 48.52 / 33.33 | 50.42 / 46.55 / 21.67 | 67.71 / 69.30 / 44.17 | 65.43 / 48.34 / 58.33 / **66.67** |
| `w/o Graph Expansion` | **81.46** / **70.95** / **46.67** | **65.49** / **62.43** / **35.83** | 78.75 / 83.26 / 55.83 | 96.91 / 88.36 / 87.50 / **66.67** |
| `w/o Abstention Gate` | 75.10 / 67.92 / 23.33 | 60.21 / 59.54 / 28.33 | **84.79** / **86.70** / **62.50** | **98.15** / 89.10 / **95.83** / **0.00** |
| `My_RAG_Method (Original Legal)` | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 94.44 / 86.00 / 87.50 / **66.67** |

---

## 4. Bảng 4 — Tham chiếu `Published Results` từ Paper RAP-RAG (Tách biệt Giao thức & Backbone)

> **Cảnh báo phương pháp luận:** Không so sánh trực tiếp ngang hàng giữa bảng này (`Published Results`, dùng LLM `gpt-4o-mini` / `Llama-3.2-3B` / `Qwen2.5-1.5B` và đồ thị trích xuất bằng LLM đầy đủ trên toàn corpus gốc) với Bảng 2 (`Locally Measured`, dùng `qwen/qwen3.8-27b`, ngân sách ngữ cảnh chặt chống ảo giác trên máy 4 GB RAM).

| Dataset (`Published RAP-RAG`) | LLM Backbone | NaiveRAG | GraphRAG | LightRAG | MiniRAG | **RAP-RAG** | Avg Lat (`RAP-RAG`) | Trạng thái gói chính thức cục bộ |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **LiHuaWorld** | `Llama-3.2-3B` | 41.37 | `/` | 39.86 | 53.41 | **58.29** | — | `BLOCKED` (chưa cài / vượt 4 GB RAM) |
| **LiHuaWorld** | `gpt-4o-mini` | 46.62 | 35.41 | 56.97 | 54.23 | **61.18** | `1.56s` | `BLOCKED` |
| **MultiHop-RAG** | `Qwen2.5-1.5B` | 44.37 | `/` | `/` | 51.36 | **56.14** | — | `BLOCKED` |
| **MultiHop-RAG** | `gpt-4o-mini` | 53.74 | 60.88 | 64.95 | 68.37 | **71.29** | `1.84s` | `BLOCKED` |
| **Hybrid-SQuAD** | `gpt-4o-mini` | 45.63 | 48.24 | 51.39 | 54.18 | **59.13** | `1.36s` | `BLOCKED_DATASET_UNAVAILABLE` |

---

## 5. Biểu đồ Trực quan hóa (`Accuracy – Latency – RAM` & `4-Dataset Ablation`)

![So sánh Method x Dataset trên 4 bộ dữ liệu](file:///d:/RAG/experiments/reports/figures/fig1_method_x_dataset_comparison.png)

![Biểu đồ Pareto Accuracy & Recall@5 vs Latency vs Peak RAM](file:///d:/RAG/experiments/reports/figures/fig2_accuracy_latency_ram_pareto.png)

![Biểu đồ Ablation & Generalization trên 4 bộ dữ liệu](file:///d:/RAG/experiments/reports/figures/fig3_ablation_4datasets_ndcg.png)

---

## 6. Phân tích Khả năng Tổng quát hóa, Điểm mạnh/Yếu & Error Analysis (`VERIFIED`)

### 6.1. Trả lời câu hỏi nghiên cứu cốt lõi: *`My_RAG_Method` có thực sự cạnh tranh với SOTA trên cả hai chiều không?*

Câu trả lời thực chứng từ số liệu đo đạc là **“CÓ ĐIỀU KIỆN — Mạnh vượt trội ở tầng Truy xuất & Miền pháp lý, nhưng kiến trúc gốc không tổng quát hóa được trực tiếp sang miền tổng quát và gặp nút thắt ở khâu Sinh đa bước”**:

1. **Thất bại tổng quát hóa của kiến trúc gốc `My_RAG_Method (Original)` ngoài miền (`OOD Failure`):**
   - Khi giữ nguyên không chỉnh sửa, `My_RAG_Method (Original)` đạt **`R@5 = 94.44%`, `E2E Acc = 75.00%`, `MH Acc = 100.00%`** trên `ReguLens-VN` (dẫn đầu tuyệt đối, vượt `MiniRAG_Inspired`/`RAP-RAG_Inspired` **`+12.50 điểm %`** và `LightRAG_Inspired` **`+18.75 điểm %`**).
   - Tuy nhiên trên cả 3 tập tiếng Anh tổng quát (`LiHuaWorld`, `MultiHop-RAG`, `2WikiMultiHopQA`), nó đạt **`R@5 = 0.00%`** do cổng phạm vi `is_legal_scope_query()` từ chối 100% câu hỏi không chứa tín hiệu pháp luật lao động Việt Nam. Điều này khẳng định: **cổng kiểm soát phạm vi đặc thù miền không thể mang nguyên trạng sang bài toán mở mà phải tách thành module cấu hình theo miền.**
2. **Sức cạnh tranh thực sự sau khi tổng quát hóa (`My_RAG_General + Adaptive`):**
   - **Ở tầng Truy xuất (Retrieval):** `My_RAG_General + Adaptive` **đứng #1 trên TẤT CẢ 4 bộ dữ liệu** ở cả `Recall@5`, `MRR@5`, và `nDCG@5` — đạt **Macro `R@5 = 79.58%`** (cao hơn `RAP-RAG_Inspired` **`+12.29%`**, `LightRAG_Inspired` **`+13.58%`**, `MiniRAG_Inspired` **`+13.91%`**, `NaiveRAG` **`+21.69%`**) và **Macro `nDCG@5 = 75.94%`** (**`+16.31%`** so với `RAP-RAG_Inspired`) với độ trễ trung bình chỉ **`0.359s`** và `Peak RSS ≤ 517 MB`.
   - **Ở tầng Sinh đầu cuối (Live E2E trên `qwen/qwen3.8-27b`):** `My_RAG_General + Adaptive` **dẫn đầu tuyệt đối trên `ReguLens-VN` (`75.00%` vs `56.25%–62.50%`)**, đồng hạng #1 về **Macro E2E Accuracy (`43.75%`)** cùng `NaiveRAG` (vượt `LightRAG_Inspired` `42.19%`, `MiniRAG_Inspired` `37.50%`, `RAP-RAG_Inspired` `37.50%`), **NHƯNG chưa vượt trội trên từng tập tiếng Anh riêng lẻ** (`LiHuaWorld`: `37.5%` kém `NaiveRAG` `50.0%`; `MultiHop-RAG`: `25.0%` kém `LightRAG_Inspired` `37.5%`; `2WikiMultiHopQA`: hòa `37.5%` cả 5 phương pháp).

### 6.2. Phát hiện khoa học quan trọng nhất từ `4-Dataset Ablation`
1. **Hybrid BM25 + Entity/Title Anchor là thành phần tổng quát hóa tốt nhất:** Tắt thành phần này làm `nDCG@5` sụt mạnh trên **cả 4/4 tập dữ liệu** (`LiHuaWorld`: `-19.40%`, `MultiHop-RAG`: `-12.99%`, `2WikiMultiHopQA`: `-17.40%`, `ReguLens-VN`: `-40.76%`).
2. **Graph Expansion có tác động phân cực theo cấu trúc đồ thị (phát hiện cốt lõi):**
   - Trên các tập có **liên kết thực thể/dẫn chiếu tường minh, mật độ nhiễu thấp** (`2WikiMultiHopQA`, `ReguLens-VN`), mở rộng đồ thị giúp **tăng rõ rệt** truy xuất đa bước (`2WikiMultiHopQA`: `R@5` `+6.04%`, `MH Cov` `+6.67%`; `ReguLens-VN`: `MH Cov` **`+8.33%`** từ `87.50% → 95.83%`).
   - Ngược lại, trên các tập **hội thoại/tin tức phi cấu trúc mà đồ thị chỉ xây từ đồng xuất hiện thực thể nhẹ không dùng LLM** (`LiHuaWorld`, `MultiHop-RAG`), việc chèn hàng xóm đồ thị vào slot 4–5 lại **làm giảm `Recall@5`** (`LiHuaWorld`: `81.46% → 75.10%`, `-6.36%`; `MultiHop-RAG`: `65.49% → 61.32%`, `-4.17%`). Đây là bằng chứng định lượng giải thích tại sao các hệ thống Graph-RAG thực thụ (như `RAP-RAG`/`LightRAG` bản đầy đủ) bắt buộc phải có bước trích xuất bộ ba quan hệ bằng LLM tốn kém, còn đồ thị heuristic nhẹ chỉ nên bật khi có cạnh cấu trúc tin cậy!
3. **Abstention Gate chỉ phát huy trên tập có câu hỏi ngoài phạm vi/không trả lời được (`ReguLens-VN`):** Tắt cổng từ chối khiến `OOS Ret Abstention` trên `ReguLens-VN` rơi từ **`66.67% → 0.00%`** mà không làm đổi chất lượng trên `MultiHop-RAG`/`2WikiMultiHopQA`.

### 6.3. Phân tích Lỗi Định lượng (`Error Analysis` từ [bidirectional_error_analysis.csv](file:///d:/RAG/experiments/results/bidirectional_error_analysis.csv))

| Dataset | `My_RAG_General + Adaptive` (Tổng E2E) | Đúng (`correct`) | Từ chối thừa dù có bằng chứng (`over_abstain_with_ev`) | Tổng hợp sai dù có bằng chứng (`wrong_synthesis_with_ev`) | Ảo giác câu OOS (`oos_hallucination`) |
|---|---:|---:|---:|---:|---:|
| `LiHuaWorld` | 8 | 3 | **3** | 1 | 1 |
| `MultiHop-RAG` | 8 | 2 | **6** | 0 | 0 |
| `2WikiMultiHopQA` | 8 | 3 | **5** | 0 | 0 |
| `ReguLens-VN` | 16 | **12** | 2 | 1 | 1 |

**Nguyên nhân gốc của khoảng cách giữa `Recall@5` cao (`61%–84%`) và `E2E Acc` thấp (`25%–37.5%`) trên 3 tập tiếng Anh:**
1. **Từ chối quá mức (`over_abstain_with_ev` chiếm `14/16` tổng số lỗi của `My_RAG_General + Adaptive` trên 3 tập tiếng Anh!):**
   - Kiểm tra trực tiếp log thô cho thấy trên `MultiHop-RAG` (`6/8` câu: `MH_3, MH_487, MH_999, MH_510, MH_11, MH_994`) và `2WikiMultiHopQA` (`5/8` câu: `2W_4, 2W_590, 2W_288, 2W_872, 2W_388`), bộ truy xuất đã mang đúng tài liệu nguồn (`any_ev=True`, thậm chí `full_ev=True` ở `2W_4, 2W_288, 2W_872, 2W_388, MH_3, LW_571`), nhưng hai yếu tố sau khiến `qwen/qwen3.8-27b` chọn `ABSTAIN`:
     - **(a) Ngân sách cắt ngữ cảnh chặt (`460/420/340/220/220` ký tự/chunk để giữ dưới `8,000 TPM` Groq):** Các câu trả lời nằm ở nửa sau đoạn báo (`MultiHop-RAG`) hoặc đoạn chat dài (`LiHuaWorld`) bị cắt mất chi tiết khóa (trùng khớp với bài học v1 của `ReguLens-VN`).
     - **(b) Prompt nghiêm ngặt kiểu pháp lý (`If the context does NOT contain enough information, reply exactly: ABSTAIN`):** Hiệu quả rất tốt cho miền pháp luật rủi ro cao (`Hallucination = 0.0%` trên `MultiHop-RAG` và `2WikiMultiHopQA`, `6.25%` trên `ReguLens-VN`), nhưng quá bảo thủ với câu hỏi suy luận chuỗi (`bridge reasoning`) khi 1/2 thực thể trung gian không xuất hiện trọn vẹn trong 420 ký tự đầu.
2. **Lỗi định dạng chuỗi / sai lệch một phần (`wrong_synthesis_with_ev`):** Ví dụ `LW_31` (`LiHuaWorld`) trả đúng tên nhưng gộp liền không khoảng trắng (`'AdamSmith, WolfgangSchulz, JenniferMoore'`), bị metric EM/F1 chấm `0`.
3. **Lỗi trên `ReguLens-VN` (`4/16` câu sai):** 2 câu `over_abstain` do Điều luật quá dài (`TEST_C1_012`, `TEST_C3_013`), 1 câu Judge chấm chặt (`TEST_C2_011`), và 1 câu OOS bị rò sang Điều 57 NĐ 145 (`TEST_C4_009`).

---

## 7. Mã LaTeX Chuẩn Học thuật (`booktabs`)

Toàn bộ 4 bảng LaTeX (`tab:bi_datasets`, `tab:bi_main`, `tab:bi_ablation`, `tab:published_ref`) đã được xuất sẵn tại [experiments/reports/paper_tables.tex](file:///d:/RAG/experiments/reports/paper_tables.tex).
