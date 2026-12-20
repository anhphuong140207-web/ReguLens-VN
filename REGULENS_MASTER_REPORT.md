# Báo Cáo Tổng Hợp Toàn Diện — Hệ Thống RAG Pháp Lý ReguLens VN

- **Ngày tổng hợp:** 2026-12-12
- **Kho mã nguồn:** `d:\RAG` (Nhánh Git: `data`, Commit: `a6f34dda509ddbf18e90e81910aa0441b54f6488`)
- **Phạm vi hợp nhất (Tài liệu duy nhất — Single Source of Truth cho báo cáo):** Hợp nhất toàn bộ nội dung từ [RAG_BENCHMARK_DECISIONS.md](file:///d:/RAG/RAG_BENCHMARK_DECISIONS.md), [data_quality_report.md](file:///d:/RAG/experiments/dataset/data_quality_report.md), [PAPER_BENCHMARK_REPORT.md](file:///d:/RAG/experiments/reports/PAPER_BENCHMARK_REPORT.md), [FINAL_REPORT_RESULTS.md](file:///d:/RAG/FINAL_REPORT_RESULTS.md), và [paper_tables.tex](file:///d:/RAG/experiments/reports/paper_tables.tex) vào một tệp thống nhất gồm:
  1. Tóm tắt điều hành, hồ sơ phần cứng & bảng trạng thái `VERIFIED` / `BLOCKED`.
  2. Kiểm toán dữ liệu, toàn vẹn pháp lý & độ trung thực baseline (`Gate 1` + `Datasat_in_my_RAG` 120 câu).
  3. Benchmark thiết kế hệ thống RAG 10 bước theo quy trình 4 nhịp/bước (`BENCH-001`).
  4. Thực nghiệm In-domain trên `ReguLens-VN` (Backbone `openai/gpt-oss-20b` + Judge `qwen/qwen3.8-27b` + bảo tồn thất bại v1).
  5. Thực nghiệm Đối chứng Hai chiều trên 4 Bộ dữ liệu (`LiHuaWorld` × `MultiHop-RAG` × `2WikiMultiHopQA` × `ReguLens-VN`, Backbone `qwen/qwen3.8-27b` + Judge `openai/gpt-oss-120b`), Ablation 4 tập, Biểu đồ & Error Analysis định lượng.
  6. Kiến trúc tổng thể, Runbook tái lập toàn bộ thực nghiệm & toàn bộ mã bảng LaTeX (`booktabs`).

> **Tuyên bố minh bạch khoa học (`VERIFIED`):**
> - 100% số liệu trong báo cáo được tính tự động từ các tệp log thô cục bộ: [results/benchmarks/step*.json](file:///d:/RAG/results/benchmarks), [dataset_statistics.json](file:///d:/RAG/experiments/dataset/dataset_statistics.json), [experiment_raw_logs.json](file:///d:/RAG/experiment_raw_logs.json), và [bidirectional_raw_logs.json](file:///d:/RAG/experiments/results/bidirectional_raw_logs.json).
> - Tách biệt tuyệt đối 3 tầng bằng chứng: **`Published Results`** (paper RAP-RAG gốc), **`_Inspired` Local Reproductions** (tái lập đồ thị `NetworkX` cục bộ), và **`Locally Measured Results`** (`My_RAG_Method (Original)` và `My_RAG_General + Adaptive`).
> - Các hạng mục bất khả thi về dữ liệu/hạ tầng được ghi rõ **`BLOCKED`**: (i) `Hybrid-SQuAD` (split chính xác của RAP-RAG), (ii) các gói SOTA chính thức (`graphrag`, `lightrag-hku`, `minirag`, `rap-rag`), (iii) mô hình nặng vượt 4 GB RAM (`BAAI/bge-m3`, `bge-reranker-v2-m3`, SLM 3B–7B cục bộ), và (iv) cổng phát hành sản xuất `data/legal_corpus.jsonl` (`DATA-005` thiếu `source_page`).

---

## Mục Lục
1. [Phần I — Tóm tắt Điều hành, Hồ sơ Phần cứng & Bảng Quyết định 10 Bước](#phần-i--tóm-tắt-điều-hành-hồ-sơ-phần-cứng--bảng-quyết-định-10-bước)
2. [Phần II — Kiểm toán Dữ liệu, Toàn vẹn Pháp lý & Trạng thái Corpus (Gate 1)](#phần-ii--kiểm-toán-dữ-liệu-toàn-vẹn-pháp-lý--trạng-thái-corpus-gate-1)
3. [Phần III — Benchmark Thiết kế Hệ thống RAG 10 Bước (Data-Driven, 4 Nhịp/Bước)](#phần-iii--benchmark-thiết-kế-hệ-thống-rag-10-bước-data-driven-4-nhịpbước)
4. [Phần IV — Thực nghiệm In-Domain trên `ReguLens-VN` (Backbone `openai/gpt-oss-20b`)](#phần-iv--thực-nghiệm-in-domain-trên-regulens-vn-backbone-openaigpt-oss-20b)
5. [Phần V — Thực nghiệm Đối chứng Hai Chiều trên 4 Bộ Dữ liệu (`SOTA × ReguLens-VN`)](#phần-v--thực-nghiệm-đối-chứng-hai-chiều-trên-4-bộ-dữ-liệu-sota--regulens-vn)
6. [Phần VI — Kiến trúc Tổng thể, Runbook Tái lập & Danh mục Hiện vật](#phần-vi--kiến-trúc-tổng-thể-runbook-tái-lập--danh-mục-hiện-vật)
7. [Phần VII — Toàn bộ Mã Bảng LaTeX Chuẩn Học thuật (`booktabs`)](#phần-vii--toàn-bộ-mã-bảng-latex-chuẩn-học-thuật-booktabs)

---

# Phần I — Tóm tắt Điều hành, Hồ sơ Phần cứng & Bảng Quyết định 10 Bước

## 1.1. Tóm tắt Kết luận Cốt lõi (`Executive Summary`)
1. **Trên bộ dữ liệu tự xây dựng `ReguLens-VN` (`Datasat_in_my_RAG`):** `My_RAG_Method` và biến thể `Adaptive Planner` đứng **#1 trên cả 2 họ LLM backbone độc lập**:
   - Trên **`qwen/qwen3.8-27b`** (Judge chéo họ `openai/gpt-oss-120b`, `Valid=100%`): đạt **`Recall@5 = 94.44%–98.15%`**, **`nDCG@5 = 86.00%–89.55%`** trên toàn bộ `Test-90`; đạt **`E2E Acc = 75.00%`**, **`Multi-hop Acc = 100.00%`** trên `Test-Sub16` (vượt `NaiveRAG`/`MiniRAG_Inspired`/`RAP-RAG_Inspired` `+12.50%` và `LightRAG_Inspired` `+18.75%`).
   - Trên **`openai/gpt-oss-20b`** (Judge `qwen/qwen3.8-27b`): đạt **`Overall Legal Acc = 62.50%` (`68.75%` Blind Judge)**, **`Hallucination = 0.00%`**, độ trễ **`0.92s`** (vượt `NaiveRAG` `+37.50%` và `Hybrid + Rerank` `+18.75%`).
2. **Khả năng tổng quát hóa sang các bộ dữ liệu SOTA quốc tế (`LiHuaWorld`, `MultiHop-RAG`, `2WikiMultiHopQA`):**
   - Kiến trúc gốc **`My_RAG_Method (Original)`** **không tổng quát hóa được trực tiếp ngoài miền** (`R@5 = 0.00%` trên 3 tập tiếng Anh) vì cổng phạm vi pháp lý tiếng Việt `is_legal_scope_query()` từ chối 100% câu hỏi ngoài miền.
   - Sau khi tách thành biến thể tổng quát **`My_RAG_General + Adaptive`**, hệ thống **đứng #1 ở tầng Truy xuất trên cả 4/4 bộ dữ liệu** (`Macro R@5 = 79.58%` vs `67.29%` của `RAP-RAG_Inspired`, `Macro nDCG@5 = 75.94%` vs `59.63%`, `Macro E2E Lat = 0.36s`), nhưng ở tầng Sinh E2E trên 3 tập tiếng Anh mới đồng hạng #1 (`Macro E2E Acc = 43.75%` cùng `NaiveRAG`) do **`14/16` lỗi là từ chối quá mức (`over_abstain_with_ev`)** dưới ngân sách ngữ cảnh chặt `8,000 TPM` + prompt `ABSTAIN` kiểu pháp lý.
3. **An toàn sản xuất:** Toàn bộ unit test đạt **`65 passed, 6 skipped`**, `scripts/memory_check.py` đạt **`warnings=0 errors=0`**, nhưng cổng triển khai pháp lý sản xuất (`data/legal_corpus.jsonl`) vẫn giữ nguyên trạng thái **`BLOCKED` (fail-closed)** theo `DATA-005` do thiếu xác minh `source_page` của con người.

## 1.2. Hồ sơ Phần cứng & Môi trường Thực thi (`VERIFIED`)

| Hạng mục | Giá trị thực đo | Ràng buộc kỹ thuật áp dụng |
|---|---|---|
| **Hệ điều hành & Python** | Windows 10 (`10.0.19045-SP0`), `.venv` Python `3.11.9` | PowerShell 5.1; `pytest`: **`65 passed, 6 skipped`** |
| **CPU & GPU** | Intel64 Family 6 Model 69 Stepping 1 (**4 luồng logic**), **`CUDA: False`** | Thuần CPU, `batch_size=1`, `concurrency=1`, `seed=42` |
| **RAM vật lý** | **`3.91 GiB` (`4.20 GB`) tổng** (`0.36–1.5 GiB` khả dụng) | Không nạp đồng thời 2 model nặng; Peak RSS mọi lượt chạy giữ `321.9–520.5 MB` |
| **Ổ đĩa trống** | `C:` `~1.09 GB`, **`D:` `~17.4 GB`** | Toàn bộ dataset tải ngoài & cache nằm trên ổ `D:` |
| **Model offline cục bộ** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384d), `EasyOCR vi`, `RapidOCR ONNX` | Chạy offline (`HF_HUB_OFFLINE=1`) |
| **API cấu hình (`.env`)** | `GROQ_API_KEY`: **SET** (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, trần `8,000 TPM` / `200,000 TPD`); `MODEL_PROXY_API_KEY`: HTTP `401`; `OPENAI_API_KEY` / `GEMINI_API_KEY`: **NOT SET** | Thực nghiệm Live LLM dùng Groq (`temperature=0`, `concurrency=1`) |
| **Gói SOTA & Vector DB** | **Có sẵn:** `rank-bm25`, `sentence-transformers`, `torch`, `networkx`, `scipy`, `sklearn`, `sqlite3`, `PyMuPDF`, `pypdf`, `easyocr`, `rapidocr-onnxruntime`, `docling`, `streamlit` · **Chưa cài (`BLOCKED`):** `graphrag`, `lightrag-hku`, `minirag`, `rap-rag`, `faiss`, `chromadb`, `qdrant`, `ollama`, `llama-cpp-python` | Không gán tên chính thức cho bản tái lập cục bộ; gắn rõ hậu tố `_Inspired` |

## 1.3. Bảng Chốt Quyết định Kiến trúc 10 Bước (`BENCH-001`, `VERIFIED`)

| Bước | Thành phần | Phương án đã chốt | Số liệu thực đo nổi bật |
|---|---|---|---|
| **1** | Ingestion / OCR | **`Hybrid PyMuPDF (text-layer) + EasyOCR (vi, đơn luồng)`** + review gate | Digital `0.044 s/pg` (nhanh hơn `pypdf` 5.1×); Scan giữ **`29.12%`** dấu tiếng Việt (`Similarity=0.896`, `Peak RSS=445.2 MB`) vs OCR cũ `extracted_32` (`6.80%` dấu, `CER=0.729`) |
| **2** | Normalization & Dedup | **`P2_regulens_nfc_safe_structural`** (NFC + tách nhiễu trang + exact same-doc dedup) | Giảm **`100.0%`** nhiễu (`2,886 → 0`), bảo toàn **`100%`** `%` và **`7/7`** canonical (`3,622 doc/s`, `127.1 MB`) |
| **3** | Chunking | **`C3_legal_article_hybrid_480tok`** (theo ranh giới `Điều`, sub-split `Khoản` khi `>480 tok` + breadcrumb) | **`100%`** trọn vẹn Điều/locator/trang, **`96.6%`** chunk `≤512 tok` (`323` chunks, `0.62%` mảnh vụn) |
| **4** | Embedding | **`paraphrase-multilingual-MiniLM-L12-v2` (`int8`)** + BM25 | Nén **`3.96×`** kích thước vector (`450 → 113.7 KB`), **`0.000`** suy hao `MRR@5`/`nDCG@5`; `bge-m3` là `BLOCKED_BY_HARDWARE` |
| **5** | Vector DB & RBAC | **`SQLite WAL` (RBAC Pre-Filter) + `NumPy int8`** (`Qdrant` khi `>50k`) | `N=5,000`: **`Recall@10=1.0000`**, **`2.11 ms`** P50, **`1.85 MB`** RAM/disk, **`0`** rò rỉ (vs Post-Filter `BallTree` tụt `R@10=0.7100`) |
| **6** | Retrieval | **`R4_Weighted_Hybrid_Plus_LocatorBoost`** (`0.55 BM25 + 0.45 Dense + Locator Boost`) | **`Hit@1=0.786`**, **`MRR@5=0.893`**, **`nDCG@5=0.904`** (`+0.10 ms`) |
| **7** | Reranking & Filtering | **`RR1_LegalFeature_Plus_AbstainGate`** + `expand_context` | Nâng OOS Abstain `0% → 100%` (`+0.11 ms`, `0 MB` RAM phụ); loại `SentenceMaxSim` CPU (`4.41s/query`) |
| **8** | LLM & Prompting | **2 tầng:** Cloud LLM (Groq/Gemini, Citation Contract) + **`Extractive Strict-Contract Fallback`** | Tầng dự phòng offline: **`100%`** Citation/Quote Grounding, **`0%`** ảo giác, `\$0`, `49.3 ms` |
| **9** | E2E Evaluation | **Kỹ thuật:** `PASS` (`ReguLens-VN`: `75.0%` trên `qwen3.8-27b`; `62.5%`/`68.8%` Judge trên `gpt-oss-20b`); **Production:** **`BLOCKED`** | `100%` RBAC Zero-Leakage; cổng sản xuất giữ fail-closed chờ `DATA-005` |
| **10** | Deployment | **Local 4 GB:** `Streamlit` (`app.py`) + `SQLite` Feedback + `src/integrity.py` · **Server ≥16 GB:** `FastAPI` + `Qdrant` | Tổng RAM thực đo `321.9–520.5 MB`; `memory_check.py`: `0 warnings, 0 errors` |

---

# Phần II — Kiểm toán Dữ liệu, Toàn vẹn Pháp lý & Trạng thái Corpus (Gate 1)

*(Script kiểm toán chỉ đọc: [experiments/gate1_audit.py](file:///d:/RAG/experiments/gate1_audit.py); báo cáo chi tiết: [data_quality_report.md](file:///d:/RAG/experiments/dataset/data_quality_report.md); thống kê JSON: [dataset_statistics.json](file:///d:/RAG/experiments/dataset/dataset_statistics.json).)*

## 2.1. Kiểm toán Toàn vẹn & Mã băm SHA-256 (`Datasat_in_my_RAG/` & `data/`)

| Tệp nguồn | SHA-256 | Trạng thái & Ghi chú |
|---|---|---|
| `Datasat_in_my_RAG/ReguLens_all_120_questions.txt` | `514715ee0402bf06ebd0af42b0fdbf8ef1f3a5f27e86622a77ca8b72fe7dde8f` | `120` câu, `0` lỗi UTF-8, `0` mojibake (`dev + test == all_120`) |
| `Datasat_in_my_RAG/ReguLens_dev_questions.txt` | `87d7771b9366931db8fb3c02bf01c2be8b6dc5ab12813bfc7d15e69c0a28b441` | `30` câu dev (`0` chồng lấn test) |
| `Datasat_in_my_RAG/ReguLens_test_questions.txt` | `6b03242a67000bebde902cf6b338d8900c00668b12cd2c7c59a4ead745360cca` | `90` câu held-out test |
| `Datasat_in_my_RAG/ReguLens_expected_evidence.txt` | `b44b4009a9a47297f67000886d807d3c59aa4b35be2fcee97e459991831d1201` | Mã `Gold candidate` + rubric `Expected` |
| `data/legal_corpus.jsonl` | `c05eddf7dfda6dace75e2f6f4ccd52fb328e8f899f12f962031d678558359a4c` | `7` bản ghi canonical (`6` truy xuất + `1` provenance_only), **0/7 qua cổng production** (thiếu `source_page`) |
| `data/review/legal_clause_candidates.jsonl` | `8764a9d3cb69cd7301e52ca184ae98d83f13bbbe88ac8c3c24d680a5c676dc88` | `5,713` bản ghi ứng viên (review-only) |
| `data/review/legal_clause_candidates_32.jsonl` | `ca0ede17c48882b38c29e9ce45ff7523e58d3136be0f57577d75d07eddb4b93f` | `11,061` bản ghi ứng viên OCR (review-only) |

## 2.2. Thống kê Phân bổ Câu hỏi (`ReguLens-VN-120`) & Khoảng trống Corpus

| Split | Tổng | Single-hop | Multi-hop | Multi-Art. / Cross-Doc | Out-of-Scope (`NONE`) | Conditional (`C3`) | Temporal / Conflicting | Độ dài TB (`tokens`, min–max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dev`** | 30 | 25 | 2 | 1 / 0 | 3 | 5 | 0 | 24.3 (14–38) |
| **`test`** | 90 | 57 | 24 | 17 / 9 | 9 | 15 | 0 | 28.7 (12–44) |
| **Tổng** | **120** | **82** | **26** | **18 / 9** | **12** | **20** | **0** | **27.6 (12–44)** |

- **Kiểm tra rò rỉ & trùng lặp:** `0` trùng lặp chính xác; `0` cặp gần trùng chéo `dev ↔ test` (`Jaccard ≥ 0.70`); `5` cặp gần trùng khuôn câu trong cùng `test C1` (hỏi các Khoản khác nhau của Điều 25/107/108 — hợp lệ).
- **Khoảng trống độ phủ Production vs Research:**
  - `108` câu in-scope yêu cầu **15 Điều luật** (`BLLD: 24, 25, 26, 27, 105, 107, 108, 113, 114`; `ND145: 59, 60, 61, 62, 65, 66`).
  - Corpus sản xuất `data/legal_corpus.jsonl` hiện chỉ có **6 Điều** (`BLLD: 25, 107, 113`; `ND145: 60, 61, 66`), phủ **`63/108` (`58.3%`)** câu in-scope và thiếu `source_page`.
  - Kho ứng viên (`41` PDF / `16,774` chunks; `12,165` thiếu `source_url`, `16,774` thiếu `source_page` xác minh, `5,086` cần rà soát chính tả, `980` nhóm xung đột cấu trúc) phủ đủ `15/15` Điều nhưng **chỉ dùng cho `IN-DOMAIN RESEARCH BENCHMARK`**, tuyệt đối không tự động nâng cấp lên production.

---

# Phần III — Benchmark Thiết kế Hệ thống RAG 10 Bước (Data-Driven, 4 Nhịp/Bước)

## Bước 1 — Thu thập & Trích xuất dữ liệu ([step1_ingestion.py](file:///d:/RAG/scripts/benchmarks/step1_ingestion.py))
- **Mẫu kiểm thử:** 2 trang PDF số (`LUAT41_2024_BHXH.pdf` tr.1, `LUAT50_2024_CONG_DOAN.pdf` tr.1) + 2 trang PDF scan đối chiếu canonical (`18-vbhn-vpqh.pdf` tr.11 Điều 25; `145.signed.pdf` tr.45 Điều 60).

| Engine / Pipeline | Digital / Scan Valid | Diacritic (Digital / Scan) | Legal Struct Hit | Scan CER (tb / Đ.25) | Scan Similarity (tb / Đ.25) | Tốc độ Digital / Scan (`s/pg`) | Peak RSS (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pypdf` | 100% / 0% | 29.24% / 0.00% | 50.0% | 1.000 / 1.000 | 0.000 / 0.000 | 0.225 / 0.111 | 174.2 |
| `PyMuPDF` | 100% / 0% | 28.77% / 0.00% | 50.0% | 1.000 / 1.000 | 0.000 / 0.000 | **0.044** / 0.005 | **127.6** |
| `legacy_extracted32_draft` | 100% / 100% | 28.77% / **6.80%** | 50.0% | 0.729 / 0.631 | 0.619 / 0.643 | 0.028 / 0.013 | 129.1 |
| `Hybrid PyMuPDF + RapidOCR (default)` | 100% / 100% | 28.77% / **0.16%** | 50.0% | 0.568 / 0.349 | 0.640 / 0.720 | 0.030 / 27.08 | 173.4 |
| `Hybrid PyMuPDF + RapidOCR (latin)` | 100% / 100% | 28.77% / **11.00%** | 50.0% | 0.551 / 0.284 | 0.672 / 0.772 | 0.042 / **14.18** | 156.2 |
| **`Hybrid PyMuPDF + EasyOCR (vi, 120dpi)`** | **100% / 100%** | **28.77% / 29.12%** | **100.0%** | **0.404 / 0.199** | **0.820 / 0.896** | **0.050** / 52.48 | 445.2 |

## Bước 2 — Làm sạch & Chuẩn hóa ([step2_normalization.py](file:///d:/RAG/scripts/benchmarks/step2_normalization.py), `16,781` bản ghi)

| Pipeline | Noise Reduction | Legal Ref Preserved | `%` Preserved | Canonical (7/7) | Same-Doc Dups | Cross-Collisions | Speed (`doc/s`) | Peak RSS (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0_raw_baseline` | 0.0% | 100.0% | 100.0% | 7/7 | 320 | 101 | 5,388.9 | 126.9 |
| `P1_basic_regex_exact_dedup` | 70.9% | 100.0% | 100.0% | 7/7 | 322 | 101 | 4,640.8 | 126.9 |
| **`P2_regulens_nfc_safe_structural`** | **100.0%** | **99.85%** | **100.0%** | **7/7** | **323** | **103** | **3,622.1** | **127.1** |
| `P3_aggressive_strip_near_dedup` | 99.97% | 99.85% | **0.0%** | **4/7 (HỎNG)** | 347 | **584** | 3,440.1 | 216.1 |

## Bước 3 — Phân đoạn văn bản ([step3_chunking.py](file:///d:/RAG/scripts/benchmarks/step3_chunking.py), `5` bộ luật / `335` trang)

| Chiến lược Chunking | Chunks | Token `P50 / P90 / P95 / Max` | `> 512 tok` | `< 40 tok` | Article Integrity | Locator | Page Trace | Build (`ms`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `C1_fixed_320w_ov48` | 571 | 463 / 464 / 464 / 464 | **0.0%** | 0.18% | 0.2% | 0.5% | 65.2% | 179.1 |
| `C2_recursive_1500c_ov200` | 496 | 450 / 755 / 805 / 989 | 25.0% | 0.0% | 0.4% | 20.8% | 73.4% | 132.9 |
| **`C3_legal_article_hybrid_480tok`** | **323** | **286 / 458 / 476 / 1,114** | **3.4%** | **0.62%** | **100.0%** | **100.0%** | **100.0%** | 187.7 |
| `C4_clause_micro_parent_child` | 940 | 87 / 226 / 306 / 1,112 | 1.2% | **12.77%** | 100.0% | 100.0% | 100.0% | **38.3** |

## Bước 4 — Mô hình nhúng ([step4_embedding.py](file:///d:/RAG/scripts/benchmarks/step4_embedding.py), `300` chunks × `20` câu)

| Model / Biểu diễn | Dim / MaxSeq | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR@5 | nDCG@5 | In vs Out Top1 | Latency P50 (`ms`) | Vec Size (`KB`) | Peak RSS (`MB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BM25Okapi` (ref) | — / ∞ | **0.714** | **1.000** | 1.000 | **0.976** | **0.833** | **0.859** | 24.68 vs 10.56 | **1.21** | 0.0 | **179.3** |
| `TF-IDF + TruncatedSVD-256` | 256 / ∞ | 0.643 | **1.000** | 1.000 | 0.952 | 0.798 | 0.812 | 0.606 vs 0.326 | 13.12 | 300.0 | 210.3 |
| `MiniLM-L12-v2 (fp32)` | 384 / 128 | 0.643 | 0.714 | 1.000 | **0.976** | 0.736 | 0.777 | **0.672 vs 0.377** | 65.14 | 450.0 | 456.0 |
| **`MiniLM-L12-v2 (int8)`** | **384 / 128** | **0.643** | **0.714** | **1.000** | **0.976** | **0.736** | **0.777** | **0.672 vs 0.377** | 65.62 | **113.7** | 456.0 |
| `BAAI/bge-m3` / `e5-large` | 1024 / 8192 | — | — | — | — | — | — | — | — | — | `BLOCKED_BY_HARDWARE` |

## Bước 5 — Lưu trữ & Phân quyền RBAC ([step5_vectordb_rbac.py](file:///d:/RAG/scripts/benchmarks/step5_vectordb_rbac.py), `N = 5,000`, `384-d`)

| Backend / Chỉ mục | Recall@10 (RBAC) | RBAC P50 / P95 (`ms`) | Build (`ms`) | Disk (`MB`) | Vector RAM (`MB`) | RBAC Leaks | Starvation |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NumPy Flat float32 + Pre-Filter` | **1.0000** | **1.75** / **2.39** | **4.13** | 7.32 | 7.32 | **0** | 0/20 |
| **`NumPy Scalar-Quantized int8 + Pre-Filter`** | **1.0000** | **2.11** / **4.42** | 32.96 | **1.85** | **1.85** | **0** | 0/20 |
| `SQLite ACID Metadata + float16 BLOB` | **1.0000** | 15.04 / 17.59 | 254.80 | 5.22 | 3.66 | **0** | 0/20 |
| `Sklearn BallTree (Post-Filter RBAC)` | **0.7100** | 4.41 / 5.33 | 586.53 | — | 7.32 | 0 | **18/20** |

## Bước 6–10 — Truy xuất, Tái xếp hạng, LLM Grounding & Triển khai ([step6_7_retrieval_rerank.py](file:///d:/RAG/scripts/benchmarks/step6_7_retrieval_rerank.py), [step8_9_llm_e2e.py](file:///d:/RAG/scripts/benchmarks/step8_9_llm_e2e.py))

| Giai đoạn / Phương pháp | Hit@1 | Hit@3 | Hit@5 | MRR@5 | nDCG@5 | OOS Abstain | False Abstain | Latency P50 (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B6: `R1_BM25_only` | 0.714 | 1.000 | 1.000 | 0.833 | 0.859 | 16.7% | 0.0% | 1.66 |
| B6: `R2_Dense_MiniLM_only` | 0.643 | 0.714 | 1.000 | 0.736 | 0.777 | 0.0% | 0.0% | 0.12 |
| B6: `R3_Hybrid_RRF_k60` | 0.714 | 1.000 | 1.000 | 0.845 | 0.868 | 0.0% | 0.0% | 0.03 |
| **B6: `R4_Weighted_Hybrid_Plus_LocatorBoost`** | **0.786** | **1.000** | **1.000** | **0.893** | **0.904** | 0.0% | 0.0% | **0.10** |
| **B7: `RR1_LegalFeature_Plus_AbstainGate`** | **0.786** | 0.929 | 0.929 | **0.857** | **0.859** | **100.0% (6/6)** | 7.1% | **0.11** |
| B7: `RR2_MiniLM_SentenceMaxSim` *(loại)* | 0.357 | 0.857 | 0.929 | 0.601 | 0.663 | 0.0% | 0.0% | **4,414.85** |

- **Nghiệm thu E2E kỹ thuật (24 ca gồm 4 ca bẫy RBAC):** `In-Scope Hit@1 = 78.6%`, `Hit@5 = 92.9%`, **`OOS Abstain = 100%`**, **`RBAC Zero-Leakage = 100%` (0/4 rò rỉ)**, **`Citation/Quote Grounding = 100%`**, `P50 = 49.3 ms`, `Peak RSS = 520.5 MB`.

---

# Phần IV — Thực nghiệm In-Domain trên `ReguLens-VN` (Backbone `openai/gpt-oss-20b`)

*(Script: [run_experiments.py](file:///d:/RAG/run_experiments.py); log thô: [experiment_raw_logs.json](file:///d:/RAG/experiment_raw_logs.json); CSV: [benchmark_results.csv](file:///d:/RAG/experiments/results/benchmark_results.csv), [ablation_results.csv](file:///d:/RAG/experiments/results/ablation_results.csv), [error_analysis.csv](file:///d:/RAG/experiments/results/error_analysis.csv).)*

- **Giao thức Strict Parity:** Corpus `250` điều luật (`IN-DOMAIN RESEARCH BENCHMARK`), Retrieval đầy đủ **`Test-90`**, Live E2E **`Test-Sub16`** (`6 SH + 6 MH + 4 OOS`), `MiniLM-L12-v2`, Generator Groq `openai/gpt-oss-20b` (`T=0`), Blind Judge `qwen/qwen3.8-27b` (`86` lượt gọi API, `83,931` prompt / `6,067` completion tokens, `Peak RSS = 321.9 MB`).

## 4.1. Bảng So sánh Chính trên `ReguLens-VN` (`openai/gpt-oss-20b`)

| Phương pháp | `Test-90` R@5 (%) | `Test-90` MRR@5 (%) | `Test-90` FullCov (%) | Single-hop Acc (%) | Multi-hop Acc (%) | OOS Refusal (%) | **Overall Legal Acc (%)** | **Blind Judge (%)** | Citation Acc (%) | Halluc. (%) | Avg Lat (`s`: Ret+Gen) | Valid (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NaiveRAG` *(Fixed + Dense)* | 53.09 | 36.28 | 49.38 | 16.67 | 16.67 | 50.00 | 25.00 | 31.25 | 41.67 | **0.00** | **0.84** *(0.062+0.78)* | 87.50 |
| `Hybrid + Rerank Baseline` | 88.27 | 69.32 | 86.42 | 33.33 | **50.00** | 50.00 | 43.75 | 50.00 | 58.33 | 6.25 | 1.23 *(0.003+1.22)* | 87.50 |
| **`My_RAG_Method`** *(ReguLens-VN)* | **92.59** | 83.85 | **91.36** | **83.33** | 16.67 | **75.00** | 56.25 | 62.50 | **75.00** | 6.25 | 0.90 *(0.023+0.88)* | **93.75** |
| **`My_RAG + Adaptive Planner`** | **92.59** | **84.40** | **91.36** | **83.33** | 33.33 | **75.00** | **62.50** | **68.75** | **75.00** | **0.00** | 0.92 *(**0.003**+0.92)* | **93.75** |

*Chi phí lập chỉ mục:* `My_RAG_Method` lập chỉ mục trong **`37.99s`** (`0.374 MB` lưu trữ), nhanh hơn **3.27×** và gọn hơn **2.97×** so với `NaiveRAG` (`124.32s`, `1.11 MB`).

## 4.2. Ablation Study & Bảo tồn Thất bại v1 (`ReguLens-VN`, `openai/gpt-oss-20b`)

| Biến thể cấu hình | `Test-90` R@5 (%) | `Test-90` MRR@5 (%) | `Test-90` MH Cov (%) | `Test-90` OOS Ret (%) | Single-hop Acc (%) | Multi-hop Acc (%) | Overall Legal Acc (%) | Δ vs Full | Blind Judge (%) | Halluc. (%) | Lat (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`My_RAG_Method` (Full)** | 92.59 | 83.85 | 83.33 | **66.67** | **83.33** | 16.67 | **56.25** | *baseline* | **62.50** | 6.25 | **0.90** |
| `w/o Hybrid & Locator` | 61.73 | 42.28 | 45.83 | 66.67 | 33.33 | 0.00 | 31.25 | **-25.00** | 37.50 | **0.00** | 0.82 |
| `w/o Cross-Provision Graph` | 93.21 | 84.09 | 79.17 | 66.67 | 83.33 | 16.67 | 56.25 | `0.00` *(MH Cov **-4.16**)* | 62.50 | 12.50 | 0.99 |
| `w/o Scope & Abstention Gate` | **96.30** | **86.93** | **91.67** | **0.00** | 83.33 | 16.67 | 50.00 | **-6.25** | 56.25 | 6.25 | 0.99 |

- **Bảo tồn thất bại v1 ([run_v1_truncated_190char.json](file:///d:/RAG/experiments/results/run_v1_truncated_190char.json)):** Khi cắt ngữ cảnh quá ngắn ở `190` ký tự/chunk, các Khoản 1–4 của Điều dài bị mất, khiến `My_RAG_Method` trung thực `ABSTAIN` (`16.7%`) còn baseline bịa *"3 tháng"* thay vì *"180 ngày"* (Điều 25). Mở rộng ngân sách ngữ cảnh ở v2 đã phục hồi lên `62.5%` / `68.8%` Judge.
- **Lỗi còn tồn tại ở v2:** (i) Cắt đuôi Điều luật dài (`Điều 107` dài ~1,750 ký tự khiến Khoản 4 vượt giới hạn `1,150` ký tự); (ii) Blind Judge `qwen/qwen3.8-27b` chấm chặt khi câu trả lời đúng trọng tâm nhưng không liệt kê đủ tiểu mục (`TEST_C1_030`, `TEST_C2_016`); (iii) `1/16` câu gặp `HTTP 429` (`TEST_C4_009`, `Valid = 93.75%`).

---

# Phần V — Thực nghiệm Đối chứng Hai Chiều trên 4 Bộ Dữ liệu (`SOTA × ReguLens-VN`)

*(Script: [run_bidirectional_benchmark.py](file:///d:/RAG/experiments/run_bidirectional_benchmark.py); biểu đồ: [plot_bidirectional_charts.py](file:///d:/RAG/experiments/plot_bidirectional_charts.py); phân tích lỗi: [analyze_bidirectional_errors.py](file:///d:/RAG/experiments/analyze_bidirectional_errors.py); log thô: [bidirectional_raw_logs.json](file:///d:/RAG/experiments/results/bidirectional_raw_logs.json).)*

## 5.1. Thống kê 4 Bộ dữ liệu & Chi phí Lập chỉ mục (`VERIFIED`)

| Bộ dữ liệu | Nguồn xác thực (lưu trên `D:`) | Miền & Ngôn ngữ | Chunks | RetQs | E2EQs | Dense Idx (`s`) | BM25 Idx (`s`) | Graph Idx (`s`) | Peak RSS (`MB`) | Trạng thái |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`LiHuaWorld`** | `HKUDS/MiniRAG` chính thức | Nhật ký hội thoại (EN) | 442 | 150 *(90 SH, 30 MH, 30 Null)* | 8 | 64.72 | 0.30 | 0.43 | 357.4 | `VERIFIED` |
| **`MultiHop-RAG`** | `KennyCaty/NeuroPath` | Tin tức đa nguồn (EN) | 400 | 120 *(40 Comp, 40 Inf, 40 Temp)* | 8 | 59.29 | 0.26 | 0.56 | 517.3 | `VERIFIED` |
| **`2WikiMultiHopQA`** | `KennyCaty/NeuroPath` | Wikipedia đa bước (EN) | 400 | 120 *(đa loại suy luận)* | 8 | 63.48 | 0.09 | 0.18 | 372.0 | `VERIFIED` |
| **`ReguLens-VN`** | `./Datasat_in_my_RAG/` | Pháp luật Lao động (VI) | 250 | 90 *(57 SH, 24 MH, 9 OOS)* | 16 | 40.24 | 0.10 | 0.14 | 456.6 | `VERIFIED` |
| **`Hybrid-SQuAD`** | `semantic-systems/hysqa` | QA + KG lai (EN) | — | — | — | — | — | — | — | **`BLOCKED`** |

- **Strict Parity 4 tập:** `MiniLM-L12-v2` (offline, CPU, `batch_size=1`), `Top-K=5`, `temperature=0`, generator `qwen/qwen3.8-27b`, giám khảo chéo họ `openai/gpt-oss-120b`, **`172` lượt gọi Groq**, **`127,762` prompt + `6,043` completion tokens**, **`Valid = 100.0%`** trên mọi phương pháp × mọi tập dữ liệu.

## 5.2. Bảng Đối chứng Hai Chiều `Method × Dataset` (`qwen/qwen3.8-27b`, `Valid = 100%`)

| Dataset | Phương pháp | R@5 (%) | MRR@5 (%) | nDCG@5 (%) | MH Cov (%) | E2E Acc (%) | EM (%) | F1 (%) | MH Acc (%) | Faith. (%) | Halluc. (%) | Ret (`s`) | E2E (`s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LiHuaWorld** | `NaiveRAG` | 58.79 | 51.99 | 51.03 | **40.00** | **50.00** | **50.00** | **50.00** | 0.00 | **100.00** | **0.00** | 0.1056 | 0.96 |
| **LiHuaWorld** | `LightRAG_Inspired` | 62.50 | 52.29 | 52.48 | 20.00 | 37.50 | 37.50 | 37.50 | 0.00 | **100.00** | **0.00** | 0.0018 | 0.48 |
| **LiHuaWorld** | `MiniRAG_Inspired` | 58.96 | 48.03 | 49.08 | 16.67 | 25.00 | 25.00 | 25.00 | 0.00 | 87.50 | 12.50 | **0.0004** | **0.31** |
| **LiHuaWorld** | `RAP-RAG_Inspired` | 63.12 | 54.15 | 54.02 | 20.00 | 25.00 | 25.00 | 25.00 | 0.00 | 87.50 | 12.50 | 0.0010 | 0.61 |
| **LiHuaWorld** | `My_RAG_Method (Original)` | 0.00 | 0.00 | 0.00 | 0.00 | 25.00\* | 25.00\* | 25.00\* | 0.00 | **100.00** | **0.00** | 0.0000 | 0.00\* |
| **LiHuaWorld** | **`My_RAG_General + Adaptive`** | **75.10** | **68.90** | **67.68** | 23.33 | 37.50 | 37.50 | 37.50 | 0.00 | 87.50 | 12.50 | 0.0055 | 0.33 |
| **MultiHop-RAG** | `NaiveRAG` | 50.35 | 58.71 | 46.59 | 23.33 | 25.00 | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | 0.0949 | 0.43 |
| **MultiHop-RAG** | `LightRAG_Inspired` | 54.44 | 63.29 | 50.93 | 27.50 | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.0012 | 0.31 |
| **MultiHop-RAG** | `MiniRAG_Inspired` | 54.65 | 63.14 | 51.32 | **30.00** | 25.00 | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | **0.0006** | 0.38 |
| **MultiHop-RAG** | `RAP-RAG_Inspired` | 54.44 | 65.38 | 52.24 | 27.50 | 25.00 | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | 0.0014 | 0.31 |
| **MultiHop-RAG** | `My_RAG_Method (Original)` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **100.00** | **0.00** | 0.0002 | 0.00\* |
| **MultiHop-RAG** | **`My_RAG_General + Adaptive`** | **61.32** | **76.54** | **60.09** | 29.17 | 25.00 | 25.00 | 25.00 | 25.00 | **100.00** | **0.00** | 0.0113 | **0.31** |
| **2WikiMultiHopQA** | `NaiveRAG` | 65.00 | 90.44 | 68.03 | 38.33 | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.0728 | 0.43 |
| **2WikiMultiHopQA** | `LightRAG_Inspired` | 76.67 | 97.92 | 79.90 | 54.17 | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.0009 | 0.29 |
| **2WikiMultiHopQA** | `MiniRAG_Inspired` | 74.38 | 97.50 | 78.69 | 51.67 | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | **0.0005** | 0.32 |
| **2WikiMultiHopQA** | `RAP-RAG_Inspired` | 79.38 | 99.17 | 82.81 | 57.50 | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.0010 | **0.26** |
| **2WikiMultiHopQA** | `My_RAG_Method (Original)` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **100.00** | **0.00** | 0.0001 | 0.00\* |
| **2WikiMultiHopQA** | **`My_RAG_General + Adaptive`** | **83.75** | **100.00** | **86.43** | **62.50** | **37.50** | **37.50** | **37.50** | **37.50** | **100.00** | **0.00** | 0.0028 | 0.29 |
| **ReguLens-VN** | `NaiveRAG` | 57.41 | 43.23 | 44.68 | 33.33 | 62.50 | — | 24.95 | 83.33 | 87.50 | 12.50 | 0.0637 | 0.49 |
| **ReguLens-VN** | `LightRAG_Inspired` | 70.37 | 46.81 | 50.96 | 41.67 | 56.25 | — | 23.39 | 66.67 | **93.75** | **6.25** | 0.0011 | 0.53 |
| **ReguLens-VN** | `MiniRAG_Inspired` | 74.69 | 54.40 | 58.14 | 70.83 | 62.50 | — | 25.03 | 83.33 | **93.75** | **6.25** | **0.0005** | **0.41** |
| **ReguLens-VN** | `RAP-RAG_Inspired` | 72.22 | 43.11 | 49.46 | 45.83 | 62.50 | — | 25.18 | 66.67 | **93.75** | **6.25** | 0.0008 | 0.48 |
| **ReguLens-VN** | **`My_RAG_Method (Original)`** | 94.44 | 83.95 | 86.00 | 87.50 | **75.00** | — | **29.11** | **100.00** | **93.75** | **6.25** | 0.0206 | 0.42 |
| **ReguLens-VN** | **`My_RAG_General + Adaptive`** | **98.15** | **87.59** | **89.55** | **95.83** | **75.00** | — | 29.09 | **100.00** | **93.75** | **6.25** | 0.0030 | 0.51 |

### Trung bình Vĩ mô trên cả 4 Bộ dữ liệu (`4-Dataset Macro Average`)

| Phương pháp | Macro R@5 (%) | Macro MRR@5 (%) | Macro nDCG@5 (%) | Macro MH Cov (%) | Macro E2E Acc (%) | Macro Faith. (%) | Macro Halluc. (%) | Macro E2E Lat (`s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NaiveRAG` | 57.89 | 61.09 | 52.58 | 33.75 | **43.75** | 96.88 | 3.12 | 0.578 |
| `LightRAG_Inspired` | 66.00 | 65.08 | 58.57 | 35.84 | 42.19 | **98.44** | **1.56** | 0.402 |
| `MiniRAG_Inspired` | 65.67 | 65.77 | 59.31 | 42.29 | 37.50 | 95.31 | 4.69 | **0.353** |
| `RAP-RAG_Inspired` | 67.29 | 65.45 | 59.63 | 37.71 | 37.50 | 95.31 | 4.69 | 0.413 |
| `My_RAG_Method (Original)` | 23.61 | 20.99 | 21.50 | 21.88 | 25.00 | **98.44** | **1.56** | 0.104\* |
| **`My_RAG_General + Adaptive`** | **79.58** | **83.26** | **75.94** | **52.71** | **43.75** | 95.31 | 4.69 | 0.359 |

## 5.3. Bảng Ablation & Tổng quát hóa trên 4 Bộ dữ liệu (`Recall@5 / nDCG@5 / MH Cov`, %)

| Biến thể cấu hình | `LiHuaWorld` | `MultiHop-RAG` | `2WikiMultiHopQA` | `ReguLens-VN` (+OOS Ret) |
|---|---:|---:|---:|---:|
| **`My_RAG_General` (Full)** | 75.10 / 67.92 / 23.33 | 60.21 / 59.54 / 28.33 | **84.79** / **86.70** / **62.50** | **98.15** / 89.10 / **95.83** (66.7) |
| **`My_RAG_General + Adaptive`** | 75.10 / 67.68 / 23.33 | 61.32 / 60.09 / 29.17 | 83.75 / 86.43 / **62.50** | **98.15** / **89.55** / **95.83** (66.7) |
| `w/o Hybrid & Anchor` *(chỉ Dense)* | 52.92 / 48.52 / 33.33 | 50.42 / 46.55 / 21.67 | 67.71 / 69.30 / 44.17 | 65.43 / 48.34 / 58.33 (66.7) |
| `w/o Graph Expansion` | **81.46** / **70.95** / **46.67** | **65.49** / **62.43** / **35.83** | 78.75 / 83.26 / 55.83 | 96.91 / 88.36 / 87.50 (66.7) |
| `w/o Abstention Gate` | 75.10 / 67.92 / 23.33 | 60.21 / 59.54 / 28.33 | **84.79** / **86.70** / **62.50** | **98.15** / 89.10 / **95.83** (**0.0**) |
| `My_RAG_Method (Orig. Legal)` | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 94.44 / 86.00 / 87.50 (66.7) |

## 5.4. Tham chiếu `Published Results` từ Paper RAP-RAG (Tách biệt Giao thức)

| Dataset (`Published RAP-RAG`) | LLM Backbone | NaiveRAG | GraphRAG | LightRAG | MiniRAG | **RAP-RAG** | Avg Lat (`RAP-RAG`) | Trạng thái gói chính thức |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **LiHuaWorld** | `Llama-3.2-3B` | 41.37 | `/` | 39.86 | 53.41 | **58.29** | — | `BLOCKED` |
| **LiHuaWorld** | `gpt-4o-mini` | 46.62 | 35.41 | 56.97 | 54.23 | **61.18** | `1.56s` | `BLOCKED` |
| **MultiHop-RAG** | `Qwen2.5-1.5B` | 44.37 | `/` | `/` | 51.36 | **56.14** | — | `BLOCKED` |
| **MultiHop-RAG** | `gpt-4o-mini` | 53.74 | 60.88 | 64.95 | 68.37 | **71.29** | `1.84s` | `BLOCKED` |
| **Hybrid-SQuAD** | `gpt-4o-mini` | 45.63 | 48.24 | 51.39 | 54.18 | **59.13** | `1.36s` | `BLOCKED_DATASET_UNAVAILABLE` |

## 5.5. Biểu đồ Trực quan hóa (`Method × Dataset`, `Pareto Accuracy–Latency–RAM`, `4-Dataset Ablation`)

![So sánh Method x Dataset trên 4 bộ dữ liệu](file:///d:/RAG/experiments/reports/figures/fig1_method_x_dataset_comparison.png)

![Biểu đồ Pareto Accuracy & Recall@5 vs Latency vs Peak RAM](file:///d:/RAG/experiments/reports/figures/fig2_accuracy_latency_ram_pareto.png)

![Biểu đồ Ablation & Generalization trên 4 bộ dữ liệu](file:///d:/RAG/experiments/reports/figures/fig3_ablation_4datasets_ndcg.png)

## 5.6. Phân tích Lỗi Định lượng & Tổng quát hóa (`Error Analysis`, [bidirectional_error_analysis.csv](file:///d:/RAG/experiments/results/bidirectional_error_analysis.csv))

| Dataset | `My_RAG_General + Adaptive` (Tổng E2E) | Đúng (`correct`) | Từ chối thừa dù có bằng chứng (`over_abstain_with_ev`) | Tổng hợp sai dù có bằng chứng (`wrong_synthesis_with_ev`) | Ảo giác câu OOS (`oos_hallucination`) |
|---|---:|---:|---:|---:|---:|
| `LiHuaWorld` | 8 | 3 | **3** | 1 | 1 |
| `MultiHop-RAG` | 8 | 2 | **6** | 0 | 0 |
| `2WikiMultiHopQA` | 8 | 3 | **5** | 0 | 0 |
| `ReguLens-VN` | 16 | **12** | 2 | 1 | 1 |

**Phát hiện nghiên cứu quan trọng:**
1. **`Hybrid + Anchor`** là thành phần tổng quát hóa bền vững nhất trên cả 4/4 tập (`-12.99%` đến `-40.76%` nDCG@5 khi loại bỏ).
2. **`Graph Expansion`** phân cực rõ theo chất lượng cạnh: tăng mạnh độ phủ đa bước trên đồ thị có cấu trúc (`2WikiMultiHopQA`: `+6.67%` MH; `ReguLens-VN`: `+8.33%` MH), nhưng làm giảm `Recall@5` trên đồ thị đồng xuất hiện heuristic không dùng LLM (`LiHuaWorld`: `-6.36%`; `MultiHop-RAG`: `-4.17%`).
3. **Nút thắt Retrieval → Generation trên 3 tập tiếng Anh:** **`14/16` ca lỗi** của `My_RAG_General + Adaptive` là `over_abstain_with_ev` (đã tìm đúng nguồn nhưng cắt ngữ cảnh ngắn `460/420/340/220/220` ký tự dưới hạn mức `8,000 TPM` kết hợp prompt `ABSTAIN` khắt khe kiểu pháp lý khiến LLM chọn từ chối).

---

# Phần VI — Kiến trúc Tổng thể, Runbook Tái lập & Danh mục Hiện vật

## 6.1. Sơ đồ Kiến trúc Đã Chốt
```mermaid
flowchart LR
  PDF["PDF gốc (Immutable)"] --> S1["B1: PyMuPDF Text-Layer -> EasyOCR vi (Single-worker)"]
  S1 --> S2["B2: P2 NFC + Tách nhiễu trang + Exact Same-Doc Dedup"]
  S2 --> GATE["Human Legal Review + source_page Gate (src/integrity.py)"]
  GATE --> S3["B3: C3 Legal Article Hybrid (<=480 tok) + Breadcrumb"]
  S3 --> S4["B4: MiniLM-L12-v2 (int8) + BM25Okapi"]
  S4 --> S5["B5: SQLite WAL RBAC Pre-Filter + NumPy int8 + Citation Graph"]
  Q["Truy vấn + user_role"] --> AP["Adaptive Complexity Planner"]
  AP --> S5
  S5 --> S6["B6-7: Weighted Hybrid + Locator Boost + Abstention Gate"]
  S6 --> S8["B8: Groq/Gemini (Strict Contract) / Extractive Fallback"]
  S8 --> S10["B10: Streamlit / FastAPI + Feedback SQLite -> Audit Loop"]
```

## 6.2. Runbook Tái lập Toàn bộ Thực nghiệm
```powershell
# 1. Kiểm tra toàn vẹn, bộ nhớ & unit tests
.venv\Scripts\python.exe scripts/healthcheck.py --json
.venv\Scripts\python.exe scripts/production_readiness.py
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts/memory_check.py

# 2. Tái lập Gate 1 Audit & Benchmark kỹ thuật 10 bước
.venv\Scripts\python.exe experiments/gate1_audit.py
.venv\Scripts\python.exe scripts/benchmarks/step1_ingestion.py
.venv\Scripts\python.exe scripts/benchmarks/step2_normalization.py
.venv\Scripts\python.exe scripts/benchmarks/step3_chunking.py
.venv\Scripts\python.exe scripts/benchmarks/step4_embedding.py
.venv\Scripts\python.exe scripts/benchmarks/step5_vectordb_rbac.py
.venv\Scripts\python.exe scripts/benchmarks/step6_7_retrieval_rerank.py
.venv\Scripts\python.exe scripts/benchmarks/step8_9_llm_e2e.py

# 3. Tái lập Thực nghiệm In-domain (openai/gpt-oss-20b)
.venv\Scripts\python.exe run_experiments.py
.venv\Scripts\python.exe experiments/export_csv_and_errors.py

# 4. Tái lập Thực nghiệm Đối chứng Hai chiều 4 Tập (qwen/qwen3.8-27b), Biểu đồ & Error Analysis
.venv\Scripts\python.exe experiments/download_sota_datasets.py
.venv\Scripts\python.exe experiments/run_bidirectional_benchmark.py
.venv\Scripts\python.exe experiments/plot_bidirectional_charts.py
.venv\Scripts\python.exe experiments/analyze_bidirectional_errors.py

# 5. Khởi chạy ứng dụng Streamlit
.venv\Scripts\python.exe -m streamlit run app.py
```

## 6.3. Danh mục Hiện vật Gốc
- **Báo cáo tách rời:** [RAG_BENCHMARK_DECISIONS.md](file:///d:/RAG/RAG_BENCHMARK_DECISIONS.md) · [PAPER_BENCHMARK_REPORT.md](file:///d:/RAG/experiments/reports/PAPER_BENCHMARK_REPORT.md) · [FINAL_REPORT_RESULTS.md](file:///d:/RAG/FINAL_REPORT_RESULTS.md) · [data_quality_report.md](file:///d:/RAG/experiments/dataset/data_quality_report.md)
- **Log thô & CSV:** [experiment_raw_logs.json](file:///d:/RAG/experiment_raw_logs.json) · [bidirectional_raw_logs.json](file:///d:/RAG/experiments/results/bidirectional_raw_logs.json) · [run_v1_truncated_190char.json](file:///d:/RAG/experiments/results/run_v1_truncated_190char.json) · [benchmark_results.csv](file:///d:/RAG/experiments/results/benchmark_results.csv) · [ablation_results.csv](file:///d:/RAG/experiments/results/ablation_results.csv) · [error_analysis.csv](file:///d:/RAG/experiments/results/error_analysis.csv) · [bidirectional_method_x_dataset.csv](file:///d:/RAG/experiments/results/bidirectional_method_x_dataset.csv) · [bidirectional_ablation_4datasets.csv](file:///d:/RAG/experiments/results/bidirectional_ablation_4datasets.csv) · [bidirectional_error_analysis.csv](file:///d:/RAG/experiments/results/bidirectional_error_analysis.csv)
- **LaTeX & Biểu đồ:** [paper_tables.tex](file:///d:/RAG/experiments/reports/paper_tables.tex) · [fig1_method_x_dataset_comparison.png](file:///d:/RAG/experiments/reports/figures/fig1_method_x_dataset_comparison.png) · [fig2_accuracy_latency_ram_pareto.png](file:///d:/RAG/experiments/reports/figures/fig2_accuracy_latency_ram_pareto.png) · [fig3_ablation_4datasets_ndcg.png](file:///d:/RAG/experiments/reports/figures/fig3_ablation_4datasets_ndcg.png)

---

# Phần VII — Toàn bộ Mã Bảng LaTeX Chuẩn Học thuật (`booktabs`)

```latex
% Required packages: \usepackage{booktabs} \usepackage{multirow} \usepackage{graphicx}

% ==================== TABLE 1: 4-DATASET BENCHMARK STATISTICS ====================
\begin{table*}[t]
\centering
\caption{Statistics, indexing cost (CPU-only, 4\,GB RAM, \texttt{batch\_size=1}), and execution status across all benchmark datasets. \texttt{Hybrid-SQuAD} exact RAP-RAG split is transparently marked \textsc{Blocked}.}
\label{tab:bi_datasets}
\begin{tabular}{llrrrrrrr}
\toprule
\textbf{Dataset} & \textbf{Domain (Lang)} & \textbf{Chunks} & \textbf{RetQs} & \textbf{E2EQs} & \textbf{Dense Idx (s)} & \textbf{Graph Idx (s)} & \textbf{Peak RSS (MB)} & \textbf{Status} \\
\midrule
LiHuaWorld & Personal Chat (EN) & 442 & 150 & 8 & 64.72 & 0.43 & 357.4 & \textsc{Verified} \\
MultiHop-RAG & Multi-Doc News (EN) & 400 & 120 & 8 & 59.29 & 0.56 & 517.3 & \textsc{Verified} \\
2WikiMultiHopQA & Wikipedia Multi-Hop (EN) & 400 & 120 & 8 & 63.48 & 0.18 & 372.0 & \textsc{Verified} \\
ReguLens-VN & Labour Law (VI) & 250 & 90 & 16 & 40.24 & 0.14 & 456.6 & \textsc{Verified} \\
Hybrid-SQuAD & Hybrid QA+KG (EN) & -- & -- & -- & -- & -- & -- & \textsc{Blocked} \\
\bottomrule
\end{tabular}
\end{table*}

% ==================== TABLE 2: BIDIRECTIONAL METHOD x DATASET COMPARISON ====================
\begin{table*}[t]
\centering
\caption{Bidirectional strict-parity comparison across 4 datasets (shared \texttt{MiniLM-L12-v2}, Top-$K{=}5$, generator \texttt{qwen/qwen3.8-27b}, $T{=}0$, blind cross-family judge \texttt{openai/gpt-oss-120b} on ReguLens-VN; 100\% valid response rate across all rows). Local graph baselines carry explicit \texttt{\_Inspired} suffix; official packages are \textsc{Blocked} under 4\,GB RAM / 8K TPM. Best values per dataset block in \textbf{bold}.}
\label{tab:bi_main}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrrrrrrr}
\toprule
\textbf{Dataset} & \textbf{Method} & \textbf{R@5} & \textbf{MRR@5} & \textbf{nDCG@5} & \textbf{MH Cov} & \textbf{E2E Acc} & \textbf{EM} & \textbf{F1} & \textbf{Faith.} & \textbf{Halluc.} & \textbf{E2E Lat (s)} \\
\midrule
\multirow{6}{*}{\textbf{LiHuaWorld}}
 & NaiveRAG & 58.79 & 51.99 & 51.03 & \textbf{40.00} & \textbf{50.00} & \textbf{50.00} & \textbf{50.00} & \textbf{100.00} & \textbf{0.00} & 0.96 \\
 & LightRAG\_Inspired & 62.50 & 52.29 & 52.48 & 20.00 & 37.50 & 37.50 & 37.50 & \textbf{100.00} & \textbf{0.00} & 0.48 \\
 & MiniRAG\_Inspired & 58.96 & 48.03 & 49.08 & 16.67 & 25.00 & 25.00 & 25.00 & 87.50 & 12.50 & \textbf{0.31} \\
 & RAP-RAG\_Inspired & 63.12 & 54.15 & 54.02 & 20.00 & 25.00 & 25.00 & 25.00 & 87.50 & 12.50 & 0.61 \\
 & \texttt{My\_RAG\_Method} (Orig. Legal) & 0.00 & 0.00 & 0.00 & 0.00 & 25.00$^*$ & 25.00$^*$ & 25.00$^*$ & \textbf{100.00} & \textbf{0.00} & 0.00$^*$ \\
 & \texttt{My\_RAG\_General + Adaptive} & \textbf{75.10} & \textbf{68.90} & \textbf{67.68} & 23.33 & 37.50 & 37.50 & 37.50 & 87.50 & 12.50 & 0.33 \\
\midrule
\multirow{6}{*}{\textbf{MultiHop-RAG}}
 & NaiveRAG & 50.35 & 58.71 & 46.59 & 23.33 & 25.00 & 25.00 & 25.00 & \textbf{100.00} & \textbf{0.00} & 0.43 \\
 & LightRAG\_Inspired & 54.44 & 63.29 & 50.93 & 27.50 & \textbf{37.50} & \textbf{37.50} & \textbf{37.50} & \textbf{100.00} & \textbf{0.00} & 0.31 \\
 & MiniRAG\_Inspired & 54.65 & 63.14 & 51.32 & \textbf{30.00} & 25.00 & 25.00 & 25.00 & \textbf{100.00} & \textbf{0.00} & 0.38 \\
 & RAP-RAG\_Inspired & 54.44 & 65.38 & 52.24 & 27.50 & 25.00 & 25.00 & 25.00 & \textbf{100.00} & \textbf{0.00} & 0.31 \\
 & \texttt{My\_RAG\_Method} (Orig. Legal) & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & \textbf{100.00} & \textbf{0.00} & 0.00$^*$ \\
 & \texttt{My\_RAG\_General + Adaptive} & \textbf{61.32} & \textbf{76.54} & \textbf{60.09} & 29.17 & 25.00 & 25.00 & 25.00 & \textbf{100.00} & \textbf{0.00} & \textbf{0.31} \\
\midrule
\multirow{6}{*}{\textbf{2WikiMultiHopQA}}
 & NaiveRAG & 65.00 & 90.44 & 68.03 & 38.33 & \textbf{37.50} & \textbf{37.50} & \textbf{37.50} & \textbf{100.00} & \textbf{0.00} & 0.43 \\
 & LightRAG\_Inspired & 76.67 & 97.92 & 79.90 & 54.17 & \textbf{37.50} & \textbf{37.50} & \textbf{37.50} & \textbf{100.00} & \textbf{0.00} & 0.29 \\
 & MiniRAG\_Inspired & 74.38 & 97.50 & 78.69 & 51.67 & \textbf{37.50} & \textbf{37.50} & \textbf{37.50} & \textbf{100.00} & \textbf{0.00} & 0.32 \\
 & RAP-RAG\_Inspired & 79.38 & 99.17 & 82.81 & 57.50 & \textbf{37.50} & \textbf{37.50} & \textbf{37.50} & \textbf{100.00} & \textbf{0.00} & \textbf{0.26} \\
 & \texttt{My\_RAG\_Method} (Orig. Legal) & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & \textbf{100.00} & \textbf{0.00} & 0.00$^*$ \\
 & \texttt{My\_RAG\_General + Adaptive} & \textbf{83.75} & \textbf{100.00} & \textbf{86.43} & \textbf{62.50} & \textbf{37.50} & \textbf{37.50} & \textbf{37.50} & \textbf{100.00} & \textbf{0.00} & 0.29 \\
\midrule
\multirow{6}{*}{\textbf{ReguLens-VN}}
 & NaiveRAG & 57.41 & 43.23 & 44.68 & 33.33 & 62.50 & -- & 24.95 & 87.50 & 12.50 & 0.49 \\
 & LightRAG\_Inspired & 70.37 & 46.81 & 50.96 & 41.67 & 56.25 & -- & 23.39 & \textbf{93.75} & \textbf{6.25} & 0.53 \\
 & MiniRAG\_Inspired & 74.69 & 54.40 & 58.14 & 70.83 & 62.50 & -- & 25.03 & \textbf{93.75} & \textbf{6.25} & \textbf{0.41} \\
 & RAP-RAG\_Inspired & 72.22 & 43.11 & 49.46 & 45.83 & 62.50 & -- & 25.18 & \textbf{93.75} & \textbf{6.25} & 0.48 \\
 & \texttt{My\_RAG\_Method} (Orig. Legal) & 94.44 & 83.95 & 86.00 & 87.50 & \textbf{75.00} & -- & \textbf{29.11} & \textbf{93.75} & \textbf{6.25} & 0.42 \\
 & \texttt{My\_RAG\_General + Adaptive} & \textbf{98.15} & \textbf{87.59} & \textbf{89.55} & \textbf{95.83} & \textbf{75.00} & -- & 29.09 & \textbf{93.75} & \textbf{6.25} & 0.51 \\
\midrule
\multirow{6}{*}{\textbf{4-DS Macro Avg}}
 & NaiveRAG & 57.89 & 61.09 & 52.58 & 33.75 & \textbf{43.75} & -- & -- & 96.88 & 3.12 & 0.58 \\
 & LightRAG\_Inspired & 66.00 & 65.08 & 58.57 & 35.84 & 42.19 & -- & -- & \textbf{98.44} & \textbf{1.56} & 0.40 \\
 & MiniRAG\_Inspired & 65.67 & 65.77 & 59.31 & 42.29 & 37.50 & -- & -- & 95.31 & 4.69 & \textbf{0.35} \\
 & RAP-RAG\_Inspired & 67.29 & 65.45 & 59.63 & 37.71 & 37.50 & -- & -- & 95.31 & 4.69 & 0.41 \\
 & \texttt{My\_RAG\_Method} (Orig. Legal) & 23.61 & 20.99 & 21.50 & 21.88 & 25.00 & -- & -- & \textbf{98.44} & \textbf{1.56} & 0.10$^*$ \\
 & \texttt{My\_RAG\_General + Adaptive} & \textbf{79.58} & \textbf{83.26} & \textbf{75.94} & \textbf{52.71} & \textbf{43.75} & -- & -- & 95.31 & 4.69 & 0.36 \\
\bottomrule
\end{tabular}}
\end{table*}

% ==================== TABLE 3: 4-DATASET ABLATION & GENERALIZATION ====================
\begin{table*}[t]
\centering
\caption{Four-dataset retrieval ablation and cross-domain generalization study (\texttt{Recall@5} / \texttt{nDCG@5} / \texttt{MH Cov}, \%).}
\label{tab:bi_ablation}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrrrrrrr}
\toprule
 & \multicolumn{3}{c}{\textbf{LiHuaWorld}} & \multicolumn{3}{c}{\textbf{MultiHop-RAG}} & \multicolumn{3}{c}{\textbf{2WikiMultiHopQA}} & \multicolumn{3}{c}{\textbf{ReguLens-VN}} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}
\textbf{Variant} & R@5 & nDCG & MH & R@5 & nDCG & MH & R@5 & nDCG & MH & R@5 & nDCG & MH \\
\midrule
\texttt{My\_RAG\_General} (Full) & 75.10 & 67.92 & 23.33 & 60.21 & 59.54 & 28.33 & \textbf{84.79} & \textbf{86.70} & \textbf{62.50} & \textbf{98.15} & 89.10 & \textbf{95.83} \\
\texttt{My\_RAG\_General + Adaptive} & 75.10 & 67.68 & 23.33 & 61.32 & 60.09 & 29.17 & 83.75 & 86.43 & \textbf{62.50} & \textbf{98.15} & \textbf{89.55} & \textbf{95.83} \\
\quad w/o Hybrid \& Anchor & 52.92 & 48.52 & 33.33 & 50.42 & 46.55 & 21.67 & 67.71 & 69.30 & 44.17 & 65.43 & 48.34 & 58.33 \\
\quad w/o Graph Expansion & \textbf{81.46} & \textbf{70.95} & \textbf{46.67} & \textbf{65.49} & \textbf{62.43} & \textbf{35.83} & 78.75 & 83.26 & 55.83 & 96.91 & 88.36 & 87.50 \\
\quad w/o Abstention Gate & 75.10 & 67.92 & 23.33 & 60.21 & 59.54 & 28.33 & \textbf{84.79} & \textbf{86.70} & \textbf{62.50} & \textbf{98.15} & 89.10 & \textbf{95.83} \\
\texttt{My\_RAG\_Method} (Orig. Legal) & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & 0.00 & 94.44 & 86.00 & 87.50 \\
\bottomrule
\end{tabular}}
\end{table*}

% ==================== TABLE 4: PUBLISHED SOTA REFERENCE (SEPARATED PROTOCOL) ====================
\begin{table*}[t]
\centering
\caption{Published reference results from the RAP-RAG paper (different LLM backbones, full-corpus LLM-extracted graphs; reported strictly separately from Table~\ref{tab:bi_main}).}
\label{tab:published_ref}
\begin{tabular}{llrrrrrr}
\toprule
\textbf{Dataset (Published)} & \textbf{LLM Backbone} & \textbf{NaiveRAG} & \textbf{GraphRAG} & \textbf{LightRAG} & \textbf{MiniRAG} & \textbf{RAP-RAG} & \textbf{Lat. (s)} \\
\midrule
LiHuaWorld & Llama-3.2-3B & 41.37 & / & 39.86 & 53.41 & \textbf{58.29} & -- \\
LiHuaWorld & gpt-4o-mini & 46.62 & 35.41 & 56.97 & 54.23 & \textbf{61.18} & 1.56 \\
MultiHop-RAG & Qwen2.5-1.5B & 44.37 & / & / & 51.36 & \textbf{56.14} & -- \\
MultiHop-RAG & gpt-4o-mini & 53.74 & 60.88 & 64.95 & 68.37 & \textbf{71.29} & 1.84 \\
Hybrid-SQuAD & gpt-4o-mini & 45.63 & 48.24 & 51.39 & 54.18 & \textbf{59.13} & 1.36 \\
\bottomrule
\end{tabular}
\end{table*}
```
