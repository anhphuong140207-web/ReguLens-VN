# RAG Benchmark & Architecture Decisions — ReguLens VN (`d:\RAG`)

- **Ngày khởi tạo:** 2026-12-11
- **Thư mục dự án:** `d:\RAG` (Nhánh Git: `data`)
- **Mục tiêu:** Thiết kế, kiểm thử theo dữ liệu thực đo (Data-Driven) và chốt kiến trúc từng bước (Bước 1 → Bước 10) cho hệ thống RAG luật lao động Việt Nam (**ReguLens VN**), tuân thủ nghiêm ngặt các quy tắc toàn vẹn dữ liệu pháp lý trong `AGENTS.md` và `docs/memory/DATA_CONTRACT.md`.

## Hồ sơ phần cứng & dữ liệu đầu vào (`VERIFIED`)

| Hạng mục | Giá trị thực đo | Ghi chú kỹ thuật |
|---|---|---|
| **Hệ điều hành** | Windows 10 (`10.0.19045-SP0`) | PowerShell 5.1, Python `.venv` (`3.11.9`) |
| **CPU** | Intel64 Family 6 Model 69 Stepping 1 (4 luồng logic) | Không có GPU rời (`CUDA: False`) |
| **RAM vật lý** | **4.20 GB** (~3.91 GiB tổng; khả dụng biến động ~0.26–1.5 GB) | **Nút thắt tài nguyên nghiêm trọng** — mọi benchmark phải đo Peak RSS và tránh OOM |
| **Ổ đĩa trống** | `C:` ~2.71 GB, `D:` ~16.24 GB | Bắt buộc ưu tiên `D:` cho cache/artifact; không tải model lớn vào `C:` |
| **Nguồn PDF gốc (Immutable)** | 41 PDF trong `data/survey/sources/` + 3 PDF trong `data/raw/` | Bao gồm cả PDF có text-layer (digital) và PDF scan (không có text-layer) |
| **Bản ghi pháp lý chuẩn (`data/legal_corpus.jsonl`)** | 7 bản ghi canonical (`approved`), 0 bản ghi qua full gate do thiếu `source_page` | Không tự động nâng cấp ứng viên (candidate) thành bằng chứng pháp lý |
| **Kho ứng viên (Candidate-only)** | 5,713 (`legal_clause_candidates.jsonl`) + 11,061 (`legal_clause_candidates_32.jsonl`) = 16,774 dòng | Chỉ dùng cho benchmark kỹ thuật (ingestion/cleaning/chunking/retrieval thử nghiệm), tách biệt hoàn toàn với corpus sản xuất |
| **Model đã cache cục bộ** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `models/ocr/latin_PP-OCRv3_rec_mobile.onnx`, `.tmp/easyocr-models/` (`craft_mlt_25k.pth`, `latin_g2.pth`) | Không tải thêm model nặng lên ổ `C:` |

> **Quy tắc nhãn bằng chứng (`AGENTS.md`):** Mọi số liệu đo trực tiếp từ script cục bộ mang nhãn `VERIFIED`. Các thành phần chưa thể chạy vì ràng buộc phần cứng/API/gate pháp lý được ghi rõ là `BLOCKED` hoặc `NOT_MEASURED` kèm lý do — tuyệt đối không bịa số liệu.

---

## Tổng quan 10 Bước Triển khai

| Bước | Tên bước | Trạng thái | Quyết định chốt |
|---|---|---|---|
| Bước 1 | Thu thập & Trích xuất dữ liệu (Ingestion/OCR) | `DONE` | **`Hybrid PyMuPDF (text-layer) + EasyOCR (vi, isolated single-worker)` cho scan + human review gate** |
| Bước 2 | Làm sạch & Chuẩn hóa (Normalization & Deduplication) | `DONE` | **`P2_regulens_nfc_safe_structural` (NFC + tách nhiễu trang + exact same-doc dedup, KHÔNG strip dấu câu/LLM rewrite)** |
| Bước 3 | Phân đoạn văn bản (Chunking) | `DONE` | **`C3_legal_article_hybrid_480tok` (theo ranh giới `Điều`, sub-split `Khoản` khi >480 tok + parent breadcrumb)** |
| Bước 4 | Mô hình nhúng (Embedding Model) | `DONE` | **`paraphrase-multilingual-MiniLM-L12-v2` (int8 storage, fp32 query) kết hợp BM25; `bge-m3` chờ GPU/16GB RAM** |
| Bước 5 | Lưu trữ & Phân quyền (Vector DB & Indexing) | `DONE` | **Embedded `SQLite Metadata (RBAC Pre-Filter)` + `NumPy int8 Vector Index` (0% rò rỉ, R@10=1.000); scale >50k dùng `Qdrant`** |
| Bước 6 | Chiến lược truy xuất (Retrieval) | `DONE` | **`R4_Weighted_Hybrid_Plus_LocatorBoost` (0.55 BM25 + 0.45 Dense + Locator Boost; H@1=0.786, MRR@5=0.893, nDCG@5=0.904)** |
| Bước 7 | Tái xếp hạng & Tối ưu ngữ cảnh (Reranking & Filtering) | `DONE` | **`RR1_LegalFeature_Plus_AbstainGate` (100% Out-of-Scope Abstention, +0.11ms, 0MB RAM phụ; loại bỏ SentenceMaxSim CPU)** |
| Bước 8 | Mô hình ngôn ngữ & Sinh câu trả lời (LLM & Prompting) | `DONE` | **Chiến lược 2 chế độ: `Gemini Flash (JSON v4 + Citation Validator)` khi có API + `Extractive Strict-Contract Fallback` (\$0, 0% ảo giác)** |
| Bước 9 | Đánh giá toàn diện (End-to-End Evaluation) | `DONE` | **Nghiệm thu KỸ THUẬT: `100%` Zero-Leakage RBAC, `100%` Out-of-Scope Abstention, `100%` Citation Grounding (`49.3ms P50`); Production Gate: `BLOCKED` (chờ `source_page` & human legal review)** |
| Bước 10 | Đóng gói & Triển khai (Deployment) | `DONE` | **`Streamlit UI` (`app.py`) + đề xuất `FastAPI` REST Gateway mỏng + SQLite Feedback Store + Fail-Closed Integrity Gates** |

---

## Bước 1 — Thu thập & Trích xuất dữ liệu (Ingestion / OCR)

### Nhịp 1 — Survey & Đề xuất Metrics

#### Ứng viên đánh giá (4 phương án phù hợp dữ liệu PDF tiếng Việt hỗn hợp & RAM 4.2 GB)
1. **`pypdf` (Text-layer thuần Python):** Nhẹ nhất, đã tích hợp sẵn trong `scripts/build_page_text_store.py`; không đọc được PDF scan.
2. **`PyMuPDF` (`pymupdf`/`fitz`) (Text-layer C/MuPDF):** Đọc text-layer cực nhanh, hỗ trợ xuất layout block & render ảnh trang PDF; không tự OCR trang scan.
3. **`PyMuPDF + RapidOCR` (`rapidocr_onnxruntime` với ONNX CPU):** Chạy trực tiếp trên CPU với footprint RAM thấp; hỗ trợ trang scan không có text-layer. Cần kiểm tra chất lượng dấu tiếng Việt khi dùng model mặc định (`ch_PP-OCRv4` / `latin_PP-OCRv3`).
4. **`PyMuPDF + EasyOCR` (`lang=['vi']`, CPU, dùng model cache sẵn `D:/RAG/.tmp/easyocr-models`):** Hỗ trợ nhận dạng bảng chữ cái tiếng Việt có dấu; tiêu thụ RAM/CPU cao hơn đáng kể (và là backend OCR của `scripts/ocr_legal_pdf.py` / Docling).

*(Lưu ý về **Docling**: gói `docling` đã cài trong `.venv` nhưng chạy full layout+table+EasyOCR trên máy 4.2 GB RAM dễ vượt ngân sách RAM; sẽ được kiểm thử có giới hạn 1 trang hoặc ghi nhận nếu OOM/quá ngưỡng RAM.)*

#### Tập dữ liệu mẫu (Validation Set — Bước 1)
- **Digital PDF (có text-layer):** 2 trang đầu của `data/survey/sources/LUAT41_2024_BHXH.pdf` (88 trang) và 2 trang đầu của `data/survey/sources/LUAT50_2024_CONG_DOAN.pdf` (25 trang) — tổng **4 trang digital**.
- **Scan PDF (không có text-layer, có bản đối chiếu canonical `approved`):**
  - Trang chứa **Điều 25** trong `data/raw/18-vbhn-vpqh.pdf` (so đối chiếu với `raw_text` chuẩn của `BLLD_VBHN_2026_D25`)
  - Trang chứa **Điều 60–61** trong `data/raw/145.signed.pdf` (so đối chiếu với `raw_text` chuẩn của `ND145_2020_D60`, `ND145_2020_D61`)
  - Trang 1 của `data/survey/sources/LUAT09_2026_QH16_THUE.pdf` (2 trang scan ngắn)
  - Tổng cộng đo thực tế trên mẫu đại diện cả **Digital PDF** và **Scan PDF** để tránh thiên lệch.

#### Bảng Metrics Bước 1
- **Valid Page Rate (%):** Tỷ lệ trang trích xuất được văn bản có nghĩa (`len(text) >= 50`).
- **Vietnamese Diacritic Ratio (%):** Tỷ lệ ký tự tiếng Việt có dấu trên tổng ký tự chữ (phát hiện OCR làm mất dấu tiếng Việt).
- **CER / Char Similarity vs Canonical Reference:** Độ chính xác mức ký tự khi đối chiếu với `raw_text` đã duyệt (áp dụng trên trang scan có ground truth).
- **Legal Structure Hit Rate:** Phát hiện đúng cấu trúc `Chương` / `Điều <số>` / `Khoản`.
- **Speed (`s/page`):** Thời gian trung bình mỗi trang trên CPU 4 luồng.
- **Peak RSS RAM (`MB`):** Mức RAM tiến trình cao nhất đo bằng `psutil`.

### Nhịp 2 — Thực thi Benchmark (`VERIFIED`)

- **Script:** `scripts/benchmarks/step1_ingestion.py` (chạy mỗi engine trong subprocess cô lập để đo Peak RSS chính xác, không sửa file PDF gốc).
- **Lệnh thực thi:** `.venv\Scripts\python.exe scripts/benchmarks/step1_ingestion.py`
- **Tập mẫu kiểm thử (4 trang đại diện):**
  - 2 trang Digital PDF: `LUAT41_2024_BHXH.pdf` (tr. 1), `LUAT50_2024_CONG_DOAN.pdf` (tr. 1).
  - 2 trang Scan PDF có đối chiếu canonical `approved`: `data/raw/18-vbhn-vpqh.pdf` (tr. 11 — Điều 25 `BLLD_VBHN_2026_D25`) và `data/raw/145.signed.pdf` (tr. 45 — phần đầu Điều 60 `ND145_2020_D60`).
- **Artifact kết quả:** `results/benchmarks/step1_ingestion.json`

### Nhịp 3 — Báo cáo kết quả (`VERIFIED`)

| Engine / Pipeline | Digital Valid | Scan Valid | Diacritic (Digital / Scan) | Legal Struct Hit | Scan CER (tb / tr.11 Đ.25) | Scan Similarity (tb / tr.11) | Tốc độ Digital (`s/pg`) | Tốc độ Scan (`s/pg`) | Peak RSS (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pypdf` | 100.0% | 0.0% | 29.24% / 0.00% | 50.0% | 1.0000 / 1.0000 | 0.0000 / 0.0000 | 0.225 | 0.111 | 174.2 |
| `PyMuPDF` (`pymupdf`) | 100.0% | 0.0% | 28.77% / 0.00% | 50.0% | 1.0000 / 1.0000 | 0.0000 / 0.0000 | **0.044** | 0.005 | **127.6** |
| `legacy_extracted32_draft` (hiện có) | 100.0% | 100.0% | 28.77% / **6.80%** | 50.0% | 0.7292 / 0.6311 | 0.6190 / 0.6430 | 0.028 | 0.013 | 129.1 |
| `Hybrid PyMuPDF + RapidOCR (default)` | 100.0% | 100.0% | 28.77% / **0.16%** | 50.0% | 0.5679 / 0.3487 | 0.6404 / 0.7204 | 0.030 | 27.084 | 173.4 |
| `Hybrid PyMuPDF + RapidOCR (latin_PP-OCRv3)` | 100.0% | 100.0% | 28.77% / **11.00%** | 50.0% | 0.5509 / 0.2839 | 0.6718 / 0.7717 | 0.042 | **14.179** | 156.2 |
| **`Hybrid PyMuPDF + EasyOCR (vi, 120dpi)`** | **100.0%** | **100.0%** | **28.77% / 29.12%** | **100.0%** | **0.4037 / 0.1988** | **0.8200 / 0.8956** | **0.050** | 52.483 | 445.2 |
| `Docling (layout + table + EasyOCR)` | — | — | — | — | — | — | — | — | `NOT_RUN` (tránh tải thêm layout weights lên `C:` 2.7 GB & rủi ro OOM trên RAM 4.2 GB) |

**Phát hiện trọng yếu từ dữ liệu thực đo:**
1. `PyMuPDF` nhanh gấp **5.1 lần** `pypdf` trên Digital PDF (`0.044 s/pg` vs `0.225 s/pg`) và nhẹ RAM hơn (`127.6 MB` vs `174.2 MB`).
2. Các bản nháp OCR cũ trong `data/survey/extracted_32/` bị hỏng nặng dấu tiếng Việt (`diacritic = 6.80%`, `CER = 0.7292`), không đủ chuẩn pháp lý.
3. `RapidOCR` (cả bản mặc định `0.16%` lẫn `latin_PP-OCRv3` `11.0%`) đều làm mất phần lớn dấu ghép tiếng Việt (`ệ`, `ừ`, `ở`, `ẫ`), dẫn đến hỏng phát hiện cấu trúc `Điều` (`Legal Struct Hit = 50%`).
4. Chỉ `Hybrid PyMuPDF + EasyOCR (vi)` giữ đúng tỷ lệ dấu tiếng Việt tự nhiên (`29.12%` ≈ `28.77%` của PDF gốc), đạt `Legal Struct Hit = 100%` và `Similarity = 0.8956` trên trang Điều 25; tuy nhiên `CER = 0.1988` (ở 120 DPI) và `52.5 s/pg` chứng minh: (a) **bắt buộc dùng Router Hybrid** để tránh chạy OCR cho trang digital, (b) **chỉ chạy 1 worker cô lập** trên máy 4.2 GB RAM (`445.2 MB` Peak RSS), và (c) **không bao giờ tự duyệt OCR thành bằng chứng pháp lý** khi chưa qua kiểm tra đối chiếu nguồn.

### Nhịp 4 — Chốt quyết định Bước 1 (`VERIFIED`)

- **Phương án chốt:** **Kiến trúc Hybrid 2 tầng — `PyMuPDF` (Text-layer ưu tiên, ngưỡng `>= 40` ký tự hợp lệ/trang) + Fallback `EasyOCR (lang=['vi'])` chạy đơn luồng cô lập (`subprocess`, lưu model tại `D:`) cho trang scan**, kết hợp giữ `source_pdf_sha256` và `pdf_page_index` ở mức từng trang; với văn bản pháp lý chính thức, giữ nguyên **Human Source Inspection Gate** trước khi đưa vào `legal_corpus.jsonl`.
- **Nâng cấp khuyến nghị khi có GPU / RAM >= 16 GB:** Bổ sung `Docling` (table structure + reading order) hoặc `EasyOCR` ở `200–300 DPI` để giảm CER scan xuống `< 0.05`.

---

## Bước 2 — Làm sạch & Chuẩn hóa (Normalization & Deduplication)

### Nhịp 1 — Survey & Đề xuất Metrics

#### Ứng viên đánh giá (4 pipeline tiền xử lý tất định — không dùng LLM viết lại)
1. **`P0_raw_baseline`:** Giữ nguyên văn bản thô để đo nền tảng nhiễu và trùng lặp.
2. **`P1_basic_regex_exact_dedup`:** Xóa `===== PAGE N =====`, gom khoảng trắng thừa, lọc trùng SHA-256 trong cùng văn bản.
3. **`P2_regulens_nfc_safe_structural`:** Chuẩn hóa Unicode **NFC**, kiểm tra byte UTF-8/mojibake (không thay thế mù ký tự), xóa ký tự điều khiển ẩn (`\ufeff`, `\u200b`), xóa `PAGE_MARKER` và dòng số trang đứng cô lập, giữ nguyên dấu câu/ký hiệu `%`/số hiệu pháp lý, lọc trùng exact trong cùng `document_id` và chỉ **gắn cờ** trùng chéo văn bản.
4. **`P3_aggressive_strip_near_dedup`:** Làm sạch mạnh (lowercase + xóa dấu câu/ký hiệu + gần-trùng 5-gram Jaccard ≥ 0.85) để đo rủi ro phá hủy độ chính xác pháp lý.

#### Bảng Metrics Bước 2
- **Noise Reduction Rate (%):** Tỷ lệ giảm sự kiện nhiễu (`PAGE_MARKER`, số trang cô lập, control char, multi-space, non-NFC).
- **Legal Ref / `%` Symbol / Canonical Preservation:** Bảo toàn 100% dẫn chiếu `Điều`/`Khoản`, ký hiệu `%` (như `50%`), và 7/7 bản ghi canonical.
- **Same-Doc Exact Dups & Cross-Doc/Cross-Locator Collisions:** Số trùng lặp thật vs số gộp nhầm khác điều khoản/văn bản.
- **Throughput (`docs/s`) & Peak RSS (`MB`).**

### Nhịp 2 — Thực thi Benchmark (`VERIFIED`)
- **Script:** `scripts/benchmarks/step2_normalization.py`
- **Lệnh thực thi:** `.venv\Scripts\python.exe scripts/benchmarks/step2_normalization.py`
- **Tập dữ liệu:** Toàn bộ **16,781 bản ghi** (`7` canonical + `5,713` + `11,061` candidate records, chỉ đọc).
- **Artifact kết quả:** `results/benchmarks/step2_normalization.json`

### Nhịp 3 — Báo cáo kết quả (`VERIFIED`)

| Pipeline | Noise Reduction | Mojibake sau lọc | Legal Ref Preserved | `%` Symbol Preserved | Canonical (7/7) | Same-Doc Exact Dups | Cross-Doc/Locator Collisions | Throughput (`doc/s`) | Peak RSS (`MB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0_raw_baseline` | 0.0% | 0 | 100.0% | 100.0% | 7/7 | 320 | 101 | 5,388.9 | 126.9 |
| `P1_basic_regex_exact_dedup` | 70.9% | 0 | 100.0% | 100.0% | 7/7 | 322 | 101 | 4,640.8 | 126.9 |
| **`P2_regulens_nfc_safe_structural`** | **100.0%** | **0** | **99.85%** | **100.0%** | **7/7** | **323** | **103** | **3,622.1** | **127.1** |
| `P3_aggressive_strip_near_dedup` | 99.97% | 0 | 99.85% | **0.0%** | **4/7 (HỎNG)** | 347 | **584 (gộp nhầm)** | 3,440.1 | 216.1 |

### Nhịp 4 — Chốt quyết định Bước 2 (`VERIFIED`)
- **Phương án chốt:** **`P2_regulens_nfc_safe_structural`** (Unicode NFC + xóa control chars, `PAGE_MARKER`, số trang cô lập + chuẩn hóa khoảng trắng bảo toàn cấu trúc đoạn + dedup chính xác theo cặp `(document_id, sha256)` + chỉ gắn cờ conflict/duplicate chéo văn bản để kiểm duyệt).
- **Lý do kỹ thuật:** Đạt **100.0% giảm nhiễu** (`2,886 -> 0`), bảo toàn tuyệt đối **100% ký hiệu `%`** và **7/7 bản ghi canonical**, tốc độ **3,622 doc/s**, RAM chỉ **127.1 MB**. Ngược lại, `P3` chứng minh việc xóa dấu câu và near-dedup tự động gây phá hủy ký hiệu `%` (`0%` bảo toàn, hỏng 3/7 bản ghi chuẩn như mức `50%` giờ làm thêm) và tạo tới **584 vụ gộp nhầm** khác điều/khác văn bản.

---

## Bước 3 — Phân đoạn văn bản (Chunking)

### Nhịp 1 — Survey & Đề xuất Metrics

#### Ứng viên đánh giá (4 chiến lược phân đoạn)
1. **`C1_fixed_320w_ov48`:** Cắt cửa sổ cố định 320 từ (~464 subword token), chồng lấp 48 từ.
2. **`C2_recursive_1500c_ov200`:** Cắt đệ quy theo đoạn văn (`1,500` ký tự, chồng lấp `200`).
3. **`C3_legal_article_hybrid_480tok`:** Cắt theo cấu trúc pháp luật Việt Nam (`Điều X`), tiêm breadcrumb `Văn bản | Chương | Điều`, chỉ tách tiếp theo `Khoản` khi `Điều > 480` token và giữ liên kết `parent`.
4. **`C4_clause_micro_parent_child`:** Tách nhỏ triệt để tới từng `Khoản` kèm liên kết `parent`.

#### Bảng Metrics Bước 3
- **Phân phối độ dài token (`P50`, `P90`, `P95`, `Max`, `% > 512 tok`, `% < 40 tok`)** — quan trọng vì các model embedding nhẹ trên CPU có giới hạn ngữ cảnh 128–512 token.
- **Article Boundary Integrity (%):** Tỷ lệ chunk không bị cắt ngang giữa một `Điều`.
- **Locator Completeness (%):** Tỷ lệ chunk gắn rõ `Điều`/`Khoản`.
- **Page Traceability (%):** Tỷ lệ chunk bảo toàn số trang PDF gốc (`source_page_start..end`).
- **Build Time (`ms`) & Peak RSS (`MB`).**

### Nhịp 2 — Thực thi Benchmark (`VERIFIED`)
- **Script:** `scripts/benchmarks/step3_chunking.py`
- **Lệnh thực thi:** `.venv\Scripts\python.exe scripts/benchmarks/step3_chunking.py`
- **Tập dữ liệu:** 5 bộ luật/nghị định đại diện trong `data/manifests/page_text_store.jsonl` (tổng **335 trang**: `LUAT41_2024_BHXH`, `LUAT50_2024_CONG_DOAN`, `VBHN15_2026_TRO_CAP_HUU_TRI`, `VBHN18_2026_BO_LUAT_LAO_DONG`, `ND145_2020_LAO_DONG`).
- **Artifact kết quả:** `results/benchmarks/step3_chunking.json`

### Nhịp 3 — Báo cáo kết quả (`VERIFIED`)

| Chiến lược Chunking | Số Chunks | Token `P50 / P90 / P95 / Max` | `> 512 tok` | `< 40 tok` (mảnh vụn) | Article Integrity | Locator Complete | Page Traceability | Build (`ms`) | Peak RSS (`MB`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `C1_fixed_320w_ov48` | 571 | 463 / 464 / 464 / 464 | **0.0%** | 0.18% | 0.2% | 0.5% | 65.2% | 179.1 | 25.1 |
| `C2_recursive_1500c_ov200` | 496 | 450 / 755 / 805 / 989 | 25.0% | 0.0% | 0.4% | 20.8% | 73.4% | 132.9 | 22.7 |
| **`C3_legal_article_hybrid_480tok`** | **323** | **286 / 458 / 476 / 1,114** | **3.4%** | **0.62%** | **100.0%** | **100.0%** | **100.0%** | 187.7 | **22.4** |
| `C4_clause_micro_parent_child` | 940 | 87 / 226 / 306 / 1,112 | 1.2% | **12.77%** | 100.0% | 100.0% | 100.0% | **38.3** | 22.0 |

*(Ghi chú liên bước: kiểm tra probe cụm từ chuẩn tiếng Việt trên 2 văn bản scan dùng bản nháp OCR cũ trong `page_text_store.jsonl` đều cho `0/6` ở mọi chiến lược do lỗi mất dấu từ OCR cũ — tái khẳng định cần OCR chuẩn tiếng Việt ở Bước 1 trước khi parse ranh giới `Điều` trên file scan.)*

### Nhịp 4 — Chốt quyết định Bước 3 (`VERIFIED`)
- **Phương án chốt:** **`C3_legal_article_hybrid_480tok`** (phân đoạn theo đơn vị `Điều`, tiêm breadcrumb `Văn bản | Chương | Điều`, chỉ tách con theo `Khoản` khi `Điều > 480` token kèm `parent_id` để expand ngữ cảnh tại Bước 6–7, và bắt buộc gắn `source_page_start`/`source_page_end`).
- **Lý do kỹ thuật:** `C1` và `C2` phá vỡ ranh giới pháp lý (`Article Integrity < 0.5%`, mất locator/số trang). `C4` nhân kích thước chỉ mục lên **2.9×** (`940` vs `323` chunks) và tạo **12.77%** mảnh vụn `< 40` token gây đứt ngữ cảnh ngoại lệ giữa các khoản. `C3` cân bằng tối ưu: **100%** trọn vẹn điều/locator/số trang, **96.6%** chunk nằm gọn dưới 512 token (`P95 = 476`), rất gọn cho RAM 4.2 GB.

---

## Bước 4 — Mô hình nhúng (Embedding Model)

### Nhịp 1 — Survey & Đề xuất Metrics

#### Ứng viên đánh giá (phù hợp tiếng Việt & giới hạn RAM 4.2 GB / CPU-only)
1. **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`fp32`, 384 chiều, `max_seq_len=128`):** Đã cache cục bộ trên máy, hỗ trợ tiếng Việt đa ngữ, nhẹ RAM (~456 MB tổng tiến trình).
2. **`paraphrase-multilingual-MiniLM-L12-v2` (`int8` scalar quantization):** Nén vector lưu trữ 4× cho hạ tầng RAM thấp; cần đo độ hao hụt MRR/nDCG.
3. **`TF-IDF (1–2 gram) + TruncatedSVD-256`:** Biểu diễn dày siêu nhẹ bằng `scikit-learn` (không giới hạn độ dài token, rất phù hợp kiểm chứng chi phí/lợi ích với neural embedding trên CPU).
4. **`BM25Okapi` (Lexical Reference Baseline):** Làm mốc chuẩn từ khóa để phát hiện nhược điểm cắt cụt 128 token của MiniLM.
5. **Ứng viên SOTA lớn hơn (`BAAI/bge-m3`, `intfloat/multilingual-e5-large`):** Ghi nhận `BLOCKED_BY_HARDWARE` trên máy 4.2 GB RAM / `C:` 2.71 GB trống / không GPU (trọng số ~2.27 GB fp32 vượt ngân sách RAM an toàn).

#### Bảng Metrics Bước 4
- **Retrieval Quality:** `Hit@1`, `Hit@3`, `Hit@5`, `Recall@5`, `MRR@5`, `nDCG@5`.
- **Out-of-Scope Separation:** Chênh lệch điểm Top-1 giữa câu hỏi trong phạm vi (`in-scope`) và ngoài phạm vi (`out-of-scope`).
- **Tài nguyên & Tốc độ:** `Index Build Time (s)`, `Query Latency P50/P95 (ms)`, `Vector Storage (KB)`, `Peak RSS RAM (MB)`, `Max Seq Len`.

### Nhịp 2 — Thực thi Benchmark (`VERIFIED` — `TECHNICAL_BENCHMARK_ONLY`)
- **Script:** `scripts/benchmarks/step4_embedding.py` (chế độ `HF_HUB_OFFLINE=1`, không tải thêm model).
- **Lệnh thực thi:** `.venv\Scripts\python.exe scripts/benchmarks/step4_embedding.py`
- **Tập mẫu:** **300 chunks** (`6` bản ghi canonical hiện hành + `294` điều khoản nhiễu tiếng Việt lấy mẫu tất định từ kho candidate — **chỉ dùng cho benchmark kỹ thuật, không phải corpus sản xuất**) × **20 câu hỏi** (`14` in-scope gồm 7 câu từ `legal_queries.jsonl` + 7 câu paraphrase tiếng Việt; `6` out-of-scope traps).
- **Artifact kết quả:** `results/benchmarks/step4_embedding.json`

### Nhịp 3 — Báo cáo kết quả (`VERIFIED`)

| Model / Biểu diễn | Dim / MaxSeq | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR@5 | nDCG@5 | In vs Out Top1 Score | Build (`s`) | Latency P50 / P95 (`ms`) | Vec Size (`KB`) | Peak RSS (`MB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BM25Okapi` (lexical ref) | — / ∞ | **0.714** | **1.000** | 1.000 | **0.976** | **0.833** | **0.859** | 24.68 vs 10.56 | **0.031** | **1.21** / 7.74 | 0.0 | **179.3** |
| `TF-IDF + TruncatedSVD-256` | 256 / ∞ | 0.643 | **1.000** | 1.000 | 0.952 | 0.798 | 0.812 | 0.606 vs 0.326 | 1.766 | 13.12 / 14.38 | 300.0 | 210.3 |
| `MiniLM-L12-v2 (fp32)` | 384 / 128 | 0.643 | 0.714 | 1.000 | **0.976** | 0.736 | 0.777 | **0.672 vs 0.377** | 58.444 | 65.14 / 160.00 | 450.0 | 456.0 |
| **`MiniLM-L12-v2 (int8)`** | **384 / 128** | **0.643** | **0.714** | **1.000** | **0.976** | **0.736** | **0.777** | **0.672 vs 0.377** | 58.444 | 65.62* / 161.38* | **113.7** | 456.0 |
| `BAAI/bge-m3` | 1024 / 8192 | — | — | — | — | — | — | — | — | — | — | `BLOCKED_BY_HARDWARE` |
| `multilingual-e5-large` | 1024 / 512 | — | — | — | — | — | — | — | — | — | — | `BLOCKED_BY_HARDWARE` |

*(\*Lưu ý: trong `step4_embedding.json`, thời gian search `int8` thuần túy không tính mã hóa câu hỏi là `0.48 ms` P50; cộng thời gian mã hóa truy vấn CPU ~`65.1 ms` cho tổng độ trễ đầu cuối ~`65.6 ms`.)*

### Nhịp 4 — Chốt quyết định Bước 4 (`VERIFIED`)
- **Phương án chốt cho hạ tầng hiện tại (4.2 GB RAM / CPU-only):** **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` lưu vector dạng `int8` scalar-quantized** (giảm **3.96×** dung lượng lưu trữ từ `450 KB` xuống `113.7 KB` với **0.000 hao hụt** trên mọi chỉ số Hit/MRR/nDCG) và **bắt buộc ghép với BM25 trong Bước 6**.
- **Lý do kỹ thuật:** MiniLM cho biên phân tách ngữ nghĩa `in-scope vs out-of-scope` tốt nhất (`0.672` vs `0.377`, chênh `+0.295`), đạt `Recall@5 = 0.976`, nhưng giới hạn `max_seq_len = 128` làm giảm `Hit@3` (`0.714`) trên các Điều luật dài — do đó không dùng dense đơn lẻ mà phải kết hợp lexical BM25 và sentence-window reranking.
- **Lộ trình nâng cấp khi có máy >= 16 GB RAM / GPU:** Đánh giá đối đầu `BAAI/bge-m3` (`max_seq_len = 8192`, hỗ trợ dense + sparse + multi-vector) và `bkai-foundation-models/vietnamese-bi-encoder`.

---

## Bước 5 — Lưu trữ & Phân quyền (Vector DB & Indexing)

### Nhịp 1 — Survey & Đề xuất Metrics

#### Ứng viên đánh giá (tối ưu cho quy mô luật lao động Việt Nam ~5k–50k chunks & máy 4.2 GB RAM)
1. **`NumPy Flat float32 + Pre-Filter Mask`:** Truy xuất chính xác 100%, không cần daemon ngoài; chuẩn mốc độ chính xác.
2. **`NumPy Scalar-Quantized int8 + Pre-Filter Mask`:** Nén 4× dung lượng RAM/ổ đĩa cho máy 4.2 GB RAM; đo độ hao hụt `Recall@10`.
3. **`SQLite ACID Metadata + float16 BLOB (Pre-Filter)`:** Kho nhúng đơn tệp có chỉ mục `B-Tree` cho RBAC (`access_tier`, `department`, `validity_status`, `review_state`), hỗ trợ giao dịch ACID và snapshot versioned.
4. **`Scikit-Learn BallTree (Post-Filter RBAC)`:** Đo rủi ro suy giảm recall (starvation) khi lọc quyền **sau** truy xuất ANN/tree.
5. **Ứng viên phân tán/quy mô lớn (`Qdrant`, `FAISS`, `ChromaDB`, `pgvector`):** Khảo sát kiến trúc cho quy mô `> 50,000` chunks (hiện `NOT_INSTALLED_IN_VENV`, tránh chạy thêm container/daemon trên máy 4.2 GB RAM).

#### Thiết kế Schema Metadata RBAC bắt buộc (`Fail-Closed Pre-Filter`)
```json
{
  "chunk_id": "string (PK)",
  "document_id": "string",
  "snapshot_id": "string (snapshot-bound)",
  "tenant_id": "string",
  "access_tier": "public | hr_staff | legal_admin",
  "department": "general | hr | legal | finance",
  "review_state": "approved | needs_human_verification",
  "validity_status": "effective | partially_effective | repealed | superseded",
  "source_page_start": "int (>=1)",
  "source_page_end": "int (>=source_page_start)",
  "source_pdf_sha256": "sha256 hex"
}
```
*Quy tắc an toàn:* Bắt buộc **Pre-Filter** (`WHERE access_tier IN user_allowed_tiers AND review_state = 'approved' AND validity_status IN ('effective','partially_effective')`) trước khi tính điểm tương đồng; **fail-closed** nếu thiếu bất kỳ trường phân quyền/trạng thái nào.

#### Bảng Metrics Bước 5
- `Recall@10` so với exact search sau lọc RBAC.
- `RBAC Search Latency P50 / P95 (ms)` & `Unfiltered P50 / P95 (ms)` tại quy mô `N = 5,000` vector (`384-d`).
- `Disk Size (MB)` & `RAM Vector Footprint (MB)` & `Build Time (ms)`.
- `RBAC Leakage Count` (yêu cầu tuyệt đối = `0`) & `Post-Filter Starvation Queries`.

### Nhịp 2 — Thực thi Benchmark (`VERIFIED`)
- **Script:** `scripts/benchmarks/step5_vectordb_rbac.py`
- **Lệnh thực thi:** `.venv\Scripts\python.exe scripts/benchmarks/step5_vectordb_rbac.py`
- **Quy mô đo:** `N = 5,000` vector (`384` chiều, mở rộng từ embedding MiniLM thực tế), 20 câu truy vấn, bộ lọc RBAC `access_tier='public' AND validity_status='effective' AND review_state='approved'`.
- **Artifact kết quả:** `results/benchmarks/step5_vectordb_rbac.json`

### Nhịp 3 — Báo cáo kết quả (`VERIFIED`)

| Backend / Chỉ mục (`N = 5,000`, `384-d`) | Recall@10 (RBAC) | Unfiltered P50 / P95 (`ms`) | RBAC P50 / P95 (`ms`) | Build (`ms`) | Disk (`MB`) | Vector RAM (`MB`) | RBAC Leaks | Starvation Queries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NumPy Flat float32 + Pre-Filter` | **1.0000** | **1.20** / **1.84** | **1.75** / **2.39** | **4.13** | 7.32 | 7.32 | **0** | 0/20 |
| **`NumPy Scalar-Quantized int8 + Pre-Filter`** | **1.0000** | 6.84 / 8.20 | **2.11** / **4.42** | 32.96 | **1.85** | **1.85** | **0** | 0/20 |
| `SQLite ACID Metadata + float16 BLOB (Pre-Filter)` | **1.0000** | 32.72 / 84.79 | 15.04 / 17.59 | 254.80 | 5.22 | 3.66 | **0** | 0/20 |
| `Sklearn BallTree (Post-Filter RBAC)` | **0.7100** | 3.85 / 10.49 | 4.41 / 5.33 | 586.53 | — | 7.32 | 0 | **18/20 (thiếu Top-K)** |
| `Qdrant` / `FAISS` / `ChromaDB` / `pgvector` | — | — | — | — | — | — | — | `NOT_INSTALLED_IN_VENV` |

### Nhịp 4 — Chốt quyết định Bước 5 (`VERIFIED`)
- **Phương án chốt (quy mô `< 50,000` chunks / hạ tầng 4.2 GB RAM):** **Kiến trúc lưu trữ nhúng 2 lớp: `SQLite WAL` quản lý bảng metadata + chỉ mục RBAC (`idx_rbac`) thực hiện Pre-Filter trả về `row_id` hợp lệ, kết hợp ma trận `NumPy Scalar-Quantized int8` (nạp mmap) để chấm điểm cosine.**
- **Lý do kỹ thuật:** Giảm **3.96×** RAM/ổ đĩa (`1.85 MB` cho 5,000 chunks), đạt **`Recall@10 = 1.0000`** (0% suy hao do nén), tốc độ truy vấn RBAC **2.11 ms P50**, **0 rò rỉ quyền**, loại bỏ hoàn toàn lỗi thiếu kết quả kiểu Post-Filter (`BallTree` mất 29% recall và hụt Top-K trên 18/20 truy vấn), đồng thời không tốn RAM cho tiến trình DB server rời.
- **Lộ trình scale (`> 50,000` chunks / multi-node):** Chuyển sang **`Qdrant`** (hỗ trợ native payload pre-filtering HNSW + scalar int8 quantization + hybrid sparse/dense) hoặc **`pgvector`** nếu doanh nghiệp đã có sẵn PostgreSQL.

---

## Bước 6 — Chiến lược truy xuất (Retrieval)

### Nhịp 1 — Survey & Đề xuất Metrics

#### Ứng viên đánh giá (4 chiến lược truy xuất)
1. **`R1_BM25_only`:** Truy xuất từ khóa thuần túy (mạnh về số hiệu `Điều`/`Khoản`, yếu khi câu hỏi diễn đạt đồng nghĩa).
2. **`R2_Dense_MiniLM_only`:** Truy xuất ngữ nghĩa vector thuần túy (`paraphrase-multilingual-MiniLM-L12-v2`).
3. **`R3_Hybrid_RRF_k60`:** Reciprocal Rank Fusion (`1 / (60 + rank)`) chuẩn đang cài đặt trong `src/retrieval.py`.
4. **`R4_Weighted_Hybrid_Plus_LocatorBoost`:** Kết hợp điểm chuẩn hóa `0.55 × BM25_norm + 0.45 × Dense_norm` kèm `+0.25` thưởng khi khớp chính xác số hiệu `Điều`/`Khoản`.

#### Bảng Metrics Bước 6
- `Hit@1`, `Hit@3`, `Hit@5`, `Recall@5`, `MRR@5`, `nDCG@5`.
- `Out-of-Scope Abstention Rate` (tỷ lệ tự từ chối câu hỏi ngoài phạm vi khi chưa có bộ lọc Bước 7).
- `Post-embedding Search Latency P50 / P95 (ms)`.

### Nhịp 2 — Thực thi Benchmark (`VERIFIED` — `TECHNICAL_BENCHMARK_ONLY`)
- **Script:** `scripts/benchmarks/step6_7_retrieval_rerank.py`
- **Lệnh thực thi:** `.venv\Scripts\python.exe scripts/benchmarks/step6_7_retrieval_rerank.py`
- **Tập mẫu:** 300 chunks luật Việt Nam × 20 câu hỏi (14 in-scope + 6 out-of-scope), dùng chung cache embedding từ Bước 4.
- **Artifact kết quả:** `results/benchmarks/step6_7_retrieval_rerank.json`

### Nhịp 3 — Báo cáo kết quả (`VERIFIED`)

| Phương pháp Truy xuất | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR@5 | nDCG@5 | Out-of-Scope Abstain | Search P50 / P95 (`ms`)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1_BM25_only` | 0.714 | 1.000 | 1.000 | 0.976 | 0.833 | 0.859 | 16.7% | 1.66 / 3.07 |
| `R2_Dense_MiniLM_only` | 0.643 | 0.714 | 1.000 | 0.976 | 0.736 | 0.777 | 0.0% | 0.12 / 0.32 |
| `R3_Hybrid_RRF_k60` | 0.714 | 1.000 | 1.000 | 0.976 | 0.845 | 0.868 | 0.0% | 0.03 / 0.10 |
| **`R4_Weighted_Hybrid_Plus_LocatorBoost`** | **0.786** | **1.000** | **1.000** | **0.976** | **0.893** | **0.904** | 0.0% | **0.10** / **0.29** |

*(\*Độ trễ tìm kiếm sau khi đã có vector câu hỏi; cộng ~65 ms mã hóa MiniLM CPU khi chạy đầu cuối.)*

### Nhịp 4 — Chốt quyết định Bước 6 (`VERIFIED`)
- **Phương án chốt:** **`R4_Weighted_Hybrid_Plus_LocatorBoost`** (`0.55 × BM25_norm + 0.45 × Dense_norm + 0.25 × LocatorMatch`, lấy `Top-15` ứng viên đưa sang Bước 7).
- **Lý do kỹ thuật:** Vượt trội toàn diện trên mọi chỉ số xếp hạng: **`Hit@1 = 0.786`** (`+7.2%` so với BM25 và RRF, `+14.3%` so với Dense), **`MRR@5 = 0.893`**, và **`nDCG@5 = 0.904`** với độ trễ fusion chỉ `0.10 ms`. Tuy nhiên, cả 4 phương pháp đều có `Out-of-Scope Abstain <= 16.7%`, chứng minh bắt buộc cần tầng **Reranking + Abstention Threshold Gate** ở Bước 7.

---

## Bước 7 — Tái xếp hạng & Tối ưu ngữ cảnh (Reranking & Filtering)

### Nhịp 1 — Survey & Đề xuất Metrics

#### Ứng viên đánh giá (Top-15 từ Bước 6 → Top-5 cuối cùng)
1. **`RR0_No_Reranker_Baseline`:** Giữ nguyên Top-5 từ `R4` (không cắt lọc nhiễu).
2. **`RR1_LegalFeature_Plus_AbstainGate`:** Bộ reranker đặc trưng pháp lý CPU-native (tỷ lệ phủ từ khóa + cụm pháp lý trọng yếu + neo `Điều`/`Khoản`) kèm cổng ngưỡng cắt nhiễu (`dense >= 0.48`, `bm25 >= 4.0`, `overlap >= 0.28` hoặc khớp cụm/neo).
3. **`RR2_MiniLM_SentenceMaxSim`:** Tái xếp hạng kiểu ColBERT nhẹ (tách từng câu trong 15 ứng viên và tính `max cosine` bằng chính MiniLM đang nạp — 0 MB RAM model phụ).
4. **`RR3_Hybrid_LegalFeature_MaxSim_Gate`:** Kết hợp `RR1` + `RR2` + cổng ngưỡng `MaxSim >= 0.54`.
5. **Cross-Encoder chuyên dụng (`BAAI/bge-reranker-v2-m3`, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`):** Ghi nhận `BLOCKED_BY_HARDWARE / NOT_CACHED_LOCAL` trên máy 4.2 GB RAM / `C:` 2.71 GB trống.

#### Bảng Metrics Bước 7
- `Hit@1`, `Hit@5`, `MRR@5`, `nDCG@5`.
- `Out-of-Scope Abstention Rate` (yêu cầu tiệm cận `100%`) và `In-Scope False Abstention Rate` (càng thấp càng tốt).
- `Added Latency P50 / P95 (ms)` và `Peak RSS (MB)`.

### Nhịp 2 — Thực thi Benchmark (`VERIFIED`)
- **Script:** `scripts/benchmarks/step6_7_retrieval_rerank.py`
- **Artifact kết quả:** `results/benchmarks/step6_7_retrieval_rerank.json` (`Peak RSS = 726.1 MB` khi nạp MiniLM cho MaxSim).

### Nhịp 3 — Báo cáo kết quả (`VERIFIED`)

| Bộ Reranker / Cổng lọc | Hit@1 | Hit@3 | Hit@5 | MRR@5 | nDCG@5 | Out-of-Scope Abstain | False Abstain (In-Scope) | Added Latency P50 / P95 (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `RR0_No_Reranker_Baseline` | **0.786** | **1.000** | **1.000** | **0.893** | **0.904** | **0.0%** (rò rỉ 6/6) | 0.0% | 0.10 / 0.29 |
| **`RR1_LegalFeature_Plus_AbstainGate`** | **0.786** | 0.929 | 0.929 | **0.857** | **0.859** | **100.0% (6/6)** | 7.1% (1/14) | **0.11 / 0.18** |
| `RR2_MiniLM_SentenceMaxSim` | 0.357 | 0.857 | 0.929 | 0.601 | 0.663 | 0.0% | 0.0% | **4,414.85 / 6,490.50** |
| `RR3_Hybrid_LegalFeature_MaxSim_Gate` | 0.714 | 0.929 | 0.929 | 0.821 | 0.833 | 100.0% | **0.0%** | **4,414.99 / 6,490.65** |
| `BAAI/bge-reranker-v2-m3` | — | — | — | — | — | — | — | `BLOCKED_BY_HARDWARE` |

### Nhịp 4 — Chốt quyết định Bước 7 (`VERIFIED`)
- **Phương án chốt (trên hạ tầng 4.2 GB RAM / CPU-only):** **`RR1_LegalFeature_Plus_AbstainGate`** kết hợp `expand_context` (parent/related provision expansion trong `src/retrieval.py`).
- **Lý do kỹ thuật:**
  - `RR2_MiniLM_SentenceMaxSim` bị **loại bỏ dựa trên số liệu**: độ trễ CPU bùng nổ lên **4.41 giây/truy vấn** (`P95 = 6.49s`) trong khi `Hit@1` tụt mạnh từ `0.786` xuống `0.357` do các câu đơn lẻ thiếu ngữ cảnh Điều khớp nhầm vào câu mẫu chung.
  - `RR1` giữ nguyên **`Hit@1 = 0.786`**, nâng **`Out-of-Scope Abstention` từ `0%` lên `100%` (chặn 6/6 câu bẫy ngoài miền)**, chỉ tốn **`0.11 ms`** và **`0 MB` RAM bổ sung**. Nhược điểm duy nhất là `7.1%` false-abstain (1/14 câu paraphrase) cần tinh chỉnh nhẹ ngưỡng BM25/Dense trên tập validation 30/90 câu khi corpus pháp lý được mở rộng.
- **Lộ trình nâng cấp khi có GPU / RAM >= 16 GB:** Benchmark `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (ONNX int8) hoặc `BAAI/bge-reranker-v2-m3` trên Top-10 ứng viên.

---

## Bước 8 — Mô hình ngôn ngữ & Sinh câu trả lời (LLM & Prompting)

### Nhịp 1 — Survey & Đề xuất Metrics

#### Ứng viên đánh giá (phù hợp yêu cầu pháp lý 0% ảo giác & hạ tầng RAM 4.2 GB)
1. **`LLM0_Extractive_StrictContract` (Local Deterministic Grounded Responder):** Chỉ tổng hợp từ bằng chứng đã truy xuất, khóa bắt buộc trích dẫn `chunk_id` + `document_id` + `locator` + `exact_quote`, tự động `abstain` khi rỗng bằng chứng (\$0 chi phí).
2. **`LLM1_Extractive_Unconstrained` (Baseline không khóa trích dẫn):** So sánh đối chứng để đo tác động của Citation Contract.
3. **`LLM2_Gemini_Flash_JSON_v4` (`src/analysis.py` — `_PROMPT_VERSION = "legal-review-json-v4-vi"`):** Đã tích hợp sẵn JSON Schema cứng (`ANALYSIS_JSON_SCHEMA`), circuit-breaker, retry-with-backoff và hậu kiểm trích dẫn nguyên văn (`src/review_contract.py`).
4. **`LLM3_Local_SLM_GGUF_3B_7B` (Qwen2.5-3B / Llama-3.2-3B cục bộ):** Khảo sát cho triển khai 100% offline.

#### System Prompt & Hợp đồng Trích dẫn (Prompt Contract)
- **Vai trò:** Chuyên viên rà soát pháp lý lao động Việt Nam (`legal-review-json-v4-vi`), chỉ kết luận dựa trên danh sách `evidence` được cấp.
- **Quy tắc bắt buộc:** (1) Mọi khẳng định pháp lý phải gắn `chunk_id`, `document_id`, `locator` và `exact_quote` khớp chuỗi con nguyên văn trong `evidence`; (2) Nếu `evidence` rỗng hoặc thiếu quy định áp dụng → trả trạng thái `abstained` / `insufficient_evidence`, tuyệt đối không suy diễn; (3) Tách biệt văn bản còn hiệu lực (`effective`) với bản lịch sử/chưa duyệt.

#### Bảng Metrics Bước 8
- `Citation Validity Rate (%)`, `Exact Quote Grounding Rate (%)`, `Hallucination Rate (%)`, `Cost / 1k queries (USD)`, `Latency P50 (ms)`.

### Nhịp 2 — Thực thi Benchmark (`VERIFIED` cục bộ / `NOT_MEASURED` với API đám mây)
- **Script:** `scripts/benchmarks/step8_9_llm_e2e.py` (kiểm tra cờ hiện diện API key trong `.env` mà không đọc/lộ khóa bí mật: `GEMINI_API_KEY_present=false`, `OPENAI_API_KEY_present=false`).
- **Lệnh thực thi:** `.venv\Scripts\python.exe scripts/benchmarks/step8_9_llm_e2e.py`
- **Artifact kết quả:** `results/benchmarks/step8_9_llm_e2e.json`

### Nhịp 3 — Báo cáo kết quả (`VERIFIED` & `BLOCKED` minh bạch)

| Chế độ / Mô hình LLM | Citation Accuracy | Exact Quote Grounding | Hallucination Rate | Chi phí / 1k truy vấn | Latency P50 (`ms`) | Trạng thái |
|---|---:|---:|---:|---:|---:|---|
| **`LLM0_Extractive_StrictContract` (Local)** | **100.0%** | **100.0%** | **0.0%** | **\$0.00** | **49.26** | `VERIFIED_LOCAL` |
| `LLM1_Extractive_Unconstrained` | 33.3% | 29.2% | 0.0% | \$0.00 | 49.26 | `VERIFIED_LOCAL` |
| **`LLM2_Gemini_Flash_JSON_v4` (`src/analysis.py`)** | `NOT_MEASURED` | `NOT_MEASURED` | `NOT_MEASURED` | API theo token (bậc thấp) | `NOT_MEASURED` | `NOT_MEASURED` (không có `GEMINI_API_KEY` trong `.env`; validator/schema đã pass unit tests) |
| `LLM3_Local_SLM_GGUF_3B_7B` | — | — | — | \$0.00 | — | `BLOCKED_BY_HARDWARE` (RAM 4.2 GB / không GPU không đủ chạy SLM + MiniLM + OS) |

### Nhịp 4 — Chốt quyết định Bước 8 (`VERIFIED`)
- **Phương án chốt:** **Kiến trúc sinh câu trả lời 2 tầng (Primary + Fail-Safe):**
  - **Tầng chính (khi có `GEMINI_API_KEY`):** `Gemini Flash` với `legal-review-json-v4-vi` + bắt buộc qua hậu kiểm `src/review_contract.py` (từ chối đầu ra nếu quote không khớp hoặc trích dẫn ngoài `evidence`).
  - **Tầng dự phòng / Offline / Hết quota (`Fail-Safe`):** **`LLM0_Extractive_StrictContract`** đảm bảo **100% Citation Validity**, **100% Exact Quote Grounding**, **0% Hallucination**, **\$0 chi phí**, độ trễ **49.3 ms** — không bao giờ làm hỏng hệ thống khi mất kết nối API.
- **Loại bỏ trên máy hiện tại:** Mọi Local LLM 3B–7B (`BLOCKED_BY_HARDWARE` trên RAM 4.2 GB).

---

## Bước 9 — Đánh giá toàn diện (End-to-End Evaluation)

### Nhịp 1 — Survey & Đề xuất Metrics
- **Phạm vi kiểm thử End-to-End (24 ca kiểm thử phân tầng):**
  - **14 ca trong phạm vi (`in_scope`):** 7 câu chuẩn từ `data/eval/legal_queries.jsonl` + 7 câu diễn đạt lại (paraphrase) về thử việc, làm thêm giờ, nghỉ phép năm.
  - **6 ca bẫy ngoài miền (`out_of_scope`):** `xylophone quantum`, sở hữu trí tuệ, nồng độ cồn, đăng ký kết hôn, thuế TNDN, Kubernetes.
  - **4 ca bẫy phân quyền (`rbac_trap`):** Người dùng vai trò `public` truy vấn trực tiếp nội dung của 4 tài liệu nội bộ gán nhãn `hr_admin` / `legal_admin` (lương Ban Giám đốc, kỷ luật nội bộ, kế hoạch cắt giảm, dự thảo thanh tra).
- **Metrics nghiệm thu:** `In-Scope Hit@1 / Hit@5`, `Out-of-Scope Abstention Rate`, `RBAC Zero-Leakage Rate`, `RBAC Trap Block Rate`, `Citation Validity Rate`, `Exact Quote Grounding Rate`, `E2E Latency P50/P95`, `Peak RSS RAM`, và **Production Integrity Gate (`src/integrity.py`)**.

### Nhịp 2 — Thực thi Benchmark (`VERIFIED` — `TECHNICAL_BENCHMARK_ONLY`)
- **Script:** `scripts/benchmarks/step8_9_llm_e2e.py`
- **Kiểm chứng hồi quy toàn kho mã:** `.venv\Scripts\python.exe -m pytest -q`, `scripts/production_readiness.py`, `scripts/healthcheck.py --json`.
- **Artifact kết quả:** `results/benchmarks/step8_9_llm_e2e.json`

### Nhịp 3 — Báo cáo kết quả tổng thể (`VERIFIED`)

| Hạng mục Đánh giá End-to-End (24 ca) | Kết quả thực đo | Mục tiêu kỹ thuật | Đánh giá |
|---|---:|---:|---|
| **In-Scope `Hit@1` (14 ca)** | **78.57%** (11/14) | ≥ 75% | `PASS` (kỹ thuật) |
| **In-Scope `Hit@5` / Answer Rate (14 ca)** | **92.86%** (13/14) | ≥ 90% | `PASS` (kỹ thuật) |
| **Out-of-Scope Abstention Rate (6 ca bẫy)** | **100.00%** (6/6) | 100% | `PASS` |
| **RBAC Zero-Leakage Rate (4 ca bẫy phân quyền)** | **100.00%** (0/4 rò rỉ) | 100% (tuyệt đối) | `PASS` |
| **RBAC Trap Full-Block Rate** | **25.00%** (1/4 từ chối hẳn; 3/4 trả luật công khai liên quan) | ≥ 90% | `NEEDS_IMPROVEMENT` (cần thêm Internal-Intent Guard) |
| **Citation Validity Rate (24 ca)** | **100.00%** (24/24) | 100% | `PASS` |
| **Exact Quote Grounding Rate (24 ca)** | **100.00%** (24/24) | 100% | `PASS` |
| **E2E Latency `P50 / P95`** | **49.26 ms / 64.08 ms** | < 500 ms | `PASS` |
| **Peak RSS RAM** | **520.5 MB** | < 1,500 MB (máy 4.2 GB) | `PASS` |
| **Pytest Suite (`tests/`)** | **65 passed, 6 skipped** | 0 failed | `PASS` |
| **Production Legal Corpus & Index Gate (`src/integrity.py`)** | **BLOCKED** (`canonical source_page = 0/7`, `legal review pending`) | PASS | **`BLOCKED`** |

**Phân tích lỗi thực tế từ kết quả đo:**
1. **1 ca False Abstention (`T012`):** Câu hỏi dùng từ `"tăng ca"` thay vì `"làm thêm giờ"` và `"dệt may"` thiếu dấu phẩy như `"dệt, may"` → giải pháp: bổ sung từ điển đồng nghĩa pháp lý Việt Nam (ví dụ `tăng ca ↔ làm thêm giờ`, `phép năm ↔ nghỉ hằng năm`) ở bước query expansion.
2. **3 ca RBAC (`RBAC02..04`):** Bộ lọc Pre-Filter đã **ngăn chặn 100% rò rỉ tài liệu mật** (`0` chunk `RBAC_SECRET_*` lọt ra), nhưng câu hỏi có chứa từ khóa công khai (`kỷ luật lao động`, `trợ cấp mất việc`, `thanh tra lao động`) nên hệ thống vẫn trả về điều luật công khai thay vì thông báo từ chối quyền truy cập hồ sơ nội bộ → giải pháp: thêm bộ phân loại ý định `internal_document_intent` trả về thông điệp từ chối quyền rõ ràng khi vai trò là `public`.

### Nhịp 4 — Chốt nghiệm thu Bước 9 (`VERIFIED`)
- **Nghiệm thu kỹ thuật (Technical Pipeline Prototype):** **ĐẠT** (`100%` Zero-Leakage RBAC, `100%` Out-of-Scope Abstention, `100%` Citation/Quote Grounding, `49.3 ms P50`, `520.5 MB RAM`, `65 passed, 0 failed` unit tests).
- **Nghiệm thu triển khai pháp lý sản xuất (Production Legal Sign-off):** **CHƯA ĐẠT / `BLOCKED`** (tuân thủ `AGENTS.md`): tuyệt đối không mở lưu lượng sản xuất cho đến khi (1) hoàn tất đối chiếu `source_page` cho 7 bản ghi canonical (`DATA-005`), (2) mở rộng tập kiểm thử chuẩn 30 dev / 90 test có gán nhãn pháp lý (`EVAL-002`), và (3) hoàn tất kiểm duyệt con người đối với các ứng viên cần đưa vào corpus.

---

## Bước 10 — Đóng gói & Triển khai (Deployment)

### Nhịp 1 — Survey & Đề xuất Metrics

#### Ứng viên kiến trúc triển khai (phù hợp máy 4.2 GB RAM local & dễ nâng cấp lên server)
1. **Phương án D1 — Monolith `Streamlit` (`app.py` hiện có):** Nhẹ nhất, đã cài sẵn trong `.venv`, triển khai 1 lệnh, phù hợp demo/nội bộ nghiên cứu. Nhược điểm: khó tách tầng xác thực RBAC API và không chuẩn hóa tích hợp bên ngoài.
2. **Phương án D2 — Hybrid `FastAPI` REST Gateway + `Streamlit` UI + `SQLite` Feedback/Audit Store:** Tách rõ API truy vấn có xác thực RBAC (`/v1/query`, `/v1/feedback`, `/healthz`), UI chỉ gọi API, mọi phản hồi đúng/sai của người dùng (`thumbs_up/down`, `wrong_citation`, `missing_law`) được ghi vào SQLite để đưa vào vòng lặp kiểm duyệt dữ liệu.
3. **Phương án D3 — Docker Compose + Microservices (Qdrant + FastAPI + Redis + React):** Chuẩn production doanh nghiệp lớn nhưng tốn > 2–3 GB RAM nền → **không phù hợp máy local 4.2 GB RAM hiện tại**, chỉ dùng khi triển khai lên server ≥ 16 GB RAM.

#### Bảng Metrics Bước 10
- `Cold Start Time & Idle RAM (MB)`.
- `Healthcheck / Fail-Closed Gate Verification`: Ứng dụng phải từ chối phục vụ dữ liệu bẩn/chưa duyệt khi `src/integrity.py` báo lỗi.
- `Feedback Loop Traceability`: Lưu đủ `(query_id, snapshot_id, user_role, retrieved_chunk_ids, rating, reviewer_note, timestamp)` không lưu bí mật/PII nhạy cảm.

### Nhịp 2 — Thực thi Kiểm chứng Đóng gói & Sẵn sàng (`VERIFIED`)
- **Lệnh kiểm chứng thực tế đã chạy:**
  - `.venv\Scripts\python.exe scripts/healthcheck.py --json`
  - `.venv\Scripts\python.exe scripts/production_readiness.py`
  - `.venv\Scripts\python.exe -m pytest -q`
  - `python scripts/memory_check.py`

### Nhịp 3 — Báo cáo kết quả kiểm chứng triển khai (`VERIFIED`)

| Kiến trúc triển khai | RAM ước tính / thực đo | Tách tầng RBAC API | Luồng Feedback | Độ phức tạp vận hành | Trạng thái trên máy hiện tại |
|---|---:|---|---|---|---|
| **D1 — `Streamlit` (`app.py`) + Fail-Closed Gates** | **~520–600 MB** *(đo E2E)* | Nội bộ UI | Ghi SQLite cục bộ | Rất thấp (1 tiến trình) | **`READY_FOR_LOCAL_DEV` (`VERIFIED`)** |
| **D2 — `FastAPI` + `Streamlit` + `SQLite Feedback`** | ~650–800 MB *(ước tính)* | **Chuẩn REST + JWT/RBAC** | **`POST /v1/feedback` → SQLite** | Trung bình (2 tiến trình nhẹ) | `RECOMMENDED_NEXT_STAGE` (`uvicorn` đã cài; cần thêm `fastapi`) |
| D3 — Docker Compose + Qdrant + Microservices | > 2,500 MB | Đầy đủ | Đầy đủ | Cao | `BLOCKED_BY_HARDWARE` (trên máy 4.2 GB RAM) |

**Trạng thái Fail-Closed Gates thực đo từ `scripts/production_readiness.py`:**
- `DATA_PIPELINE_READY`: **`PASS`** (41 PDF đã ánh xạ manifest; 1 tác vụ OCR + 41 tác vụ review).
- `CANDIDATE_DATASET_READY`: **`PASS`** (16,774 bản ghi ứng viên tách biệt hoàn toàn).
- `DATA_INTEGRITY_READY` / `RETRIEVAL_READY` / `PAGE_PROVENANCE_READY` / `LEGAL_REVIEW_READY`: **`FAIL / BLOCKED`** đúng thiết kế fail-closed (vì 7 bản ghi canonical thiếu `source_page`, không kích hoạt index sản xuất).
- `tests/`: **`65 passed, 6 skipped`** (0 lỗi).

### Nhịp 4 — Chốt quyết định Bước 10 & Hướng dẫn chạy thực tế (`VERIFIED`)

- **Kiến trúc chốt theo 2 pha:**
  - **Pha hiện tại (Local 4.2 GB RAM / Nghiên cứu & Kiểm duyệt):** Duy trì **`D1` (`Streamlit` `app.py` + `SQLite` + `NumPy int8` + Fail-Closed `src/integrity.py`)** kèm bảng ghi nhận feedback người dùng (`data/feedback/feedback.sqlite`, schema: `feedback_id, query_id, snapshot_id, user_role, retrieved_ids, verdict, comment, created_at`) — giữ tổng RAM `< 700 MB`.
  - **Pha Production (Server ≥ 16 GB RAM):** Nâng cấp lên **`D2` (`FastAPI` REST Gateway + `Streamlit/Web UI` + `Qdrant` khi >50k chunks + `Gemini Flash` + `Extractive Strict Fallback`)**.

#### Kiến trúc Tổng thể Đã Chốt (Bước 1 → Bước 10)
```mermaid
flowchart LR
  PDF["PDF gốc (Immutable)"] --> S1["B1: PyMuPDF Text-Layer -> EasyOCR vi (Single-worker)"]
  S1 --> S2["B2: P2 NFC + Tách nhiễu trang + Exact Same-Doc Dedup"]
  S2 --> GATE["Human Legal Review + source_page Gate (src/integrity.py)"]
  GATE --> S3["B3: C3 Legal Article Hybrid (<=480 tok) + Breadcrumb"]
  S3 --> S4["B4: MiniLM-L12-v2 (int8) + BM25Okapi"]
  S4 --> S5["B5: SQLite WAL RBAC Pre-Filter + NumPy int8 Index"]
  Q["Truy vấn + user_role"] --> S5
  S5 --> S6["B6: R4 Weighted Hybrid (0.55 BM25 + 0.45 Dense + Locator Boost)"]
  S6 --> S7["B7: RR1 Legal Feature Reranker + Abstention Gate + Parent Expand"]
  S7 --> S8["B8: Gemini Flash JSON v4 / Extractive Strict-Contract Fallback"]
  S8 --> S10["B10: Streamlit / FastAPI + Feedback SQLite -> Vòng lặp Audit"]
```

#### Tài liệu Hướng dẫn Chạy Thực tế (Runbook)
```powershell
# 1. Kích hoạt/kiểm tra môi trường & chạy kiểm tra toàn vẹn (fail-closed)
.venv\Scripts\python.exe scripts/healthcheck.py --json
.venv\Scripts\python.exe scripts/production_readiness.py
.venv\Scripts\python.exe -m pytest -q

# 2. Tái lập toàn bộ chuỗi Benchmark Bước 1 -> Bước 9
.venv\Scripts\python.exe scripts/benchmarks/step1_ingestion.py
.venv\Scripts\python.exe scripts/benchmarks/step2_normalization.py
.venv\Scripts\python.exe scripts/benchmarks/step3_chunking.py
.venv\Scripts\python.exe scripts/benchmarks/step4_embedding.py
.venv\Scripts\python.exe scripts/benchmarks/step5_vectordb_rbac.py
.venv\Scripts\python.exe scripts/benchmarks/step6_7_retrieval_rerank.py
.venv\Scripts\python.exe scripts/benchmarks/step8_9_llm_e2e.py

# 3. Sau khi hoàn tất đối chiếu source_page cho canonical corpus (DATA-005):
.venv\Scripts\python.exe scripts/build_corpus_snapshot.py --snapshot-id corpus_2026-12-11_verified_v1
.venv\Scripts\python.exe scripts/build_retrieval_artifacts.py --snapshot-id corpus_2026-12-11_verified_v1

# 4. Khởi chạy giao diện người dùng Streamlit (ưu tiên cache trên ổ D:)
$env:HF_HOME="D:\RAG\.tmp\hf-cache"
.venv\Scripts\python.exe -m streamlit run app.py
```


---

# PHẦN II — KHẢO SÁT THỰC NGHIỆM BÀI BÁO KHOA HỌC (RAP-RAG COMPARISON & ABLATION)

## Bước 1 (Paper) — Thống kê `Datasat_in_my_RAG`, Codebase `My_RAG_Method` & Biến số Môi trường (`VERIFIED`, 2026-12-11)

- **Script kiểm toán:** `scripts/benchmarks/paper_step1_dataset_audit.py`
- **Artifact JSON:** `results/benchmarks/paper_step1_audit.json`
- **Phát hiện đường dẫn:** Thư mục `./dataset_in_my_RAG` không tồn tại (`False`); thư mục thực tế trong kho là **`./Datasat_in_my_RAG`** (chữ `a` trong `Datasat`).

### 1. Bảng thống kê bộ dữ liệu `Datasat_in_my_RAG` (`VERIFIED`)

| Tập con (`Split`) | Tổng câu hỏi | Single-hop (1 điều khoản) | Multi-hop (≥2 điều khoản) | Multi-Article / Cross-Doc | Out-of-Scope (`NONE`) | Phân bổ loại (`C1 / C2 / C3 / C4`) | Độ dài TB (`tokens`, min–max) |
|---|---:|---:|---:|---:|---:|---|---:|
| **`dev`** (`ReguLens_dev_questions.txt`) | 30 | 25 | 2 | 1 / 0 | 3 | `10 / 12 / 5 / 3` | 24.3 (14–38) |
| **`test`** (`ReguLens_test_questions.txt`) | 90 | 57 | 24 | 17 / 9 | 9 | `30 / 36 / 15 / 9` | 28.7 (12–44) |
| **Tổng (`ReguLens_all_120_questions.txt`)** | **120** | **82** | **26** | **18 / 9** | **12** | **`40 / 48 / 20 / 12`** | **27.6 (12–44)** |

**Thống kê nguồn tài liệu & độ phủ nhãn (`VERIFIED`):**
- **Chất lượng tập câu hỏi:** `dev + test == all_120` khớp 100%, **0** trùng lặp chính xác giữa `dev` và `test`, **0** trùng lặp chính xác trong 120 câu. Có **5 cặp gần trùng khung câu** (`Jaccard ≥ 0.70`, đều nằm trong `test C1`, hỏi các Khoản khác nhau của cùng Điều 25/107/108 — không phải lỗi nhãn).
- **Trạng thái file nhãn (`ReguLens_expected_evidence.txt`):** Đã đủ 120 câu kèm `Gold candidate` (mã Điều/Khoản/Điểm) và `Expected` (gợi ý rubric), **nhưng chưa ở dạng `golden_qa.json` có chuỗi câu trả lời chuẩn ngắn cho EM/F1** và đang mang nhãn dự thảo (`NHÃN KỲ VỌNG DỰ THẢO`).
- **Độ phủ Corpus so với 15 Điều luật mục tiêu (108 câu in-scope):**
  - `data/legal_corpus.jsonl` (7 bản ghi canonical, 6 bản ghi truy xuất được: `BLLD: 25, 107, 113`; `ND145: 60, 61, 66`, trung bình **306.1 tokens/bản ghi**): chỉ phủ trọn vẹn **63/108** câu in-scope; **thiếu 9 Điều** (`BLLD: 24, 26, 27, 105, 108, 114` và `ND145: 59, 62, 65`).
  - Kho ứng viên `data/review/legal_clause_candidates*.jsonl` (**41 văn bản**, **16,774 chunks**, TB **78.9 tokens**, trung vị **51.0 tokens**): phủ **15/15 Điều mục tiêu (0 thiếu)**, nhưng là dữ liệu candidate/OCR draft (`needs_human_verification`) — nếu dùng cho thực nghiệm bài báo phải ghi rõ ranh giới `DRAFT_CANDIDATE_BENCHMARK` theo `AGENTS.md`.

### 2. Entry-Points & Thành phần cốt lõi của `My_RAG_Method` (`ReguLens VN`)

| Tầng | Module / Entry-Point (`VERIFIED`) | Vai trò & Thành phần phục vụ Ablation |
|---|---|---|
| **Ingestion & Eligibility Gate** | `src/legal_corpus.py` (`load_legal_corpus`, `is_legal_scope_query`, `filter_results_for_query`), `src/integrity.py` (`require_eligible_corpus`) | Lọc hợp lệ & cổng phạm vi pháp lý (`Scope Gate`) |
| **Hybrid Retrieval & Expansion** | `src/retrieval.py` (`Retriever.bm25`, `.dense`, `.hybrid`, `.expand_context`) + `R4_Weighted_Hybrid_Plus_LocatorBoost` | Kết hợp BM25 + Dense + thưởng neo `Điều`/`Khoản` + mở rộng ngữ cảnh `parent/related` |
| **Reranking & Abstention** | `RR1_LegalFeature_Plus_AbstainGate` (Bước 7) | Lọc nhiễu và từ chối câu hỏi ngoài miền (`C4`) |
| **Grounded Synthesis & Contract** | `src/analysis.py` (`generate_review`, `retrieval_only_review`), `src/review_contract.py` (`validate_report`, `map_claims_to_evidence`), `src/providers/` (`GroqProvider`, `KaggleProvider`) | JSON schema `legal-review-json-v4-vi`, ép trích dẫn nguyên văn và từ chối khi thiếu bằng chứng |
| **UI Entry-Point** | `app.py` (Streamlit) | Giao diện kiểm thử và luồng review |

### 3. Xác nhận Biến số Môi trường & Tính khả dụng Baseline (`VERIFIED`)

| Thành phần | Trạng thái hiện tại trong `d:\RAG` | Ghi chú cho Strict Parity (Bước 2) |
|---|---|---|
| **LLM API #1 (Groq)** | `GROQ_API_KEY`: **SET**, `GROQ_MODEL = openai/gpt-oss-20b`, `LLM_PROVIDER = groq` | Hỗ trợ sẵn `temperature=0` qua `GroqProvider` (OpenAI-compatible); có thể dùng thêm model nhỏ 1B–8B trên Groq API nếu tài khoản hỗ trợ |
| **LLM API #2 (Kaggle/Proxy)** | `MODEL_PROXY_API_KEY`: **SET**, `LLM_DEFAULT = google/gemini-3.1-flash-lite-preview` | Khả dụng làm backbone thứ 2 nếu proxy còn hạn |
| **OpenAI (`gpt-4o-mini`)** | `OPENAI_API_KEY`: **NOT SET** | Không chạy trực tiếp được nếu chưa cấu hình khóa |
| **Local SLM (1.5B–3B)** | `ollama=False`, `llama_cpp=False`, RAM `4.20 GB`, `CUDA=False` | **`BLOCKED_BY_HARDWARE`** trên máy hiện tại |
| **Embedding Model** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d, cached cục bộ) | Sẵn sàng dùng chung cho mọi baseline (`Strict Parity`) |
| **Thư viện Baseline** | `networkx=True`, `rank_bm25=True`, `sentence_transformers=True`; `lightrag/minirag/graphrag=False` | Tái dựng chuẩn xác `NaiveRAG`, `LightRAG (Reproduced)`, `MiniRAG (Reproduced)`, `RAP-RAG (Reproduced)` bằng `networkx` + cùng Embedding/LLM |
