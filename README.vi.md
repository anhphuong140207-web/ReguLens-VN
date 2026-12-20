# ReguLens VN

**Hệ thống Adaptive GraphRAG Tra cứu & Rà soát Pháp luật Lao động Việt Nam có Kiểm chứng Bằng chứng (CPU-Only, ~4.2 GB RAM)**

[![CI](https://github.com/anhphuong140207-web/ReguLens-VN/actions/workflows/ci.yml/badge.svg)](https://github.com/anhphuong140207-web/ReguLens-VN/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![uv](https://img.shields.io/badge/managed%20by-uv-purple.svg)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Video Demo](https://img.shields.io/badge/Demo-Video%20S%E1%BA%A3n%20Ph%E1%BA%A9m-red.svg?logo=googledrive)](https://drive.google.com/drive/folders/1OH0qJCIweYmdkgSzpDz5Npu1RCyHjn7K?usp=drive_link)

> **Ngôn ngữ:** [English (README.md)](README.md) | **Tiếng Việt**
>
> **Video Demo Sản Phẩm:** [Xem Video Demo ReguLens VN (Google Drive)](https://drive.google.com/drive/folders/1OH0qJCIweYmdkgSzpDz5Npu1RCyHjn7K?usp=drive_link)
>
> **Lưu ý nghiên cứu & pháp lý:** ReguLens VN là hệ thống nghiên cứu mã nguồn mở hỗ trợ tra cứu/rà soát dựa trên bằng chứng, **không phải** tư vấn pháp lý chính thức và không thay thế việc kiểm tra văn bản quy phạm pháp luật gốc.

---

## 1. Động lực Nghiên cứu & Đóng góp Cốt lõi

Bài toán rà soát tuân thủ pháp luật lao động Việt Nam đòi hỏi trích dẫn chính xác đến từng Điều/Khoản (*Bộ luật Lao động 2019*, *Nghị định 145/2020/NĐ-CP*), từ chối nghiêm ngặt khi câu hỏi ngoài phạm vi hoặc thiếu căn cứ, và tổng hợp đa điều khoản — trong điều kiện phần cứng **CPU-only (~4.2 GB RAM)** nơi các pipeline GraphRAG trích xuất đồ thị bằng LLM toàn phần dễ tràn RAM hoặc vượt hạn mức API miễn phí.

**Các đóng góp nghiên cứu chính:**
1. **Bộ lập kế hoạch Độ phức tạp Thích ứng 4 hành động (`src/adaptive_rag.py`, `experiments/audited_v2/engine.py`):** Tự động định tuyến truy vấn sang `early_abstain` (`~0.01–0.04 ms`, `0` token LLM), `fast_single_hop_locator` (`~2.5 ms` cold BM25+Locator), `balanced_hybrid`, hoặc `deep_multi_hop` (phân rã truy vấn xác định + truy xuất đa bằng chứng + mở rộng đồ thị dẫn chiếu chéo).
2. **Đồ thị Dẫn chiếu Chéo Pháp luật VN & Fallback Dense RAM thấp:** Liên kết cụm điều khoản Bộ luật (`BLLĐ:24–27`, `105–108`, `113–114`) với Nghị định hướng dẫn (`NĐ145:55–67`), đồng thời tự động chuyển từ `MiniLM-L12-v2` sang `TF-IDF+SVD-192` thuần NumPy (`Peak RSS = 195.3 MB`) khi RAM trống `< 700 MB`.
3. **Quản trị Corpus Fail-Closed (`src/integrity.py`):** Bảo vệ PDF gốc bất biến, tách biệt trạng thái duyệt (`review_state`) và hiệu lực pháp lý (`validity_status`), kiểm tra bắt buộc `source_url` HTTPS, mã băm SHA-256, chuẩn UTF-8 NFC và truy vết số trang `source_page` (`DATA-005`).
4. **Khung Đánh giá Kiểm toán Pháp y (`experiments/audited_v2/`):** Engine metric đã unit-test (`tests/test_audited_metrics.py`) tách biệt độ trễ Cold/Warm-Cache, không coi lỗi API là abstention, không coi từ chối sai là faithful, và chấm chéo họ ẩn danh (`100%` JSON hợp lệ).

---

## 2. Kiến trúc Hệ thống

```mermaid
flowchart TD
    User["Tài liệu Chính sách / Câu hỏi Pháp lý"] --> Scope["Tầng 0: Cổng Phạm vi ưu tiên Ý định<br/>(classify_legal_scope)"]
    Scope -->|"Ngoài phạm vi"| Fast["FAST: early_abstain<br/>(~0.02 ms, 0 lượt gọi LLM)"]
    Scope -->|"Trong phạm vi"| Decomp["Phân rã Truy vấn<br/>(Đơn truy vấn vs. DEEP đa truy vấn)"]
    Decomp --> Planner["Adaptive Complexity Planner"]
    Planner -->|"Có số Điều tường minh"| FastLoc["fast_single_hop_locator<br/>(BM25 + Locator, ~2.5 ms cold)"]
    Planner -->|"Đơn bước ngữ nghĩa"| Bal["balanced_hybrid<br/>(0.55 BM25 + 0.45 Dense)"]
    Planner -->|"Đa bước / Liên văn bản"| Deep["deep_multi_hop<br/>(Truy vấn con + Đồ thị Pháp lý)"]
    FastLoc --> Pack["Đóng gói Ngữ cảnh đồng đều"]
    Bal --> Pack
    Deep --> Pack
    Pack --> Router["Bộ định tuyến LLM đa nhà cung cấp<br/>(Groq -> Kaggle -> Gemini, T=0)"]
    Router --> Verify["Hậu kiểm Trích dẫn & Gắn source_url xác minh"]
    Verify --> Out["Báo cáo Tuân thủ 7 Phần chuẩn hóa"]
```

Xem đầy đủ 5 sơ đồ Mermaid tại [docs/architecture/ARCHITECTURE.vi.md](docs/architecture/ARCHITECTURE.vi.md).

---

## 3. Cài đặt & Chạy nhanh

```powershell
git clone https://github.com/anhphuong140207-web/ReguLens-VN.git
cd ReguLens-VN

# Đồng bộ môi trường CPU-only (tự ghim torch+cpu, cài sẵn basedpyright, ruff, pytest)
uv sync --python 3.11

# Tạo tệp cấu hình cục bộ từ mẫu (KHÔNG commit .env)
Copy-Item .env.example .env
```

Mở giao diện Streamlit cục bộ:
```powershell
uv run streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```
Truy cập `http://127.0.0.1:8501` và bật **Research Benchmark Corpus (250 điều khoản, non-production)** ở thanh bên trái để kiểm thử (corpus sản xuất giữ nguyên cơ chế khóa fail-closed `DATA-005`).

---

## 4. Kiểm định Chất lượng & Tái lập Thực nghiệm

```powershell
uv sync
uv run ruff check .
uv run ruff format --check .
$env:NODE_OPTIONS="--max-old-space-size=1700"; uv run basedpyright
$env:REGULENS_LIVE_LLM="0"; uv run pytest -q
uv run python scripts/memory_check.py
```

Tái lập benchmark Audited v2:
```powershell
uv run python experiments/audited_v2/audit_existing_experiments.py
uv run python experiments/audited_v2/run_full_audited_benchmark.py
uv run python experiments/audited_v2/generate_audited_reports.py
```

---

## 5. Kết quả Thực nghiệm Đã Xác minh

> **Ghi chú minh bạch:** Các gói chính thức `graphrag`/`lightrag`/`minirag`/`raprag` chưa cài (`NOT_INSTALLED`); các bản dựng cục bộ bằng NetworkX đều ghi rõ hậu tố **`(Inspired)`** và không tuyên bố vượt SOTA chính thức.

- **Miền pháp lý `ReguLens-VN` (`Test-90` Retrieval + `openai/gpt-oss-20b` E2E):** `My_RAG + Adaptive` dẫn đầu toàn bộ 10 phương pháp về truy xuất (`R@5 = 96.3%`, `R@10 = 98.8%`, `MRR@5 = 87.2%`, `FullCov@5 = 95.1%`, `MH R@5 = 95.8%`, `0/81` từ chối nhầm) và đồng hạng #1 về E2E (`62.5%`, `100%` SH, ảo giác thấp nhất `12.5%`).
- **Tổng quát hóa Đa miền (4 bộ dữ liệu, `479` câu):** Khi tách cổng từ khóa tiếng Việt, lõi nguyên bản **`My_RAG (Original, w/o VN Scope Gate)`** đứng **#1 toàn bảng** (`Macro R@5 = 79.83%`, `3-EN = 74.34%`, `Macro E2E = 46.88%`, `2WikiMultiHopQA E2E = 50.0%`).
- **Phát hiện Ablation (`Test-90`):** `My_RAG + Adaptive Planner` (không Decomposition) giảm độ trễ cold-cache **`-33.8%`** (`47.2 ms → 31.3 ms`); tắt heuristic lexical-overlap reranker (`Adaptive w/o Reranking`) thực tế tăng `R@5` từ `96.3% → 98.8%` và `R@10 → 100.0%`.
- **Bộ kiểm thử tuân thủ 15+6 (`TEST_REPORT.md`):** **`15/15` test chính PASS** (5 lần chạy/test, `12/12` sub-query DEEP) + **`6/6` Holdout PASS**, `0.0%` Hallucination, **`Peak RSS = 195.3 MB`**.

---

## 6. Mục lục Tài liệu Song ngữ
- [Kiến trúc & Sơ đồ Mermaid (VI)](docs/architecture/ARCHITECTURE.vi.md) | [(EN)](docs/architecture/ARCHITECTURE.md)
- [Phương pháp luận (VI)](docs/methodology/METHODOLOGY.vi.md) | [(EN)](docs/methodology/METHODOLOGY.md)
- [Thẻ Dữ liệu & Tải tập ngoài (VI)](docs/datasets/DATASET_CARD.vi.md) | [(EN)](docs/datasets/DATASET_CARD.md)
- [Tổng hợp Thực nghiệm & Kết luận (VI)](docs/experiments/EXPERIMENTS_SUMMARY.vi.md) | [(EN)](docs/experiments/EXPERIMENTS_SUMMARY.md)
- [Danh mục Tệp đầy đủ (VI)](docs/file_registry/FILE_REGISTRY.vi.md) | [(EN)](docs/file_registry/FILE_REGISTRY.md)
- [Báo cáo Toolchain](TOOLCHAIN_SETUP_REPORT.md) | [Báo cáo Chuẩn hóa](PROJECT_STANDARDIZATION_REPORT.md) | [Báo cáo 15+6 Test](TEST_REPORT.md)

---

## 7. Bản quyền & Trích dẫn

Mã nguồn phát hành theo **[Giấy phép MIT](LICENSE)** (văn bản quy phạm pháp luật Việt Nam không thuộc đối tượng bảo hộ quyền tác giả theo Điều 15 Luật Sở hữu trí tuệ). Xem thông tin trích dẫn chuẩn tại [CITATION.cff](CITATION.cff).
