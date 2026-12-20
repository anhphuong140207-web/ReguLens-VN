# `experiments/` — Benchmarks, Baselines & Audited v2 Suite (EN / VI)

## English
Contains all reproducible research benchmark pipelines, local `(Inspired)` GraphRAG baselines, raw experiment logs, LaTeX tables, and publication charts:
- **`audited_v2/` (Authoritative Verified Suite):** Independent forensic audit (`forensic_audit_report.json`), unit-tested strict metrics engine (`metrics.py`), standardized 10-method + 8-ablation/oracle engine (`engine.py`), master runner (`run_full_audited_benchmark.py`), blind judge verifier (`rejudge_domain_e2e.py`), `AUDITED_BENCHMARK_REPORT.md`, `audited_paper_tables.tex`, and 4 CSV tables.
- **`reports/`:** Historical bidirectional report (`PAPER_BENCHMARK_REPORT.md`), `paper_tables.tex`, and publication charts (`figures/*.png`).
- **`results/`:** Historical raw logs (`bidirectional_raw_logs.json`, `run_v1_truncated_190char.json`) preserved read-only for full audit traceability.
- **`external_datasets/` (gitignored):** Local workspace for upstream third-party English datasets (`LiHuaWorld`, `MultiHop-RAG`, `2WikiMultiHopQA`).

## Tiếng Việt
Chứa toàn bộ đường ống thực nghiệm tái lập, các baseline đồ thị `(Inspired)` cục bộ, raw logs, bảng LaTeX và biểu đồ:
- **`audited_v2/` (Bộ kiểm toán chuẩn mới nhất):** Báo cáo kiểm toán pháp y (`forensic_audit_report.json`), engine metric có unit-test (`metrics.py`), engine 10 phương pháp + 8 biến thể ablation/oracle (`engine.py`), báo cáo `AUDITED_BENCHMARK_REPORT.md`, bảng LaTeX `audited_paper_tables.tex` và 4 tệp CSV.
- **`reports/` & `results/`:** Lưu báo cáo đối chứng trước đó, biểu đồ (`figures/*.png`) và toàn bộ raw logs cũ ở chế độ chỉ đọc để đối chiếu khoa học.
