# Changelog

All notable changes to **ReguLens VN** are documented in this file.

## [0.2.0] — 2026-12-20

### Added
- **Modern Python Toolchain (`uv`, `basedpyright`, `ruff`, `pytest`):** Added `pyproject.toml` and `uv.lock` pinning PyTorch to CPU-only wheels (`torch==2.16.0+cpu`), separating runtime, optional `[ocr]` / `[sft]`, and `dev` dependency groups.
- **Audited v2 Experimental Pipeline (`experiments/audited_v2/`):**
  - Forensic audit (`forensic_audit_report.json`) diagnosing 7 defects in legacy Tables 3 & 4 (cross-method `_q_cache` bias, API failures masked as abstentions, false refusals marked faithful, rank-4/5 context truncation, Vietnamese keyword gate blocking English retrieval, 3/81 false OOS abstentions, and 1 LiHuaWorld duplicate).
  - Unit-tested strict metrics engine (`experiments/audited_v2/metrics.py`, `tests/test_audited_metrics.py`).
  - Standardized 10-method domain benchmark + 8-variant Ablation/Oracle study on `ReguLens-VN` `Test-90`, plus redesigned 4-dataset cross-domain evaluation separating `My_RAG (Original, Domain-Gated)` from `My_RAG (Original, w/o VN Scope Gate)` (`79.83%` Macro R@5, `46.88%` Macro E2E Acc).
- **Adaptive Compliance Engine & 15+6 Verification Suite:** Added `src/adaptive_rag.py`, `src/providers/llm_router.py`, 15 primary (`FAST`/`BALANCED`/`DEEP`) + 6 holdout tests (`tests/test_15_suite_adaptive.py`), Streamlit `AppTest` verification, and `TEST_REPORT.md`.
- **Open-Source Publication Standardization:** Added MIT `LICENSE`, GitHub Actions CI (`.github/workflows/ci.yml`), issue/PR templates, `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`, bilingual `README.md` / `README.vi.md`, architecture/methodology/dataset/experiment docs, and mandatory bilingual `FILE_REGISTRY.md` / `FILE_REGISTRY.vi.md`.

### Fixed
- Resolved all 55 `basedpyright` static type errors (`0 errors, 0 warnings, 0 notes`), including duplicate `_generate_with_kaggle` declaration in `src/analysis.py` and `transformers` v5 `TrainingArguments` compatibility.
- Resolved all 246 `ruff` linting violations (`All checks passed!`) across 154 Python files.
- Fixed statutory graph expansion seed budget (`seeds = scored[:2]`) in `src/adaptive_rag.py` for reliable probation clause coverage (`BLLD:24–27`) under both `MiniLM-L12-v2` and `numpy-tfidf-svd-192`.
- Removed redundant `pytest.ini` in favor of centralized `[tool.pytest.ini_options]` in `pyproject.toml`.

## [0.1.0] — 2026-12-06 — 2026-12-11

### Added
- Fail-closed corpus/index integrity gates (`src/integrity.py`), corpus recovery backup, and persistent repository memory (`docs/memory/`).
- 10-step data-driven RAG engineering benchmark (`BENCH-001`, `RAG_BENCHMARK_DECISIONS.md`).
- Initial `ReguLens-VN-120` (`Dev-30` / `Test-90`) benchmark and 4-dataset bidirectional baseline comparisons (`PAPER_BENCHMARK_REPORT.md`, `REGULENS_MASTER_REPORT.md`).
