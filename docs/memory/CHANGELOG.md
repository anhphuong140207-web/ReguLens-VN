# Memory changelog

## 2026-12-06 — MEM-001

Created the persistent repository memory system, root instructions, task registry, architecture/data/research/environment records, session handoff, and standard-library consistency/status tools. Recorded the verified candidate contamination and manifest/index inconsistencies without mutating corpus or generated artifacts.

## 2026-12-06 — DATA-001/DATA-002/INDEX-001

Created checksum-backed recovery backup, isolated 5,713 candidate rows, retained 7 canonical rows, reconciled 41 source/queue manifest entries, added fail-closed corpus/index/application gates, published `corpus_2026-12-06_core_recovered_v5` BM25 artifacts with 6 chunks, and added 8 integrity regression tests. Production readiness remains blocked by human legal review and coverage.

## 2026-12-06 — DATA-003/DATA-004

Added conservative nested encoding audit, source/PDF hash inventory, 32-draft OCR inventory, read-only provenance reconciliation, machine-readable quality report, and explicit OCR-versus-review queue states. Verified 41 readable PDFs, 32 mapped OCR drafts, 12,165 candidate rows missing source URLs, and 0 conservative mojibake matches. No candidate approval or production index activation occurred.

## 2026-12-11 — BENCH-001

Executed a 10-step data-driven technical RAG benchmark suite (`scripts/benchmarks/`, `results/benchmarks/`, `RAG_BENCHMARK_DECISIONS.md`) on the local 4.20 GB RAM / 4-thread CPU environment using locally cached models in `.venv` (`pymupdf`, `easyocr`, `rapidocr_onnxruntime`, `paraphrase-multilingual-MiniLM-L12-v2`). Verified `65 passed, 6 skipped` in pytest and preserved all fail-closed production corpus/index integrity gates (`DATA-005` remains active).

## 2026-12-11 — Paper Benchmark & Gate 1 Audit (`Datasat_in_my_RAG`)

Completed Gate 1 read-only audit (`experiments/gate1_audit.py`, `experiments/dataset/*`, `experiments/configs/experiment_config.yaml`) and user-authorized strict-parity autonomous experiment (`run_experiments.py`, `experiment_raw_logs.json`, `FINAL_REPORT_RESULTS.md`, `experiments/reports/paper_tables.tex`, `experiments/results/*.csv`) comparing `NaiveRAG`, `Hybrid + Rerank Baseline`, `My_RAG_Method`, `My_RAG + Adaptive Planner (RAP-RAG Inspired)`, and 3 ablations on `Test-90` retrieval + `Test-Sub16` live Groq (`openai/gpt-oss-20b`) with blind cross-family judge (`qwen/qwen3.8-27b`). Preserved v1 truncated-context failure (`experiments/results/run_v1_truncated_190char.json`) and kept production gates fail-closed.


## 2026-12-11 — Bidirectional Cross-Domain Benchmark (4 Datasets: SOTA × ReguLens-VN)

Downloaded verified external SOTA datasets (`LiHuaWorld`, `MultiHop-RAG`, `2WikiMultiHopQA`) to `D:\RAG\experiments\external_datasets\`, transparently logged `Hybrid-SQuAD` exact RAP-RAG split and uninstalled official SOTA packages as `BLOCKED`, and executed strict-parity 4-dataset bidirectional benchmarking (`experiments/run_bidirectional_benchmark.py`, `qwen/qwen3.8-27b`, `Valid=100%`, `172` Groq calls, `Peak RSS <= 517.3 MB`). Generated 3 publication charts (`experiments/reports/figures/*.png`), error taxonomy (`experiments/results/bidirectional_error_analysis.csv`), updated `PAPER_BENCHMARK_REPORT.md`, `paper_tables.tex`, `FINAL_REPORT_RESULTS.md`, and `REGULENS_MASTER_REPORT.md`. Production corpus/index gates (`DATA-005`) remain fail-closed and untouched.


## 2026-12-20 — Adaptive RAG 15-Test Suite (FAST/BALANCED/DEEP) + Holdout + UI Verification

Integrated `src/providers/llm_router.py` (Groq/Kaggle/Gemini multi-provider router with retry, backoff, and documented fallback), `src/adaptive_rag.py` (precision Scope Gate, structural Query Decomposition for DEEP multi-query docs, Weighted Hybrid + Statutory Chapter Graph, Closed-World Clause Audit prompt, strict citation verifier, and pure-NumPy TF-IDF+SVD-192 low-RAM dense fallback), and `adaptive` mode in `app.py`. Copied 15 UTF-8 test files from Downloads into `tests/{fast,balanced,deep}/`, created 6 paraphrased holdout tests (`tests/holdout/`), `ground_truth.json`, and `tests/test_15_suite_adaptive.py`. Achieved `15/15` primary PASS (`5/5` runs each: `6/6 FAST`, `6/6 BALANCED`, `3/3 DEEP = 12/12 sub-queries`), `6/6` holdout PASS, `100%` Routing/Compliance/Citation/Recall@5, `0%` Hallucination, `Peak RSS = 195.3 MB`, `86 passed, 6 skipped` in pytest, and verified `app.py` via `streamlit.testing.v1.AppTest`. Exported `test_results.csv`, `benchmark_results.csv`, `evidence/`, and `TEST_REPORT.md`. Production corpus/index gates (`DATA-005`) remain fail-closed.


## 2026-12-20 — Open-Source Repository Standardization & Publication Readiness (`ReguLens-VN`)

Standardized the entire repository for public open-source release under `https://github.com/anhphuong140207-web/ReguLens-VN` (backup branch `backup/pre-standardization-2026-12-20`, remote `regulens` configured). Added MIT `LICENSE` (+ Art. 15 VN IP Law statutory notice), `.github/workflows/ci.yml`, issue/PR templates, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, `CITATION.cff`, bilingual `README.md`/`README.vi.md`, upgraded `AGENTS.md`, bilingual `docs/{architecture,methodology,datasets,experiments,file_registry}/` (5 Mermaid diagrams + 421-file bilingual registry), directory READMEs, `tests/test_dataset_and_resource_validation.py`, and `PROJECT_STANDARDIZATION_REPORT.md`. Removed redundant `pytest.ini`. Verified `uv sync`, `ruff check/format` (`0` errors), `basedpyright` (`0` errors), `pytest -q` (`97 passed, 6 skipped`), `memory_check.py` (`0` errors), and security audit (`0/424` secret hits, `0` files > 25 MB). Organized history into 4 logical commits ready to push once the empty `ReguLens-VN` GitHub repo is created. Production corpus/index gates (`DATA-005`) remain fail-closed.


## 2026-12-20 — Toolchain Integration (`uv`, `basedpyright`, `ruff`) & GitHub Push Hygiene

Migrated dependency management to `uv 0.13.15` (`pyproject.toml`, `uv.lock`) with explicit CPU-only PyTorch index (`torch 2.16.0+cpu`, `cuda=False`), optional `[ocr]`/`[sft]` extras, and `[dependency-groups] dev` (`basedpyright 1.40.2` reused from `D:\Development\uv\cache`, `ruff 0.17.8`, `pytest 9.2.0`). Fixed all `55` `basedpyright` errors (`0 errors, 0 warnings, 0 notes`) including duplicate `_generate_with_kaggle` declaration, `Optional`/`None` guards, `RetrievalResult` typing, `transformers` v5 `TrainingArguments`, and `monkeypatch.setattr` test mocks. Fixed all `246` `ruff` violations (`All checks passed!`, `154 files` formatted cleanly) and a real `B06` MiniLM graph-expansion edge case in `src/adaptive_rag.py`. Normalized `.gitignore` and `.vscode/settings.json` for safe GitHub push (`0` secret hits across 408 files), verified the exact 7-step command sequence (`92 passed, 6 skipped`), and wrote `TOOLCHAIN_SETUP_REPORT.md`. Production corpus/index gates (`DATA-005`) remain fail-closed.


## 2026-12-20 — Independent Forensic Audit & Audited v2 Benchmark Pipeline (`experiments/audited_v2/`)

Audited Tables 3 & 4 raw logs and identified 7 concrete methodological/code defects (cross-method `_q_cache` latency contamination, 10 `HTTP_429` API failures disguised as abstentions via `is_abstention("")=True`, false refusals counted as `100%` faithful, rank-4/5 context truncation, Vietnamese keyword gate blocking 100% of English queries for `My_RAG Original`, 3/81 false OOS abstentions on `Test-90`, and 1 duplicate question in `LiHuaWorld`). Built unit-tested strict metrics engine (`experiments/audited_v2/metrics.py`, `tests/test_audited_metrics.py`: `6 passed`), Dev-30-only improved 4-action Adaptive Planner (`experiments/audited_v2/engine.py`), and reran 10 standardized methods + 8 ablation/oracle variants + 4-dataset cross-domain benchmarks (`experiments/audited_v2/run_full_audited_benchmark.py` + `rejudge_domain_e2e.py`, `0%` API errors, `8/8` verified blind judge JSON parsing). Isolated `My_RAG (Original, w/o VN Scope Gate)` achieving `#1` 4-dataset Macro `R@5 = 79.83%` (`3-EN = 74.34%`) and `50.0%` on `2WikiMultiHopQA` E2E, while documenting that heuristic lexical-overlap reranking actually degrades `Test-90` R@5 (`98.8% -> 96.3%`). Exported `AUDITED_BENCHMARK_REPORT.md`, `audited_paper_tables.tex`, and 4 CSVs; preserved all historical logs and fail-closed production gates (`DATA-005`).
