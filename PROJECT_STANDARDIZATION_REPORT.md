# ReguLens VN — Project Standardization & Publication Acceptance Report

> **Date:** 2026-12-20 | **Branch:** `data` | **Backup Branch:** `backup/pre-standardization-2026-12-20` (at `a6f34dd`)
> **Target GitHub Repository:** `https://github.com/anhphuong140207-web/ReguLens-VN` (configured as remote `regulens`)
> **License:** MIT License + Vietnamese statutory public-domain notice (Article 15, Vietnamese Law on Intellectual Property)

---

## 1. Original vs. Standardized Repository Structure

### Before Standardization (`a6f34dd`)
- Dependency management split across `requirements.txt`, `requirements-optional.txt`, `requirements-sft.txt` without lockfile, without `pyproject.toml`, without `ruff` or `basedpyright`.
- Redundant `pytest.ini` conflicting with centralized configuration; no `LICENSE`, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, `CITATION.cff`, or `.github/` CI workflows & issue/PR templates.
- Vietnamese-only `README.md`; no structured `docs/{architecture,methodology,datasets,experiments,file_registry}/` bilingual documentation or Mermaid diagrams.
- Large generated intermediate audit dumps (`data/reports/*.jsonl`, `data/review/*_queue.jsonl`), `models/`, `experiments/external_datasets/`, and `.ruff_cache/` were unignored.
- Legacy benchmark tables (`Tables 3 & 4`) suffered from cross-method query-cache latency bias, API failures masked as abstentions, false refusals marked faithful, and Vietnamese keyword gating masking `My_RAG (Original)` retrieval on English datasets.

### After Standardization (`HEAD`, ready for public release)
```text
ReguLens-VN/
├── .github/
│   ├── workflows/ci.yml               # Automated uv + ruff + basedpyright + pytest + memory_check CI
│   ├── ISSUE_TEMPLATE/                # Bug report & Research question templates
│   └── PULL_REQUEST_TEMPLATE.md       # Mandatory quality & scientific-integrity checklist
├── app.py                             # Typed Streamlit UI & request orchestrator
├── src/                               # Reusable core library (adaptive_rag, retrieval, integrity, legal_corpus, analysis, providers/)
├── experiments/
│   ├── audited_v2/                    # Authoritative audited 10-method, 8-ablation/oracle & 4-dataset suite
│   ├── reports/                       # Reports, LaTeX tables & figures
│   └── results/                       # Preserved historical raw logs (read-only audit trail)
├── Datasat_in_my_RAG/                 # ReguLens-VN-120 golden QA (Dev-30 / Test-90, zero leakage) + README
├── data/                              # Fail-closed production corpus (DATA-005), source registry, isolated review queue
├── results/benchmarks/                # 10-step benchmark (BENCH-001) & 250-chunk research corpus + README
├── evidence/                          # 15+6 compliance verification logs & UI verification + README
├── eval/                              # Standalone retrieval CLI evaluators + README
├── scripts/                           # Operational, audit, benchmark, memory & file-registry CLI scripts
├── tests/                             # 97 passing automated tests (+ 6 skipped DATA-005 production gates)
├── docs/
│   ├── architecture/                  # Bilingual ARCHITECTURE.md / .vi.md + 5 Mermaid diagrams
│   ├── methodology/                   # Bilingual METHODOLOGY.md / .vi.md
│   ├── datasets/                      # Bilingual DATASET_CARD.md / .vi.md + external acquisition guide
│   ├── experiments/                   # Bilingual EXPERIMENTS_SUMMARY.md / .vi.md
│   ├── file_registry/                 # Bilingual FILE_REGISTRY.md / .vi.md (421 files, 9 fields each)
│   └── memory/                        # Persistent repository memory (`memory_check.py`: 0 errors)
├── pyproject.toml & uv.lock           # CPU-only uv dependency lock & Ruff/basedpyright/pytest config
├── README.md & README.vi.md           # Bilingual open-source READMEs
├── AGENTS.md                          # Repository, safety, dataset & experimental integrity governance
├── LICENSE, CITATION.cff, SECURITY.md, CONTRIBUTING.md, CHANGELOG.md, .env.example, .gitignore
└── TOOLCHAIN_SETUP_REPORT.md & PROJECT_STANDARDIZATION_REPORT.md
```

---

## 2. Summary of Key Changes & Rationale

- **Created:** `pyproject.toml`, `uv.lock`, `LICENSE`, `README.vi.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, `CITATION.cff`, `.github/workflows/ci.yml`, `.github/ISSUE_TEMPLATE/{bug_report,research_question}.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `src/adaptive_rag.py`, `src/providers/llm_router.py`, `experiments/audited_v2/*`, `tests/test_15_suite_adaptive.py`, `tests/test_audited_metrics.py`, `tests/test_dataset_and_resource_validation.py`, `scripts/generate_file_registry.py`, `docs/{architecture,methodology,datasets,experiments,file_registry}/*`, `TOOLCHAIN_SETUP_REPORT.md`, `PROJECT_STANDARDIZATION_REPORT.md`, and directory READMEs (`experiments/`, `results/`, `eval/`, `Datasat_in_my_RAG/`, `evidence/`).
- **Modified:** `README.md`, `AGENTS.md`, `.gitignore`, `.env.example`, `.vscode/settings.json`, `app.py`, `src/{analysis,adaptive_rag,legal_corpus,integrity,ingest,retrieval,gemini_runtime,document_parser,prepare,sft/*}.py`, `eval/run_legal.py`, `tests/*`, `scripts/*`, `kaggle_benchmarks_reference.md` (1 legacy cp1252 `0x97` byte normalized to UTF-8), and `docs/memory/{CURRENT_STATE,HANDOFF,CHANGELOG}.md`.
- **Removed:** Redundant `pytest.ini` (superseded by `[tool.pytest.ini_options]` in `pyproject.toml`, eliminating pytest's config-shadowing warning).
- **Preserved Untouched:** All original source PDFs, canonical production corpus gates (`src/integrity.py` fail-closed `DATA-005`), `Datasat_in_my_RAG/golden_qa.json`, historical raw logs (`experiment_raw_logs.json`, `experiments/results/bidirectional_raw_logs.json`), and complete git commit history (backup branch `backup/pre-standardization-2026-12-20`).

---

## 3. Dataset Quality — Before vs. After Standardization (`VERIFIED`)

| Dataset | Quality Check | Verified Status |
|---|---|---|
| `Datasat_in_my_RAG/golden_qa.json` (`ReguLens-VN-120`) | 120 Qs (`Dev-30` / `Test-90`), `0` duplicates, `0` dev/test overlap, `100%` Unicode NFC, `0` mojibake | `VERIFIED` (`test_dataset_and_resource_validation.py`) |
| `results/benchmarks/paper_regulens_corpus.jsonl` | 250 unique article chunks, `100%` Unicode NFC, `100%` gold coverage for all 120 QA items | `VERIFIED` |
| `tests/{fast,balanced,deep,holdout}/` & `ground_truth.json` | 15 primary + 6 holdout TXT files, `100%` present & Unicode NFC | `VERIFIED` |
| `LiHuaWorld` (external, non-redistributed) | 1 duplicate question detected and removed (`150 → 149` unique retrieval Qs) | `VERIFIED` (local only; excluded from Git) |
| `data/legal_corpus.jsonl` (Production Corpus) | 7 canonical rows pass URL/hash/UTF-8/dedup gates; `0/7` have verified `source_page` | **`BLOCKED` (`DATA-005`)** — fail-closed preserved |
| `Hybrid-SQuAD` (RAP-RAG exact split) | Upstream `semantic-systems/hysqa` lacks test answers & external KG | **`BLOCKED_DATASET_UNAVAILABLE`** |

---

## 4. Toolchain, Linting, Type-Checking & Test Results (`VERIFIED`)

Executed via `uv` (`Python 3.11.9`, `torch 2.16.0+cpu`, `NODE_OPTIONS="--max-old-space-size=1700"`, `REGULENS_LIVE_LLM="0"`):

| Gate | Command | Result |
|---|---|---|
| Dependency Sync | `uv sync` | `Resolved 257 packages in 3ms / Checked 196 packages in 35ms` (`torch 2.16.0+cpu`, `cuda=False`) |
| Linting | `uv run ruff check .` | **`All checks passed!`** (down from `246` errors) |
| Formatting | `uv run ruff format --check .` | **`174 files already formatted`** |
| Type Checking | `uv run basedpyright` | **`0 errors, 0 warnings, 0 notes`** (down from `55` errors) |
| Automated Tests | `REGULENS_LIVE_LLM=0 uv run pytest -q` | **`97 passed, 6 skipped in 56.70s`** (`6` skipped = strict `DATA-005` production-corpus tests) |
| Memory Gate | `uv run python scripts/memory_check.py` | **`memory_files=17 tasks=12 decisions=8 warnings=0 errors=0`** |

---

## 5. Experimental Validation Status (`VERIFIED`)

- **Audited v2 Domain-Specific (`ReguLens-VN`, 10 methods, `Test-90` Retrieval + `Test-Sub8` Fixed `openai/gpt-oss-20b` E2E + `openai/gpt-oss-120b` Blind Judge):** `My_RAG + Adaptive` achieves #1 retrieval (`R@5 = 96.3%`, `R@10 = 98.8%`, `FullCov@5 = 95.1%`, `MH R@5 = 95.8%`, `0/81` false abstentions) and ties #1 E2E (`62.5%`, `0%` API errors, `100%` parsed judge JSON).
- **Audited v2 Generalized Cross-Domain (4 datasets, `N = 479`):** Isolating `My_RAG (Original, w/o VN Scope Gate)` proves the unmodified core ranks #1 (`Macro R@5 = 79.83%`, `3-EN = 74.34%`, `Macro E2E = 46.88%`, `2WikiMultiHopQA = 50.0%`).
- **8-Variant Ablation + Oracle (`Test-90`):** Documented both positive gains (`My_RAG + Adaptive Planner` cuts cold latency `-33.8%` to `31.3 ms`) and negative contributions (`Adaptive w/o Reranking` rises to `R@5 = 98.8%`, `R@10 = 100.0%`).
- **15+6 Compliance Verification Suite (`TEST_REPORT.md`):** `15/15` primary PASS (`5/5` runs each, `12/12` DEEP sub-queries) + `6/6` holdout PASS, `0%` Hallucination, `Peak RSS = 195.3 MB`, Streamlit `AppTest` verified.

---

## 6. Security & Publication Audit (`VERIFIED CLEAN`)

- **Git History Audit:** `0` `.env` or credential files ever committed across full git history.
- **Working Tree Secret Scan (`424` pushable files):** **`0` secret hits** (`gsk_`, `AIza`, `sk-`, `ghp_`).
- **Hardcoded Absolute Local Paths in `.py`:** **`0` hits**.
- **Large File Check (`> 25 MB`):** **`0` files** (`.venv/`, `models/`, `experiments/external_datasets/`, `data/review/backups/`, intermediate `data/reports/*.jsonl` dumps, and `.env*` are all verified ignored in `.gitignore`).
- **License & Redistribution:** MIT License applied to source code & original annotations; Vietnamese statutes documented under Art. 15 VN IP Law; third-party English SOTA datasets excluded from Git with upstream acquisition instructions.

---

## 7. Git Commits & GitHub Publication Status

- **Backup Branch:** `backup/pre-standardization-2026-12-20` → `a6f34dd`
- **Standardized Commits on branch `data`:**
  1. `0a4c230` — `feat(rag): add adaptive legal RAG engine, multi-provider router, and integrity governance`
  2. `d009c6c` — `feat(experiments): add Audited v2 benchmark suite, 15+6 compliance tests, and verified reports`
  3. `fdbc0ca` — `chore(toolchain): integrate uv, basedpyright, ruff, CI workflow, and GitHub hygiene`
  4. *(Commit 4 — this documentation & standardization acceptance commit)*
- **GitHub Publication Status (`BLOCKED_REMOTE_NOT_CREATED`):**
  - Verified `https://github.com/anhphuong140207-web` exists (`200 OK`), while `https://github.com/anhphuong140207-web/ReguLens-VN` currently returns **`404 Not Found`**, and `gh` CLI is not installed on the host.
  - Per Section 12 safety policy (no force-push, no overwriting unrelated remote `origin` `PhiDucTung/EGG5-RAG.git`), remote **`regulens`** is pre-configured to `https://github.com/anhphuong140207-web/ReguLens-VN.git`.
  - **Exact 2-step publication procedure:**
    1. Create an empty **public** repository named **`ReguLens-VN`** (do *not* initialize with README/License) at https://github.com/new under account **`anhphuong140207-web`** with description: *"Evidence-Grounded Vietnamese Labour-Law Adaptive GraphRAG System (CPU-Only, ~4.2 GB RAM)"* and topics: `rag`, `graphrag`, `vietnamese-nlp`, `legal-ai`, `adaptive-rag`, `python`, `uv`, `streamlit`.
    2. Push the verified history cleanly (no force push):
       ```powershell
       git push -u regulens data:main
       ```
       *(Optionally also push the `data` branch: `git push -u regulens data`.)*

---

## 8. Outstanding Technical Issues (Transparently Recorded)
1. **`DATA-005` Production Corpus Gate:** Canonical `data/legal_corpus.jsonl` remains fail-closed until verified `source_page` OCR alignment is completed for the 3 canonical scanned PDFs.
2. **Official SOTA Packages & `Hybrid-SQuAD`:** `graphrag`/`lightrag`/`minirag`/`raprag` remain uninstalled (`NOT_INSTALLED`); local baselines remain labeled `(Inspired)`; `Hybrid-SQuAD` remains `BLOCKED_DATASET_UNAVAILABLE`.
3. **Free-Tier LLM Quota:** Full `Test-90` E2E (`900` calls) exceeds Groq's free `100 RPD/model` limit.
4. **Remote Publication:** Awaiting 1-click creation of empty repository `anhphuong140207-web/ReguLens-VN` on GitHub before running `git push -u regulens data:main`.

---

## 9. Quick Reproduction Commands
```powershell
uv sync --python 3.11
uv run ruff check .
uv run ruff format --check .
$env:NODE_OPTIONS="--max-old-space-size=1700"; uv run basedpyright
$env:REGULENS_LIVE_LLM="0"; uv run pytest -q
uv run python scripts/memory_check.py
uv run streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```
