# ReguLens VN

**Evidence-Grounded Vietnamese Labour-Law Adaptive GraphRAG System (CPU-Only, ~4.2 GB RAM)**

[![CI](https://github.com/anhphuong140207-web/ReguLens-VN/actions/workflows/ci.yml/badge.svg)](https://github.com/anhphuong140207-web/ReguLens-VN/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![uv](https://img.shields.io/badge/managed%20by-uv-purple.svg)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Product Demo](https://img.shields.io/badge/Demo-Product%20Video-red.svg?logo=googledrive)](https://drive.google.com/drive/folders/1OH0qJCIweYmdkgSzpDz5Npu1RCyHjn7K?usp=drive_link)

> **Language:** **English** | [Tiếng Việt (README.vi.md)](README.vi.md)
>
> **Product Demo Video:** [Watch the ReguLens VN Demo Video (Google Drive)](https://drive.google.com/drive/folders/1OH0qJCIweYmdkgSzpDz5Npu1RCyHjn7K?usp=drive_link)
>
> **Research & Legal Disclaimer:** ReguLens VN is an open-source research and compliance-screening system. It is **not** formal legal advice and does not replace verification against official Vietnamese statutory gazettes.

---

## 1. Research Motivation & Key Contributions

Vietnamese labour-law compliance review requires exact citation to primary statutes (*Bộ luật Lao động 2019*) and implementing decrees (*Nghị định 145/2020/NĐ-CP*), strict abstention on out-of-scope or ungrounded questions, and reliable multi-provision synthesis — all while running on modest **CPU-only (~4.2 GB RAM)** hardware where heavyweight LLM-extracted GraphRAG pipelines cause OOM or exceed free-tier API quotas.

**Key Original Contributions:**
1. **4-Action Adaptive Complexity Planner (`src/adaptive_rag.py`, `experiments/audited_v2/engine.py`):** Routes every query to `early_abstain` (`~0.01–0.04 ms`, zero LLM tokens), `fast_single_hop_locator` (`~2.5 ms` cold BM25+Locator bypass), `balanced_hybrid`, or `deep_multi_hop` (deterministic query decomposition + multi-evidence retrieval + statutory cross-provision graph expansion).
2. **Vietnamese Statutory Cross-Provision Graph & Low-RAM Dense Fallback:** Links primary code chapters (`BLLD:24–27`, `105–108`, `113–114`) with implementing decree articles (`ND145:55–67`), and automatically falls back from `MiniLM-L12-v2` to pure-NumPy `TF-IDF+SVD-192` (`Peak RSS = 195.3 MB`) when host free RAM drops below `700 MB`.
3. **Fail-Closed Corpus Provenance Governance (`src/integrity.py`):** Enforces immutable source PDFs, explicit human legal review, `https://` `source_url`, PDF/text SHA-256 checksums, Unicode NFC integrity, and mandatory `source_page` traceability — refusing to activate unverified corpora in production (`DATA-005`).
4. **Forensically Audited Evaluation Framework (`experiments/audited_v2/`):** Unit-tested strict metrics engine (`tests/test_audited_metrics.py`) enforcing cold-cache vs. warm-cache latency separation, `API Error != Abstention`, `False Refusal != Faithfulness`, and cross-family blind LLM judging (`100%` parsed JSON).

---

## 2. System Architecture

```mermaid
flowchart TD
    User["Policy Document / Legal Query"] --> Scope["Stage 0: Intent-First Scope Gate<br/>(classify_legal_scope)"]
    Scope -->|"Out of Scope"| Fast["FAST: early_abstain<br/>(~0.02 ms, 0 LLM calls)"]
    Scope -->|"In Scope"| Decomp["Query Decomposition<br/>(Single-Query vs. DEEP Multi-Query)"]
    Decomp --> Planner["Adaptive Complexity Planner"]
    Planner -->|"Explicit Article"| FastLoc["fast_single_hop_locator<br/>(BM25 + Locator, ~2.5 ms cold)"]
    Planner -->|"Conceptual Single-Hop"| Bal["balanced_hybrid<br/>(0.55 BM25 + 0.45 Dense)"]
    Planner -->|"Multi-Hop / Cross-Doc"| Deep["deep_multi_hop<br/>(Sub-Queries + Statutory Graph)"]
    FastLoc --> Pack["Query-Aware Equal-Budget Context"]
    Bal --> Pack
    Deep --> Pack
    Pack --> Router["Multi-Provider LLM Router<br/>(Groq -> Kaggle -> Gemini, T=0)"]
    Router --> Verify["Post-Hoc Citation Verifier<br/>& Verified source_url Enrichment"]
    Verify --> Out["7-Part Structured Compliance Output"]
```

Detailed diagrams (retrieval, routing, data governance, evaluation) are in [docs/architecture/ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md).

---

## 3. Repository Structure

```text
ReguLens-VN/
├── .github/                  # CI workflow (uv, ruff, basedpyright, pytest, memory_check) & templates
├── app.py                    # Streamlit UI & request orchestration
├── src/                      # Core library (adaptive_rag, retrieval, integrity, legal_corpus, analysis, providers/)
├── experiments/
│   ├── audited_v2/           # Authoritative audited 10-method, 8-ablation & 4-dataset cross-domain suite
│   ├── reports/              # Benchmark reports, LaTeX tables & publication figures
│   └── results/              # Preserved historical raw logs for audit traceability
├── Datasat_in_my_RAG/        # ReguLens-VN-120 golden QA benchmark (Dev-30 / Test-90, zero leakage)
├── data/                     # Production corpus (fail-closed DATA-005), source registry, isolated review queue
├── results/benchmarks/       # 10-step engineering benchmark (BENCH-001) & 250-chunk research corpus
├── tests/                    # 97 automated tests (unit, integrity, metrics, dataset/RAM, 15+6 compliance suite)
├── eval/                     # Standalone retrieval evaluation entrypoints
├── scripts/                  # CLI tools for auditing, OCR, manifest sync, benchmarking & memory checks
├── docs/
│   ├── architecture/         # Bilingual architecture docs + 5 Mermaid diagrams
│   ├── methodology/          # Bilingual methodology docs
│   ├── datasets/             # Bilingual dataset cards & external acquisition instructions
│   ├── experiments/          # Bilingual research summaries & conclusions
│   ├── file_registry/        # Mandatory bilingual FILE_REGISTRY.md & FILE_REGISTRY.vi.md
│   └── memory/               # Persistent repository memory verified by scripts/memory_check.py
├── pyproject.toml & uv.lock  # Reproducible CPU-only dependency & toolchain configuration
├── AGENTS.md                 # Engineering, safety & AI-agent governance rules
└── LICENSE & CITATION.cff    # MIT License (+ VN statutory public-domain notice) & citation metadata
```

---

## 4. Installation & Quick Start

### Prerequisites
- Python **3.11** (CPU-only, ~4.2 GB RAM supported)
- [`uv`](https://docs.astral.sh/uv/) package manager

### Install & Configure
```powershell
git clone https://github.com/anhphuong140207-web/ReguLens-VN.git
cd ReguLens-VN

# Sync runtime + dev tools (pins PyTorch to CPU-only wheels automatically)
uv sync --python 3.11

# Optional: install heavy OCR extras only if running PDF OCR scripts
# uv sync --extra ocr

# Create local environment file from template (NEVER commit .env)
Copy-Item .env.example .env
```

Edit `.env` to add your free-tier `GROQ_API_KEY` (or `GEMINI_API_KEY` / Kaggle Model Proxy credentials). Retrieval-only and offline tests run without any API key.

### Launch the Streamlit UI
```powershell
uv run streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```
Open `http://127.0.0.1:8501` and enable **Research Benchmark Corpus (250 articles, non-production)** in the sidebar to test the `adaptive` compliance pipeline (the production corpus remains fail-closed under `DATA-005`).

---

## 5. Verification, Testing & Experiment Reproduction

### Quality Gates (Toolchain & Tests)
```powershell
uv sync
uv run ruff check .
uv run ruff format --check .
$env:NODE_OPTIONS="--max-old-space-size=1700"; uv run basedpyright
$env:REGULENS_LIVE_LLM="0"; uv run pytest -q
uv run python scripts/memory_check.py
```

### Reproduce Audited Research Benchmarks
```powershell
# 1. Forensic audit of historical logs & datasets
uv run python experiments/audited_v2/audit_existing_experiments.py

# 2. Full Audited v2 benchmark (10 methods, 8 ablations/oracle, 4-dataset cross-domain)
uv run python experiments/audited_v2/run_full_audited_benchmark.py
uv run python experiments/audited_v2/generate_audited_reports.py

# 3. 15+6 FAST/BALANCED/DEEP/Holdout compliance benchmark (requires GROQ_API_KEY)
uv run python scripts/run_15_test_benchmark.py --runs 5 --allow-fallback
```

---

## 6. Verified Benchmark Results

> **Transparency Note:** Official `graphrag`, `lightrag`, `minirag`, and `raprag` packages are not installed (`NOT_INSTALLED`); local NetworkX reproductions carry an explicit **`(Inspired)`** suffix and no claim is made of surpassing official published SOTA. Full details, confidence intervals, and LaTeX tables are in [AUDITED_BENCHMARK_REPORT.md](experiments/audited_v2/AUDITED_BENCHMARK_REPORT.md) and [docs/experiments/EXPERIMENTS_SUMMARY.md](docs/experiments/EXPERIMENTS_SUMMARY.md).

### A. Domain-Specific `ReguLens-VN` (`Test-90` Retrieval + Cold/Warm Latency + Fixed `openai/gpt-oss-20b` E2E)

| Method | R@5 (%) | R@10 (%) | MRR@5 (%) | FullCov@5 (%) | MH R@5 (%) | OOS Abs | Cold Ret (ms) | E2E Acc (n/8) | True Faith. | Halluc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NaiveRAG` | 54.3 | 66.0 | 36.6 | 50.6 | 50.0 | 0/9 | 52.6 | 25.0% (2/8) | 25.0% | 37.5% |
| `BM25` | 77.2 | 90.7 | 55.0 | 72.8 | 64.6 | 0/9 | **3.6** | 37.5% (3/8) | 37.5% | 50.0% |
| `Dense Retrieval` | 57.4 | 80.2 | 43.2 | 51.9 | 52.1 | 0/9 | 51.5 | 37.5% (3/8) | 37.5% | 25.0% |
| `Hybrid Retrieval (RRF)` | 89.5 | 92.6 | 63.0 | 86.4 | 85.4 | 0/9 | 39.1 | 37.5% (3/8) | 37.5% | 37.5% |
| `Hybrid + Rerank` | 90.1 | 92.6 | 69.7 | 87.7 | 87.5 | 0/9 | 40.6 | 37.5% (3/8) | 37.5% | 37.5% |
| `LightRAG (Inspired)` | 70.4 | 85.8 | 46.8 | 65.4 | 58.3 | 0/9 | 36.6 | 37.5% (3/8) | 37.5% | 37.5% |
| `MiniRAG (Inspired)` | 74.7 | 86.4 | 54.4 | 72.8 | 77.1 | 0/9 | 37.3 | **62.5%** (5/8) | **62.5%** | **12.5%** |
| `RAP-RAG (Inspired)` | 72.2 | 84.0 | 42.9 | 69.1 | 56.2 | 0/9 | 48.0 | 50.0% (4/8) | 50.0% | 25.0% |
| `My_RAG (Original)` | 92.6 | 94.4 | 83.8 | 91.4 | 87.5 | 6/9 *(FAbs 3/81)* | 47.2 | 50.0% (4/8) | 50.0% | 37.5% |
| **`My_RAG + Adaptive`** | **96.3** | **98.8** | **87.2** | **95.1** | **95.8** | **6/9 *(FAbs 0/81)*** | 66.0 *(EarlyAbs 0.01)* | **62.5%** (5/8) | **62.5%** | **12.5%** |

### B. Cross-Domain Generalization (4 Datasets, `N = 479` Unique Queries)
- **`My_RAG (Original, w/o VN Scope Gate)`** achieves **#1 overall retrieval across all 4 datasets** (`Macro R@5 = 79.83%`, `3-EN R@5 = 74.34%`, `Macro MRR = 83.91%`, `FullCov@5 = 65.38%`) and **#1 Macro E2E (`46.88%`, `50.0%` on `2WikiMultiHopQA`)**, proving that the legacy `0.00%` row in Table 4 was strictly caused by the Vietnamese keyword gate blocking English input prior to retrieval.

### C. Key Ablation Findings (`Test-90`)
- **Adaptive Planner without Decomposition:** Raises `R@5` (`92.6% → 96.3%`) while cutting cold latency **`-33.8%`** (`47.2 ms → 31.3 ms`) via `fast_single_hop_locator` (`2.54 ms`, `100%` R@5).
- **Negative-Contribution Discovery (`Adaptive w/o Reranking`):** Removing the unweighted lexical-overlap reranker *increases* `R@5` from `96.3% → 98.8%` and `R@10 → 100.0%` because BM25 already models IDF-weighted lexical overlap.
- **15+6 Compliance Verification Suite (`TEST_REPORT.md`):** **`15/15` primary PASS** (`5/5` runs each, `12/12` DEEP sub-queries) + **`6/6` holdout PASS**, `0.0%` Hallucination, **`Peak RSS = 195.3 MB`**.

---

## 7. Hardware Requirements & Limitations
- **Tested Hardware:** Windows 10, 4-thread CPU, **4.20 GB RAM** (`CUDA=False`, `batch_size=1`, `concurrency=1`). Peak RSS is `195.3 MB` (pure-NumPy SVD mode) and `<= 531.5 MB` (offline `MiniLM-L12-v2` mode).
- **Limitations:** Production corpus (`data/legal_corpus.jsonl`) remains fail-closed pending verified `source_page` OCR alignment (`DATA-005`); free-tier Groq quota (`100 RPD/model`) bounds full `Test-90` live E2E; `Hybrid-SQuAD` exact RAP-RAG split is `BLOCKED_DATASET_UNAVAILABLE` upstream.

---

## 8. Documentation Index
- [Architecture & Mermaid Diagrams (EN)](docs/architecture/ARCHITECTURE.md) | [(VI)](docs/architecture/ARCHITECTURE.vi.md)
- [Methodology (EN)](docs/methodology/METHODOLOGY.md) | [(VI)](docs/methodology/METHODOLOGY.vi.md)
- [Dataset Cards & Acquisition (EN)](docs/datasets/DATASET_CARD.md) | [(VI)](docs/datasets/DATASET_CARD.vi.md)
- [Experiments & Conclusions (EN)](docs/experiments/EXPERIMENTS_SUMMARY.md) | [(VI)](docs/experiments/EXPERIMENTS_SUMMARY.vi.md)
- [Complete File Registry (EN)](docs/file_registry/FILE_REGISTRY.md) | [(VI)](docs/file_registry/FILE_REGISTRY.vi.md)
- [Toolchain Setup Report](TOOLCHAIN_SETUP_REPORT.md) | [Standardization Report](PROJECT_STANDARDIZATION_REPORT.md) | [15+6 Test Report](TEST_REPORT.md)

---

## 9. Citation & License

Licensed under the **[MIT License](LICENSE)** (official Vietnamese statutory texts fall outside copyright protection under Article 15 of the Vietnamese Law on Intellectual Property). See [CITATION.cff](CITATION.cff) for structured citation metadata:

```bibtex
@software{regulens_vn_2026,
  author  = {anhphuong140207},
  title   = {ReguLens VN: Evidence-Grounded Vietnamese Labour-Law Adaptive GraphRAG System},
  version = {0.2.0},
  year    = {2026},
  url     = {https://github.com/anhphuong140207-web/ReguLens-VN},
  license = {MIT}
}
```
