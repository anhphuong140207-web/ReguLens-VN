# Benchmarks

No new benchmark was run during this bootstrap.

## Existing infrastructure

- Retrieval runners: `eval/run.py`, `eval/run_legal.py`, `eval/benchmark_retrieval.py`.
- Queries/annotations: `data/eval/`.
- Historical notes: `data/PROJECT_DATA_LOG.md`, `docs/REGULENS_PLAN_V2.md`.

## Measurement policy

Future records must freeze corpus snapshot, query set, qrels/ground truth, method, model/version, parameters, seed, hardware, command, and measured values. Track Recall@K, Precision@K, MRR, nDCG@K, answer/citation correctness and recall, faithfulness, temporal validity, P50/P95 latency, throughput, build time, RAM/VRAM, storage, tokens, and cost where applicable.

No current values are claimed as measured here. Dense is not functional merely because configuration names a model.

## Evaluation audit 2026-12-06

- Run ID: `eval-audit-2026-12-06-v1`
- Status: `BLOCKED_PRODUCTION_CORPUS`
- Legal queries: 9; required 30 development / 90 test split is absent.
- BM25, dense, hybrid RRF, and LightRAG legal metrics: `NOT_RUN`/`BLOCKED`.
- Sentence-Transformers unavailable; BAAI/bge-m3 not downloaded; LightRAG dependency not verified.
- Exact reasons and output artifacts: `results/run_manifest.json` and `results/evaluation_report.md`.
- Demo `data/corpus` smoke output is not a legal benchmark and must not be cited as one.

## Technical 10-step benchmark (`BENCH-001`, 2026-12-11 — `TECHNICAL_BENCHMARK_ONLY`)

- Full 4-beat decision report: `RAG_BENCHMARK_DECISIONS.md`; scripts: `scripts/benchmarks/`; raw JSON outputs: `results/benchmarks/`.
- Hardware: Windows 10, Intel 4-thread CPU, 4.20 GB RAM, no CUDA GPU; offline `.venv` using locally cached models only (`paraphrase-multilingual-MiniLM-L12-v2`, EasyOCR `vi`, RapidOCR ONNX).
- Scope disclosure: Retrieval/E2E benchmarks used a 300-chunk technical validation set (`6` canonical current_reference provisions + `294` candidate distractors) and 24 test cases (`14` in-scope + `6` out-of-scope + `4` RBAC traps). This is a **technical architecture benchmark** and does **not** override the `BLOCKED` production legal corpus/index gate.
- Key measured findings (`VERIFIED`):
  - Step 1 (OCR/Ingestion): `PyMuPDF` (`0.044 s/pg` digital) + isolated single-worker `EasyOCR vi` (`29.1%` diacritic ratio, `0.8956` similarity on `18-vbhn-vpqh.pdf` p.11 Điều 25, `52.5 s/pg`, `445.2 MB` Peak RSS) outperformed legacy `extracted_32` drafts (`6.8%` diacritics, `CER=0.7292`) and `RapidOCR` (`0.2%–11.0%` diacritics).
  - Step 2 (Normalization): `P2_regulens_nfc_safe_structural` achieved `100%` structural noise reduction, `100%` `%` preservation, `7/7` canonical preservation (`3,622 doc/s`, `127.1 MB` RAM); aggressive stripping broke `3/7` canonical records and caused `584` collisions.
  - Step 3 (Chunking): `C3_legal_article_hybrid_480tok` achieved `100%` article/locator/page integrity with `96.6%` chunks `<= 512` tokens (`323` chunks vs `940` micro-chunks).
  - Step 4–5 (Embedding + Vector DB/RBAC): `MiniLM-L12-v2 (int8)` matched `fp32` (`MRR@5=0.736`, `0.000` drop) with `3.96x` smaller vectors (`1.85 MB` at `N=5,000`, `Recall@10=1.0000`, `2.11 ms` RBAC pre-filter, `0` leaks); post-filter `BallTree` dropped `Recall@10` to `0.7100`.
  - Step 6–9 (Retrieval/Rerank/E2E): `R4_Weighted_Hybrid_Plus_LocatorBoost` + `RR1_LegalFeature_Plus_AbstainGate` + `LLM0_Extractive_StrictContract` reached `Hit@1=78.6%`, `Hit@5=92.9%`, `Out-of-Scope Abstention=100%`, `RBAC Zero-Leakage=100%`, `Citation/Quote Grounding=100%`, `E2E P50=49.3 ms`, `Peak RSS=520.5 MB`. `BAAI/bge-m3`, `bge-reranker-v2-m3`, and local 3B–7B LLMs remain `BLOCKED_BY_HARDWARE`; live Gemini API benchmark remains `NOT_MEASURED` (`GEMINI_API_KEY` not configured).

## In-domain paper benchmark on `Datasat_in_my_RAG` (`2026-12-11` — `IN-DOMAIN RESEARCH BENCHMARK`)

- Runner: `run_experiments.py`; raw logs: `experiment_raw_logs.json` (`experiments/results/raw_experiment_logs.jsonl`, `benchmark_results.csv`, `ablation_results.csv`, `resource_usage.csv`, `error_analysis.csv`); report: `FINAL_REPORT_RESULTS.md`; LaTeX: `experiments/reports/paper_tables.tex`.
- Protocol: `batch_size=1`, `concurrency=1`, `seed=42`, `Top-K=5`, `temperature=0`, `paraphrase-multilingual-MiniLM-L12-v2`, Generator `openai/gpt-oss-20b` (Groq), Blind Judge `qwen/qwen3.8-27b` (anonymized labels `A..G`), `Peak RSS = 321.9 MB`, `86` Groq calls (`83,931` prompt / `6,067` completion tokens).
- Preserved failed experiment: `experiments/results/run_v1_truncated_190char.json` (190-char chunk clipping caused faithful abstention on long articles vs baseline hallucination; fixed in v2 with full clause context).
- Measured results (`Test-90` Retrieval / `Test-Sub16` Live E2E):
  - `NaiveRAG`: `R@5=53.09%`, `MRR@5=36.28%`, `Overall=25.00%` (`Judge=31.25%`), `Lat=0.84s`, `Valid=87.50%`.
  - `Hybrid + Rerank Baseline`: `R@5=88.27%`, `MRR@5=69.32%`, `Overall=43.75%` (`Judge=50.00%`), `Lat=1.23s`, `Valid=87.50%`.
  - `My_RAG_Method`: `R@5=92.59%`, `MRR@5=83.85%`, `Overall=56.25%` (`Judge=62.50%`), `SH=83.33%`, `MH=16.67%`, `OOS=75.00%`, `Cite=75.00%`, `Lat=0.90s`, `Valid=93.75%`.
  - `My_RAG + Adaptive Planner (RAP-RAG Inspired)`: `R@5=92.59%`, `MRR@5=84.40%`, `Overall=62.50%` (`Judge=68.75%`), `SH=83.33%`, `MH=33.33%`, `OOS=75.00%`, `Cite=75.00%`, `Halluc=0.00%`, `Lat=0.92s` (`Ret=0.0031s`), `Valid=93.75%`.
  - Ablations: `w/o Hybrid & Locator` (`Overall=31.25%`, `-25.00%`), `w/o Cross-Provision Graph` (`Test-90 MH Cov=79.17%`, `-4.16%`), `w/o Scope & Abstention Gate` (`Overall=50.00%`, `-6.25%`, `Test-90 OOS=0.0%`).
- Scope disclosure: non-production research candidate corpus (`250` chunks); official `GraphRAG`/`LightRAG`/`MiniRAG`/`RAP-RAG` packages are `NOT_INSTALLED`; published RAP-RAG tables are reported separately as external references only.


## Bidirectional cross-domain benchmark (`2026-12-11` — `RESEARCH BENCHMARK`)

- Runner: `experiments/run_bidirectional_benchmark.py`; plotting: `experiments/plot_bidirectional_charts.py`; error analysis: `experiments/analyze_bidirectional_errors.py`.
- Raw & compiled artifacts: `experiments/results/bidirectional_raw_logs.json`, `experiments/results/bidirectional_method_x_dataset.csv`, `experiments/results/bidirectional_ablation_4datasets.csv`, `experiments/results/bidirectional_error_analysis.csv`, `experiments/reports/figures/fig1_method_x_dataset_comparison.png`, `fig2_accuracy_latency_ram_pareto.png`, `fig3_ablation_4datasets_ndcg.png`, `experiments/reports/PAPER_BENCHMARK_REPORT.md`, `experiments/reports/paper_tables.tex`, `FINAL_REPORT_RESULTS.md`, `REGULENS_MASTER_REPORT.md`.
- Datasets verified on `D:\RAG\experiments\external_datasets\`: `LiHuaWorld` (official `HKUDS/MiniRAG`, 442 docs, 150 Ret / 8 E2E), `MultiHop-RAG` (400-chunk pool from 2,460, 120 Ret / 8 E2E), `2WikiMultiHopQA` (400-chunk pool from 6,119, 120 Ret / 8 E2E), `ReguLens-VN` (250 chunks, 90 Ret / 16 E2E). `Hybrid-SQuAD` exact RAP-RAG split is `BLOCKED_DATASET_UNAVAILABLE` (`semantic-systems/hysqa` lacks test answers & requires external Drive/SPARQL KG). Official `GraphRAG`/`LightRAG`/`MiniRAG`/`RAP-RAG` packages are `BLOCKED` (not installed, exceed 4 GB RAM & 8K TPM); local NetworkX baselines carry `_Inspired` suffix.
- Strict-parity setup: `paraphrase-multilingual-MiniLM-L12-v2` (offline, CPU, `batch_size=1`), `Top-K=5`, `temperature=0`, generator `qwen/qwen3.8-27b`, cross-family blind judge `openai/gpt-oss-120b` (`openai/gpt-oss-20b` hit 200K TPD after earlier runs), `172` Groq calls (`127,762` prompt + `6,043` completion tokens), `Valid=100.0%` across all datasets/methods, `Peak RSS = 357.4–517.3 MB`.
- Key verified findings:
  - `My_RAG_Method (Original)`: leads `ReguLens-VN` (`R@5=94.44%`, `E2E Acc=75.00%`, `MH=100.00%`, `Lat=0.42s`) but gets `0.00%` Recall@5 (`100%` OOS refusal) on all 3 English general-domain datasets due to hard-coded Vietnamese legal scope gate.
  - `My_RAG_General + Adaptive`: ranks #1 in Retrieval across ALL 4 datasets (`Macro R@5=79.58%`, `Macro MRR@5=83.26%`, `Macro nDCG@5=75.94%`, `Macro E2E Lat=0.36s`), ties #1 in `Macro E2E Acc` (`43.75%`, matching `NaiveRAG`, ahead of `LightRAG_Inspired` `42.19%` and `MiniRAG_Inspired`/`RAP-RAG_Inspired` `37.50%`), leads `ReguLens-VN` (`75.00%`), but suffers `over_abstain_with_ev` (`14/16` errors on English E2E) under tight `8K TPM` context budgets + strict `ABSTAIN` prompting.
  - 4-Dataset Ablation: Hybrid+Anchor helps all 4 datasets (`-12.99%` to `-40.76%` nDCG@5 when removed); Graph Expansion helps structured multi-hop graphs (`2WikiMultiHopQA` `+6.67%` MH, `ReguLens-VN` `+8.33%` MH) but hurts noisy heuristic co-occurrence graphs (`LiHuaWorld` `-6.36%` R@5, `MultiHop-RAG` `-4.17%` R@5).
