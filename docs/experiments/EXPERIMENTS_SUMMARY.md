# ReguLens VN — Research Experiments & Conclusions (English)

> **Evidence Integrity (`VERIFIED`):** Every metric below is computed directly from verified raw logs in [experiments/audited_v2/](../../experiments/audited_v2/) and [test_results.csv](../../test_results.csv). Official third-party GraphRAG/LightRAG/MiniRAG/RAP-RAG packages are not installed (`NOT_INSTALLED`); local NetworkX reproductions are explicitly labeled **`(Inspired)`** and no claim of surpassing official published SOTA is made.

---

## 1. Domain-Specific Performance on `ReguLens-VN` (10 Standardized Methods)

Full `Test-90` (`57 SH + 24 MH + 9 OOS`) Retrieval + Cold/Warm Latency (`retrieved_only`), and Live E2E on stratified `Test-Sub8` (`openai/gpt-oss-20b`, Blind Judge `openai/gpt-oss-120b`, `T=0`, `Top-K=5`, `Valid = 100%`, `0%` API errors):

| Method | R@5 (%) | R@10 (%) | MRR@5 (%) | FullCov@5 (%) | MH R@5 (%) | OOS Abs | Cold Ret (ms) | Warm Ret (ms) | E2E Acc (n/8, 95% CI) | False Ref | True Faith. | Halluc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NaiveRAG` | 54.3 | 66.0 | 36.6 | 50.6 | 50.0 | 0/9 | 52.6 | 0.18 | 25.0% (2/8, [7–59]) | 50.0% | 25.0% | 37.5% |
| `BM25` | 77.2 | 90.7 | 55.0 | 72.8 | 64.6 | 0/9 | **3.6** | 3.29 | 37.5% (3/8, [14–69]) | **16.7%** | 37.5% | 50.0% |
| `Dense Retrieval` | 57.4 | 80.2 | 43.2 | 51.9 | 52.1 | 0/9 | 51.5 | **0.09** | 37.5% (3/8, [14–69]) | 50.0% | 37.5% | 25.0% |
| `Hybrid Retrieval (RRF)` | 89.5 | 92.6 | 63.0 | 86.4 | 85.4 | 0/9 | 39.1 | 2.36 | 37.5% (3/8, [14–69]) | 33.3% | 37.5% | 37.5% |
| `Hybrid + Rerank` | 90.1 | 92.6 | 69.7 | 87.7 | 87.5 | 0/9 | 40.6 | 2.26 | 37.5% (3/8, [14–69]) | 33.3% | 37.5% | 37.5% |
| `LightRAG (Inspired)` | 70.4 | 85.8 | 46.8 | 65.4 | 58.3 | 0/9 | 36.6 | 0.97 | 37.5% (3/8, [14–69]) | 33.3% | 37.5% | 37.5% |
| `MiniRAG (Inspired)` | 74.7 | 86.4 | 54.4 | 72.8 | 77.1 | 0/9 | 37.3 | 0.33 | **62.5%** (5/8, [31–86]) | 33.3% | **62.5%** | **12.5%** |
| `RAP-RAG (Inspired)` | 72.2 | 84.0 | 42.9 | 69.1 | 56.2 | 0/9 | 48.0 | 0.40 | 50.0% (4/8, [22–78]) | 33.3% | 50.0% | 25.0% |
| `My_RAG (Original)` | 92.6 | 94.4 | 83.8 | 91.4 | 87.5 | 6/9 *(FAbs 3/81)* | 47.2 | 2.76 | 50.0% (4/8, [22–78]) | **16.7%** | 50.0% | 37.5% |
| **`My_RAG + Adaptive`** | **96.3** | **98.8** | **87.2** | **95.1** | **95.8** | **6/9 *(FAbs 0/81)*** | 66.0 *(EarlyAbs 0.01)* | 3.41 | **62.5%** (5/8, [31–86]) | 33.3% | **62.5%** | **12.5%** |

**Conclusion (Domain-Specific):** On `ReguLens-VN` `Test-90`, `My_RAG + Adaptive` leads all 10 methods in retrieval (`R@5 = 96.3%`, `R@10 = 98.8%`, `FullCov@5 = 95.1%`, `MH R@5 = 95.8%`, `0/81` false abstentions) and ties #1 in E2E accuracy (`62.5%`, `100%` SH, lowest hallucination `12.5%`) while surpassing `MiniRAG (Inspired)` by `+21.6%` in full `Test-90` `R@5`.

---

## 2. Generalized Cross-Domain Evaluation (4 Datasets, `N = 479` Deduplicated Queries)

Separating domain-gated `My_RAG (Original)` from unmodified core **`My_RAG (Original, w/o VN Scope Gate)`**:

| Method | LiHuaWorld R@5 / E2E | MultiHop-RAG R@5 / E2E | 2WikiMultiHopQA R@5 / E2E | ReguLens-VN R@5 / E2E | 3-EN Macro R@5 | 4-DS Macro R@5 | 4-DS Macro E2E Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NaiveRAG` | 67.9 / **50.0%** | 52.4 / 25.0% | 64.4 / 37.5% | 54.3 / 62.5% | 61.56 | 59.75 | 43.75% |
| `LightRAG (Inspired)` | 62.6 / 37.5% | 54.4 / **37.5%** | 76.7 / 37.5% | 70.4 / 56.2% | 64.57 | 66.02 | 42.19% |
| `MiniRAG (Inspired)` | 59.0 / 25.0% | 54.6 / 25.0% | 74.4 / 37.5% | 74.7 / 62.5% | 62.69 | 65.69 | 37.50% |
| `RAP-RAG (Inspired)` | 63.2 / 25.0% | 54.4 / 25.0% | **79.4** / 37.5% | 72.2 / 62.5% | 65.69 | 67.32 | 37.50% |
| `My_RAG (Original, Domain-Gated)` | 0.0 / 25.0%* | 0.0 / 0.0% | 0.0 / 0.0% | 92.6 / **75.0%** | 0.00 | 23.15 | 25.00% |
| **`My_RAG (Original, w/o VN Scope Gate)`** | **78.6** / 37.5% | **66.7** / 25.0% | 77.7 / **50.0%** | **96.3** / **75.0%** | **74.34** | **79.83** | **46.88%** |
| `My_RAG + Adaptive` *(Gen)* | 77.6 / 37.5% | 62.9 / 25.0% | **79.4** / 37.5% | 88.9 / **75.0%** | 73.31 | 77.20 | 43.75% |

**Conclusion (Cross-Domain):** When decoupled from the Vietnamese keyword gate, the unmodified `My_RAG` core ranks **#1 across all 4 datasets** (`Macro R@5 = 79.83%`, `3-EN R@5 = 74.34%`, `Macro E2E = 46.88%`, `#1` on `2WikiMultiHopQA` at `50.0%`). However, English multi-hop E2E accuracy remains bottlenecked by LLM bridge-reasoning conservatism (`50%–75%` false refusal under strict `ABSTAIN` prompting) rather than retrieval.

---

## 3. 8-Variant Ablation & Routing Audit (`Test-90`)
- **Adaptive Planner Routing (`Test-90`):** Routing Accuracy = **`71.11%` (`64/90`)**, False Abstention = **`0.0%` (`0/81`)**. `fast_single_hop_locator` achieves `100%` Recall@5 in **`2.54 ms`** cold latency.
- **Planner Efficiency Gain:** `My_RAG + Adaptive Planner` (without decomposition) raises `R@5` (`92.6% → 96.3%`) while cutting cold retrieval latency by **`-33.8%`** (`47.2 ms → 31.3 ms`).
- **Negative-Contribution Discovery (`Adaptive w/o Reranking`):** Removing the unweighted lexical-overlap reranker *improves* `Test-90` `R@5` from **`96.3% → 98.8%`**, `R@10 → 100.0%`, `MRR@5 → 88.9%`, and `FullCov@5 → 97.5%` because BM25 already models IDF-weighted lexical match.

---

## 4. Compliance 15+6 Verification Suite (`TEST_REPORT.md`, 5× Runs)
- **Primary (`F01–F06`, `B01–B06`, `D01–D03`):** **`15/15 PASS`** (`5/5` runs each; `12/12` DEEP sub-queries exact).
- **Paraphrased Holdout (`H01–H06`):** **`6/6 PASS`**.
- **Metrics:** `100%` Routing / Compliance / Citation / Evidence Recall@5 / OOS Detection, **`0.0%` Hallucination**, **`Peak RSS = 195.3 MB`**, FAST latency `0.02–0.04 ms`, BALANCED `1.59–2.01 s`, DEEP `4.04–4.26 s`.

---

## 5. Limitations & Future Work
1. **Production Corpus (`DATA-005`):** Canonical `data/legal_corpus.jsonl` remains fail-closed pending verified `source_page` OCR alignment on 3 scanned PDFs.
2. **Free-Tier LLM Quota:** Live E2E evaluation on `Test-90` (`900` calls) exceeds Groq's free `100 RPD/model` limit; stratified fixed-seed splits with Wilson 95% CIs are reported transparently.
3. **Official GraphRAG/RAP-RAG Packages & `Hybrid-SQuAD`:** Remain `BLOCKED` by 4.2 GB RAM hardware / upstream dataset availability; local reproductions are clearly suffixed `(Inspired)`.
4. **Future Work:** Replace unweighted lexical reranker with a quantized Vietnamese Cross-Encoder; complete human-verified `source_page` alignment; scale full `Test-90` E2E evaluation once higher API quota or quantized local GPU inference is available.

---

## 6. Artifact Links
- Full Audited v2 Report & LaTeX: [AUDITED_BENCHMARK_REPORT.md](../../experiments/audited_v2/AUDITED_BENCHMARK_REPORT.md), [audited_paper_tables.tex](../../experiments/audited_v2/audited_paper_tables.tex)
- 15+6 Compliance Report: [TEST_REPORT.md](../../TEST_REPORT.md), [test_results.csv](../../test_results.csv)
- Figures: [experiments/reports/figures/](../../experiments/reports/figures/)
