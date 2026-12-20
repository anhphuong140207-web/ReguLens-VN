# ReguLens VN — Methodology (English)

## 1. Problem Formulation
Vietnamese labour-law compliance analysis poses four simultaneous challenges under edge/CPU-only hardware constraints (~4.2 GB RAM):
1. **High-stakes citation accuracy:** Legal conclusions must cite exact statutory provisions (*Bộ luật Lao động 2019*, *Nghị định 145/2020/NĐ-CP*) and never fabricate articles or URLs.
2. **Cross-provision & cross-document dependencies:** Answering scenarios (e.g., probation limits + wages, annual leave + seniority, 200h–300h overtime caps + notification duties) requires combining multiple articles across primary statutes and implementing decrees.
3. **Out-of-scope & insufficient-evidence safety:** Non-legal tasks (coding, math, translation) and out-of-MVP legal topics must trigger early abstention without wasting LLM calls or hallucinating statutes; ambiguous legal facts must be distinguished as *Insufficient Evidence* rather than *Out of Scope*.
4. **Hardware efficiency:** Full LLM-based knowledge graph extraction (e.g., official GraphRAG/LightRAG pipelines over thousands of chunks) exceeds 4.2 GB RAM and free-tier API token limits.

## 2. Core Pipeline Stages
1. **Ingestion & Structural Parsing (`src/document_parser.py`, `src/legal_corpus.py`, `src/integrity.py`):**
   - Official PDFs remain immutable; extracted clauses are normalized strictly to Unicode NFC (`utf-8`) and validated against fail-closed provenance gates (`source_url`, `source_pdf_sha256`, `source_page`, `review_state=approved`, `validity_status ∈ {effective, partially_effective}`).
2. **Execution Paths — FAST, BALANCED, DEEP (`src/adaptive_rag.py`):**
   - **FAST (`early_abstain`):** `classify_legal_scope()` checks explicit non-legal intent markers (coding, math/physics, translation, IT/database, explicit `"không đánh giá pháp lý"`) *before* labor keywords, rejecting OOS inputs in `~0.02–0.04 ms` with `0` retrieval/LLM calls.
   - **BALANCED (`balanced_hybrid` / `fast_single_hop_locator`):** Single legal scenario evaluated via `0.55 BM25 + 0.45 Dense` + legal synonym expansion + explicit article/decree locator boost + statutory chapter graph (`BLLD:24–27`, `105–108`, `113–114`, `ND145:55–67`).
   - **DEEP (`deep_multi_hop`):** Multi-query documents (`Yêu cầu 1..N`) or compound multi-condition queries are decomposed via `decompose_queries()` / `decompose_multihop_query()`, retrieving and evaluating each sub-query independently (so one OOS sub-query never rejects the entire document!) before assembling the consolidated compliance report.
3. **Low-RAM CPU Optimization:**
   - When host free RAM is `< 700 MB`, `AdaptiveLegalEngine` automatically uses a pure-NumPy `TF-IDF (unigram+bigram) + Truncated SVD-192` dense index (`Peak RSS = 195.3 MB`, `0` PyTorch/SciPy DLL overhead, `100%` Recall@5 on the 15-test suite). When `>= 700 MB` RAM is available, it loads the offline cached `paraphrase-multilingual-MiniLM-L12-v2` snapshot (`batch_size=1`, `Peak RSS <= 531.5 MB`).
4. **Closed-World Clause Audit & Citation Grounding:**
   - Generation uses `temperature=0`, equal per-chunk query-aware context windows (`820` chars/chunk on `ReguLens-VN`, `640` chars/chunk on English cross-domain), and strict post-hoc citation verification that drops any ungrounded reference and attaches official `source_url` *exclusively* from verified `data/legal_corpus.jsonl`.

## 3. Strict Evaluation & Reproducibility Protocol (`experiments/audited_v2/`)
- **Zero Test Leakage:** Planner thresholds and cues are validated exclusively on `Dev-30`; `Test-90` and `Holdout H01–H06` remain held-out.
- **Cold-Cache vs. Warm-Cache Separation:** Every retrieval method clears `_q_cache` before its cold pass and reports `retrieved_only` latency separately from `early_abstained_only`.
- **Audited Metric Guarantees (`tests/test_audited_metrics.py`, 6 hand-calculated tests):**
  - API failures (`valid=False`) are NEVER counted as valid abstentions (`api_error_rate` tracked explicitly).
  - False refusals on answerable questions are NEVER counted as faithful (`faithfulness=0`, `false_refusal_rate` tracked explicitly over answerable queries).
  - Cross-family blind judge (`openai/gpt-oss-120b`, randomized labels `A..J`, `max_tokens=900`, `100%` JSON parse verification).
