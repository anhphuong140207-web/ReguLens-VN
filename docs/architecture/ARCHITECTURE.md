# ReguLens VN — System Architecture (English)

ReguLens VN is a CPU-only, low-RAM (~4.2 GB) **Vietnamese Labour-Law Adaptive GraphRAG** framework designed around three core engineering guarantees:
1. **Fail-Closed Corpus Governance (`src/integrity.py`)** — immutable source PDFs, explicit human legal review, verified provenance (`source_url`, SHA-256, `source_page`).
2. **4-Action Adaptive Complexity Routing (`src/adaptive_rag.py`, `experiments/audited_v2/engine.py`)** — zero-cost early abstention for out-of-scope queries, fast lexical locator lookup, balanced hybrid search, and deep multi-hop decomposition + statutory graph expansion.
3. **Strict Citation Grounding & Multi-Provider Fallback (`src/providers/llm_router.py`, `src/review_contract.py`)** — closed-world clause auditing with post-hoc citation verification (`0%` hallucinated legal references on the 15+6 compliance suite).

---

## 1. Overall System Architecture

```mermaid
flowchart TD
    User["User / Policy Document / Query"] --> UI["Streamlit UI (app.py) or Python API"]
    UI --> Scope["Stage 0: Intent-First Legal Scope Gate<br/>(classify_legal_scope)"]
    Scope -->|"Out of Scope"| EarlyAbs["FAST Path: Early Abstention<br/>(0 ms retrieval, 0 LLM calls, 0 citations)"]
    Scope -->|"In Scope"| Decomp["Structural Query Decomposition<br/>(Single-Query vs. DEEP Multi-Query)"]
    Decomp --> Planner["4-Action Adaptive Complexity Planner"]
    Planner -->|"fast_single_hop_locator"| FastLoc["BM25 + Explicit Article Locator Boost"]
    Planner -->|"balanced_hybrid"| BalHyb["Weighted Hybrid (0.55 BM25 + 0.45 Dense)<br/>+ Legal Synonym Expansion"]
    Planner -->|"deep_multi_hop"| DeepMH["Sub-Query Decomposition + Multi-Evidence Hybrid<br/>+ Statutory Cross-Provision Graph (BLLD <-> ND145)"]
    FastLoc --> Pack["Query-Aware Equal-Budget Context Assembly"]
    BalHyb --> Pack
    DeepMH --> Pack
    Pack --> Router["Multi-Provider LLM Router<br/>(Groq -> Kaggle Proxy -> Gemini, temp=0)"]
    Router --> Verify["Strict Post-Hoc Citation & Schema Verifier<br/>(Enrich verified source_url only)"]
    Verify --> Report["7-Part Structured Legal Compliance Output"]
```

---

## 2. Retrieval & Statutory Graph Pipeline

```mermaid
flowchart LR
    Q["Normalized NFC Query"] --> Syn["Vietnamese Legal Synonym Expansion"]
    Syn --> BM25["BM25Okapi Lexical Scorer"]
    Syn --> Dense["Dense Encoder<br/>(MiniLM-L12-v2 or Pure-NumPy TF-IDF+SVD-192)"]
    BM25 --> Fuse["Min-Max Weighted Fusion (0.55 BM25 + 0.45 Dense)"]
    Dense --> Fuse
    Fuse --> Loc["Explicit Article / Decree Locator Boost<br/>(Điều N / Nghị định 145)"]
    Loc --> Seeds["Top-2 Seed Provisions"]
    Seeds --> Graph["Statutory Cross-Provision Graph (NetworkX)<br/>BLLD:24-27, 105-108, 113-114 <-> ND145:55-67"]
    Graph --> Dedup["Deduplicated Top-K Evidence Bundle"]
```

---

## 3. Adaptive Complexity Planner Decision Flow

```mermaid
flowchart TD
    In["Incoming Query"] --> CheckScope{"Intent-First Scope Check<br/>(Non-legal intent or Non-MVP domain?)"}
    CheckScope -->|"Yes"| R1["Action 1: early_abstain<br/>(~0.01-0.04 ms, 0 LLM tokens)"]
    CheckScope -->|"No"| CheckMH{"Multi-hop / Synthesis / Multi-article cues?"}
    CheckMH -->|"Yes"| R4["Action 4: deep_multi_hop<br/>(Query Decomposition + Multi-Evidence + Graph)"]
    CheckMH -->|"No"| CheckLoc{"Explicit Statutory Locator<br/>(Điều N / Khoản M)?"}
    CheckLoc -->|"Yes"| R2["Action 2: fast_single_hop_locator<br/>(BM25 + Locator fast path, ~2.5 ms cold)"]
    CheckLoc -->|"No"| R3["Action 3: balanced_hybrid<br/>(Weighted Hybrid + Statutory Graph)"]
```

---

## 4. Data Ingestion & Fail-Closed Provenance Flow

```mermaid
flowchart LR
    PDF["Official Legal PDFs<br/>(Immutable Source Artifacts)"] --> Extract["Text / OCR Extraction<br/>(PyMuPDF / RapidOCR / Docling)"]
    Extract --> Cand["data/review/*_candidates.jsonl<br/>(Quarantined Candidates)"]
    Cand --> Audit["Integrity, Mojibake & Page Alignment Audits"]
    Audit --> Human{"Explicit Human Legal Review<br/>& Verified source_page?"}
    Human -->|"No (Current: DATA-005)"| Blocked["Production Index DISABLED<br/>(Fail-Closed Gate in src/integrity.py)"]
    Human -->|"Yes"| Prod["data/legal_corpus.jsonl<br/>(Approved Effective Evidence)"]
    Prod --> Idx["Versioned Snapshot & Index Manifest"]
```

---

## 5. Audited Evaluation & Blind-Judge Workflow

```mermaid
flowchart LR
    Split["Frozen Datasets<br/>(Dev-30 tuning / Test-90 held-out / 3 EN SOTA)"] --> RetBench["Isolated Cold-Cache & Warm-Cache Retrieval<br/>(Clear _q_cache per method)"]
    RetBench --> RetMet["Retrieval Metrics<br/>(R@1/3/5/10, Hit@K, MRR, FullCov, Cold/Warm P50/P95)"]
    RetBench --> Parity["Strict-Parity Prompt Builder<br/>(Equal per-chunk budget, temp=0, single fixed LLM)"]
    Parity --> Gen["Fixed Generator Backbone<br/>(Zero silent fallback, API errors != abstention)"]
    Gen --> Judge["Cross-Family Blind Judge<br/>(Anonymized A..J, 100% parsed JSON)"]
    Judge --> Metrics["Unit-Tested Metrics Engine<br/>(Accuracy, CI95, False Refusal, True Faithfulness, Hallucination)"]
```

---

## 6. Original Contributions vs. Standard External Techniques

| Layer | Original ReguLens VN Contribution | Standard External Techniques Reused |
|---|---|---|
| **Governance** | Fail-closed `src/integrity.py` provenance gate (`source_url`, PDF SHA-256, `source_page`, review vs. validity separation) | SHA-256 hashing, JSONL manifests, PyPDF |
| **Scope & Routing** | Intent-first Vietnamese legal Scope Gate (`classify_legal_scope`) + 4-action Adaptive Complexity Planner (`early_abstain`, `fast_single_hop_locator`, `balanced_hybrid`, `deep_multi_hop`) | Deterministic regex/rule routing, query decomposition inspired by adaptive RAG literature |
| **Retrieval & Graph** | Vietnamese statutory chapter & cross-decree citation graph (`BLLD <-> ND145`) + legal synonym/locator boost + low-RAM pure-NumPy `TF-IDF+SVD-192` automatic fallback | `BM25Okapi`, `paraphrase-multilingual-MiniLM-L12-v2`, `NetworkX`, RRF |
| **Verification** | Closed-World Clause Audit prompt + strict post-hoc citation verifier + verified-only `source_url` enrichment + unit-tested strict faithfulness/false-refusal metrics engine | OpenAI-compatible Groq API, Google GenAI SDK, Kaggle Model Proxy, Streamlit |
