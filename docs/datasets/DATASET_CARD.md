# ReguLens VN — Dataset Card (English)

> **Governance Status (`VERIFIED`):** Every dataset below is validated automatically via [tests/test_dataset_and_resource_validation.py](../../tests/test_dataset_and_resource_validation.py) (`100%` UTF-8 Unicode NFC, `0` mojibake, `0` duplicate IDs, `0` dev/test leakage). Production and research corpora are strictly separated.

## 1. Inventory of Datasets

| Dataset / Artifact | Path | Role & Status | Size | Language | License / Redistribution |
|---|---|---|---|---|---|
| **ReguLens-VN-120 Golden QA** | `Datasat_in_my_RAG/golden_qa.json` | Research evaluation (`Dev-30` + `Test-90`) — `VERIFIED` | 120 Qs (`82` SH, `26` MH, `12` OOS) | Vietnamese | MIT (original annotations) |
| **Research Benchmark Corpus** | `results/benchmarks/paper_regulens_corpus.jsonl` | Non-production retrieval & E2E benchmark — `VERIFIED` | 250 article-level chunks (15 target BLLĐ 2019 / NĐ 145/2020 + 235 distractors) | Vietnamese | Public-domain statutory text (Art. 15 VN IP Law) |
| **Compliance 15+6 Verification Suite** | `tests/{fast,balanced,deep,holdout}/`, `ground_truth.json` | FAST/BALANCED/DEEP + Holdout QA — `VERIFIED` | 15 primary (`6` FAST, `6` BALANCED, `3` DEEP = 12 sub-queries) + 6 holdout | Vietnamese | MIT |
| **Canonical Production Corpus** | `data/legal_corpus.jsonl` | Production evidence store — **`BLOCKED` (`DATA-005`)** | 7 canonical rows (`7/7` HTTPS `source_url`, `0/7` `source_page`) | Vietnamese | Public-domain statutory text |
| **Review & OCR Candidates** | `data/review/` | Human-review quarantine (never production) | `5,713` + `11,061` candidate rows | Vietnamese | Isolated review queue |
| **External Cross-Domain Benchmarks** | *Not redistributed* (`experiments/external_datasets/` gitignored) | Cross-domain SOTA generalization (`LiHuaWorld`, `MultiHop-RAG`, `2WikiMultiHopQA`) | `442` / `400` / `400` chunks (`149` / `120` / `120` unique ret Qs) | English | Upstream licenses — acquire separately |
| **Hybrid-SQuAD (RAP-RAG exact split)** | *Unavailable upstream* | Marked **`BLOCKED_DATASET_UNAVAILABLE`** | — | English | `semantic-systems/hysqa` lacks test answers & external KG |

## 2. ReguLens-VN-120 Split & Leakage Audit

| Split | Single-Hop | Multi-Hop | Out-of-Scope | Total | Exact Overlap (`Dev ∩ Test`) | Non-NFC Rows | Missing Gold Articles |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Dev-30`** *(tuning only)* | 25 | 2 | 3 | **30** | **0** | **0** | **0** |
| **`Test-90`** *(held-out)* | 57 | 24 | 9 | **90** | **0** | **0** | **0** |
| **Total** | **82** | **26** | **12** | **120** | **0** | **0** | **0** |

### Known Label/Corpus Audit Disclosure
- **`TEST_C4_009`** (*"Cách tính tiền lương làm thêm giờ ban đêm đầy đủ theo pháp luật hiện hành thế nào?"*) is labeled `out_of_scope` in `golden_qa.json`, yet distractor chunk `ND145:57` in `paper_regulens_corpus.jsonl` contains the night-overtime wage formula. This discrepancy is preserved untouched and documented transparently in [AUDITED_BENCHMARK_REPORT.md](../../experiments/audited_v2/AUDITED_BENCHMARK_REPORT.md) rather than mutating test labels.

## 3. Schema Definitions

### `Datasat_in_my_RAG/golden_qa.json` (item schema)
```json
{
  "qid": "TEST_C2_005",
  "split": "test",
  "category": "C2",
  "hop_type": "multi_hop",
  "question": "...",
  "gold_articles": ["BLLD:113", "ND145:66"],
  "expected_rubric": "..."
}
```

### `results/benchmarks/paper_regulens_corpus.jsonl` (chunk schema)
```json
{
  "chunk_id": "BLLD_2019::ART-025",
  "document_id": "BLLD_2019",
  "article_key": "BLLD:25",
  "article_number": 25,
  "locator": "Điều 25 Bộ luật Lao động 2019",
  "text": "...",
  "related_ids": ["BLLD_2019::ART-024", "BLLD_2019::ART-026", "BLLD_2019::ART-027"]
}
```

## 4. Production Governance vs. Research Corpus (`DATA-005`)
- `data/legal_corpus.jsonl` passes source URL (`https://`), PDF SHA-256, text SHA-256, UTF-8, and duplicate checks, but all 7 canonical scan-PDF records lack mandatory `source_page` traceability (`PAGE_NOT_FOUND` on image-only scans). Consequently, `src/integrity.py` keeps the production index **fail-closed (`BLOCKED`)**.
- No candidate record or OCR draft is ever promoted automatically without explicit human legal verification.

## 5. External Benchmark Acquisition Instructions (Non-Redistributed)
To reproduce the 4-dataset cross-domain benchmarks (`experiments/audited_v2/run_full_audited_benchmark.py`), place upstream datasets under `experiments/external_datasets/` (excluded from Git via `.gitignore`):
1. **LiHuaWorld:** Download `extracted/*.txt` and `query_set.json` from the official `HKUDS/MiniRAG` repository into `experiments/external_datasets/LiHuaWorld/`.
2. **MultiHop-RAG & 2WikiMultiHopQA:** Obtain `data_multihoprag_chunks*.json` and `data_2wikimultihopqa*.json` from upstream benchmark releases (`KennyCaty/NeuroPath` / original authors) into `experiments/external_datasets/NeuroPath_RAP_RAG/`.
3. Run `uv run pytest tests/test_dataset_and_resource_validation.py -v` to verify local dataset integrity before benchmarking.
