# ReguLens VN Retrieval Evaluation Report

Run: `eval-audit-2026-12-06-v1`

## Status

The legal benchmark is **BLOCKED**. `data/legal_corpus.jsonl` fails the mandatory production gate: `IntegrityError: production corpus gate failed for D:\RAG\data\legal_corpus.jsonl: total=7 eligible=0 candidates=0 duplicates=0; record 1: missing source_page traceability; record 2: missing source_page traceability; record 3: missing source_page traceability; record 4: missing source_page traceability; record 5: missing source_page traceability`. The active index is also blocked: `IntegrityError: active index is disabled: active recovery snapshot lacks mandatory source_page traceability; no production index is activated`. No BM25, dense, hybrid, or LightRAG legal metric is reported.

## Dataset

`data/eval/legal_queries.jsonl` contains `9` queries. The requested 30 development / 90 test split is not present. No split, qrels, or case-study ground truth may be invented.

## Methods

- BM25: implemented in `src/retrieval.py`; legal benchmark NOT_RUN because corpus gate fails.
- Dense: implemented as optional Sentence-Transformers path; currently disabled/model availability not verified.
- Hybrid RRF: implemented in `src/retrieval.py`; legal benchmark NOT_RUN.
- LightRAG: external baseline NOT_RUN; dependency is not verified and no valid corpus is available.

## Smoke test boundary

`eval/run.py` can run on `data/corpus`, but that is a synthetic/demo corpus and is not a legal benchmark. Its output must not be used as ReguLens legal evidence or academic comparison.

## Case studies

The four case files preserve the requested queries and expected provision IDs. Actual Top-K, LLM output and citations are empty because running them against an invalid corpus would produce an unsupported result.

## Reproduction

```powershell
python scripts/validate_data.py --production
python scripts/run_evaluation_audit.py
python eval/benchmark_retrieval.py
python eval/run_legal.py
python -m pytest -q
```

See `results/run_manifest.json`, `results/retrieval/`, `results/performance/`, `results/case_studies/`, and `results/pipeline_diagram.md`.
