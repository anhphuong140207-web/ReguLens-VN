# Architecture memory

## Current and verified

1. `app.py` is the Streamlit presentation/orchestration layer.
2. `src/legal_corpus.py` loads JSONL and filters eligible review/validity states.
3. `src/retrieval.py` implements BM25, optional dense Sentence-Transformer retrieval, and hybrid reciprocal-rank fusion, with context expansion.
4. `src/analysis.py` performs optional provider-backed analysis, schema validation, and exact quote/citation checks.
5. `src/review_contract.py` validates evidence bundles and citation contracts.
6. `scripts/` contains ingest, OCR, candidate, review, validation, healthcheck, and index rebuild CLIs.
7. `eval/`, `data/eval/`, and `tests/` hold evaluation and regression infrastructure.

## Current data flow

```text
official PDF/text -> survey/raw -> extract/OCR -> data/review candidates
-> human provenance/effectiveness review -> data/legal_corpus.jsonl
-> validation -> data/index -> BM25/dense/hybrid -> analysis/citations -> app.py
```

The current repository violates this intended flow because 5,713 candidate-derived rows are present in the corpus with approved/effective fields. Treat this as a data incident, not as intended architecture.

## Proposed, not implemented

GraphRAG/knowledge graph, reranking, temporal relation graph, and SOTA comparison layers remain proposals. They require a clean frozen corpus and baseline measurements first.

## Failure handling and bottlenecks

BM25 is the lightweight default; dense loading may require large dependencies/model storage. Provider failures should preserve retrieval citations. Current highest-risk bottlenecks are data eligibility/provenance and stale index consistency, not model quality.
