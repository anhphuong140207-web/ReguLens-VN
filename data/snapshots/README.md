# Corpus snapshots

Snapshots are immutable/versioned outputs. Only a snapshot with a passing manifest and a matching `data/index/active.json` may feed production retrieval.

- `corpus_2026-12-06_core_recovered_v5` is the active recovery snapshot.
- `v1`–`v3` are preserved recovery-build lineage artifacts; `v5` is the current validated publication.
- Candidate/OCR records are not included. One provenance-only canonical row is retained in the source corpus but excluded from retrieval.

Build with `scripts/build_corpus_snapshot.py`; do not edit snapshot JSONL manually.
