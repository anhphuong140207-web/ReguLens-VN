# Persistent task registry

## MEM-001 — Bootstrap persistent project memory

- Priority: P0
- Status: COMPLETED
- Dependencies: none
- Objective: install discoverable memory instructions, artifacts, validator, status tool, and recovery handoff.
- Acceptance: required files exist; tools run; task/handoff references resolve; fresh-session static recovery performed.
- Files: `AGENTS.md`, `PLANS.md`, `docs/memory/`, `scripts/memory_check.py`, `scripts/memory_status.py`.
- Verification: `python scripts/memory_check.py`; `python scripts/memory_status.py`.
- Result: completed by this bootstrap; see session record.

## DATA-001 — Contain contaminated candidate data

- Priority: P0
- Status: COMPLETED
- Dependencies: MEM-001
- Objective: backup and separate 5,713 candidate-derived rows from approved corpus without deleting source evidence.
- Acceptance: corpus contains only explicitly verified rows; candidate files remain review-only; counts and hashes recorded; tests pass.
- Implementation: `data/legal_corpus.jsonl`, `data/review/`, `scripts/quarantine_unproven_legal_records.py`, validators.
- Verification: `python scripts/recover_corpus.py --apply`; backup/source SHA-256 matched; moved 5,713 candidate rows; retained 7 canonical rows.
- Blockers: requires deliberate data mutation and review of existing user changes.

## DATA-002 — Reconcile survey manifests

- Priority: P0
- Status: VERIFIED
- Dependencies: DATA-001
- Objective: make manifests represent `sources`, `extracted`, `extracted_32`, and review candidates.
- Acceptance: every source has one status, output reference, hash/page metadata, and no false empty queue.
- Implementation: `scripts/sync_survey_manifests.py`, survey manifests.
- Verification: `python scripts/sync_survey_manifests.py`; 41 source entries and 41 queue entries with resolving artifact references.

## DATA-003 — Byte-level encoding/provenance audit

- Priority: P0
- Status: IN_PROGRESS
- Dependencies: DATA-001
- Objective: distinguish terminal display from persistent mojibake and fill/flag missing provenance.
- Acceptance: original artifacts preserved; repairs are hashed and tested; 1,104 missing URLs are resolved or explicitly blocked.
- Verification: approved 7 canonical rows pass production gate; candidate rows remain unresolved.

## INDEX-001 — Rebuild clean snapshot/index

- Priority: P1
- Status: IMPLEMENTED
- Dependencies: DATA-001, DATA-002, approved-record gate
- Objective: build an index bound to a clean corpus snapshot.
- Acceptance: corpus/index fingerprint and count match; no candidate rows; dense status is truthful.
- Verification: v5 BM25 artifact built with 6 mapped chunks, but activation is intentionally disabled because `source_page` traceability is missing; production retrieval is fail-closed.

## EVAL-001 — Frozen retrieval/citation/efficiency baseline

- Priority: P1
- Status: PLANNED
- Dependencies: INDEX-001
- Objective: measure Recall@K, MRR, nDCG, citation metrics, temporal validity, latency, memory, and storage with reproducible config.
- Acceptance: frozen dataset/snapshot, commands, measured results, failures, and hardware recorded.
- Verification: no current measured baseline.

## RESEARCH-001 — GraphRAG/reranking study

- Priority: P2
- Status: BACKLOG
- Dependencies: EVAL-001
- Objective: compare graph/reranking methods against the clean baseline.
- Acceptance: sourced research and controlled local reproduction; no unverified SOTA claims.
- Verification: not started.

## DATA-004 — Source/OCR inventory and quality report

- Priority: P0
- Status: VERIFIED
- Dependencies: DATA-002
- Objective: inventory immutable PDFs, OCR drafts, provenance mappings, queue work, and aggregate quality without mutating legal text.
- Files: `scripts/build_source_inventory.py`, `scripts/build_ocr_inventory.py`, `scripts/reconcile_provenance.py`, `scripts/data_quality_report.py`, `data/manifests/`, `data/reports/`.
- Verification: 41/41 PDFs readable and hashed; 32/32 OCR drafts mapped; queue has 1 actionable OCR/structure task and 41 review tasks.
- Remaining: official URL and page-level mapping recovery requires verified source evidence/human review.

## DATA-005 — Page-aware provenance and text-quality recovery

- Priority: P0
- Status: IN_PROGRESS
- Dependencies: DATA-003, DATA-004
- Objective: preserve page boundaries, align canonical/candidate text to source pages, classify OCR/spelling risk, and prepare source review queues without auto-correction.
- Files: `scripts/build_page_text_store.py`, `scripts/align_page_provenance.py`, `scripts/audit_text_quality.py`, `scripts/analyze_structural_conflicts.py`, `scripts/build_text_quality_benchmark.py`, `data/manifests/page_text_store*`, `data/reports/page_alignment_report.json`, `data/reports/text_quality_report.json`, `data/reports/structural_conflicts_report.json`.
- Verification: 44 PDFs/2,393 pages cached; 16,781 records aligned; canonical verified page mappings 0/7; proposed 9,088; ambiguous 8; not found 2,395; 300 benchmark review items prepared with no fabricated ground truth; 980 structural conflict groups preserved for review.
- Blockers: canonical PDFs are scans with no text layer; OCR engine is unavailable locally; human/source verification required.

## DATA-006 — Safe text-quality benchmark

- Priority: P1
- Status: BLOCKED
- Dependencies: DATA-005
- Objective: build a verified 300–500 passage benchmark for OCR/spelling correction.
- Verification: deterministic queue of 300 candidate passages created; verified reference count is 0; CER/WER/correction metrics are NOT_MEASURED.
- Blocker: source/page verification is required before ground truth can be constructed.

## EVAL-002 — Retrieval evaluation audit

- Priority: P1
- Status: BLOCKED
- Dependencies: DATA-005, INDEX-001
- Objective: evaluate BM25, dense, hybrid RRF, and LightRAG only on a validated legal corpus with frozen qrels.
- Verification: `scripts/run_evaluation_audit.py` created `eval-audit-2026-12-06-v1`; 9 legal queries exist, requested 30/90 split is absent; corpus/index gates fail; Dense dependency and LightRAG dependency are unavailable; no legal retrieval metric is measured.
- Files: `results/run_manifest.json`, `results/embedding/metrics.csv`, `results/retrieval/metrics.csv`, `results/retrieval/predictions.jsonl`, `results/performance/latency.csv`, `results/case_studies/`, `results/evaluation_report.md`, `results/pipeline_diagram.md`.
- Blocker: canonical page provenance and validated corpus/index must pass before academic metrics are valid.

## BENCH-001 — 10-step data-driven technical RAG benchmark and architecture decision log

- Priority: P1
- Status: COMPLETED
- Dependencies: DATA-004, DATA-005 (read-only technical benchmark; does not bypass production gates)
- Objective: benchmark Ingestion/OCR, Normalization/Dedup, Chunking, Embedding, Vector DB/RBAC, Retrieval, Reranking, Grounded Prompting, E2E evaluation, and Deployment on local 4.2 GB RAM hardware and document all 4-beat decisions.
- Files: `RAG_BENCHMARK_DECISIONS.md`, `scripts/benchmarks/step1_ingestion.py`, `scripts/benchmarks/step2_normalization.py`, `scripts/benchmarks/step3_chunking.py`, `scripts/benchmarks/step4_embedding.py`, `scripts/benchmarks/step5_vectordb_rbac.py`, `scripts/benchmarks/step6_7_retrieval_rerank.py`, `scripts/benchmarks/step8_9_llm_e2e.py`.
- Verification: all 7 benchmark scripts executed in `.venv`; outputs saved under `results/benchmarks/`; `.venv\Scripts\python.exe -m pytest -q` (`65 passed, 6 skipped`); `scripts/production_readiness.py` confirms fail-closed production gates remain intact.
- Result: completed; production legal readiness remains honestly `BLOCKED` pending `DATA-005` canonical `source_page` inspection and human legal review.
