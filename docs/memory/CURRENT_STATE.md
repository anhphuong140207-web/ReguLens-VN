# Current state

Last verified: 2026-12-11, 10-step technical RAG benchmark suite (`RAG_BENCHMARK_DECISIONS.md`) and verification gates.

## Implementation stage

`VERIFIED`: working RAG/demo pipeline with Streamlit UI, JSONL corpus loading/filtering, BM25 retrieval, optional Sentence-Transformer dense retrieval, hybrid RRF, context expansion, optional providers, analysis schema, citation validation, OCR/extraction/review scripts, tests, and small evaluation scripts.

`NOT VERIFIED/NOT IMPLEMENTED`: GraphRAG, legal knowledge graph construction, reranker, production deployment, and a clean current-law corpus.

## Data and index state

`VERIFIED BEFORE RECOVERY`: `data/legal_corpus.jsonl` had 5,720 records; 5,713 candidate-derived rows were marked `approved/effective`, 1,104 lacked `source_url`, and 5,718 showed mojibake markers. A checksum-verified backup is at `data/review/backups/corpus-recovery-2026-12-06/`.

`VERIFIED AFTER RECOVERY`: `data/legal_corpus.jsonl` has 7 canonical records; all pass source URL/PDF hash/text hash/UTF-8/duplicate gates, but all lack mandatory `source_page`, so zero pass the full production gate. 1 is `provenance_only`; candidate rows remain isolated in `data/review/recovered_candidates_2026-12-06.jsonl` and original review artifacts.

`VERIFIED AFTER RECONCILIATION`: 41 source PDFs are represented in extraction manifest; queue has 1 actionable OCR/structure task plus 41 separate human-review entries. Candidate files contain 5,713 + 11,061 records. Source inventory has 41 readable PDFs with hashes; OCR inventory maps all 32 OCR drafts to PDFs. Page-aware cache contains 44 PDFs and 2,393 pages; 7 canonical mappings are all `PAGE_NOT_FOUND` because their scan PDFs have no text layer. Candidate alignment reports 5,290 text-layer verified mappings, 9,088 OCR-proposed mappings, 8 ambiguous, and 2,395 not found; proposed mappings are not applied to production records. Text audit covers 16,781 records with 5,086 review-required correction candidates and 0 confirmed/source-verified corrections. Structural analysis reports 980 conflict groups and 162 duplicate extraction groups. Provenance audit finds 12,165 candidate records without `source_url`; no candidate URL was promoted. A v5 BM25 artifact was built in a published versioned directory, but `data/index/active.json` is explicitly `disabled` because mandatory `source_page` traceability is absent. No production index is active; dense is disabled. Root `data/index/manifest.json` remains historical and is not active.

## Tests and benchmarks

Test suites exist under `tests/`; latest full run (`2026-12-20`, `uv run pytest -q`): `97 passed, 6 skipped` (65 existing regression tests + 21 `FAST/BALANCED/DEEP/HOLDOUT` adaptive RAG tests + 6 hand-calculated audited metrics unit tests + 5 dataset/Unicode NFC/RAM tests in `tests/test_dataset_and_resource_validation.py`; strict production-corpus tests remain skipped because `source_page` traceability is missing). Toolchain (`uv 0.13.15` + `pyproject.toml` + `uv.lock` + `torch 2.16.0+cpu`, `basedpyright 1.40.2`: `0 errors, 0 warnings, 0 notes`, `ruff 0.17.8`: `All checks passed!`) and full open-source standardization (MIT `LICENSE`, `.github/workflows/ci.yml`, bilingual `README.md`/`README.vi.md`, `AGENTS.md`, `CITATION.cff`, `docs/{architecture,methodology,datasets,experiments,file_registry}/` covering 421 files, `PROJECT_STANDARDIZATION_REPORT.md`, backup branch `backup/pre-standardization-2026-12-20`, `0/424` secret hits, clean logical commits ready for `git push -u regulens data:main`) are completed and verified. Production legal corpus/index gates remain fail-closed (`BLOCKED`, `DATA-005`).

## Production readiness and blockers

`BLOCKED`: legal production use. Candidate contamination is contained, but legal review/coverage remains insufficient; dense retrieval is disabled and no frozen SOTA benchmark has been run.

## Active task

`MEM-001` — bootstrap persistent project memory — COMPLETED. Active technical task is `DATA-003`: recover verified source-page/provenance mappings before any index activation.

## Git reference

Branch `data`, HEAD `a6f34dd`. Pre-existing worktree changes are preserved alongside new technical benchmark scripts (`scripts/benchmarks/`), reports (`results/benchmarks/`), and `RAG_BENCHMARK_DECISIONS.md`. Latest measured resources (`2026-12-11`): RAM 4.20 GB total (no GPU), C: ~2.71 GiB free, D: ~16.24 GiB free; no large model/OCR download was performed.
