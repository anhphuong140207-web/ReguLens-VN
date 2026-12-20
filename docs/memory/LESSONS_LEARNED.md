# Lessons learned

## INC-001 — Candidate/approved state divergence

- Date: 2026-12-06
- Status: confirmed symptom; root cause still under investigation.
- Symptoms: 5,713 records are approved/effective in corpus while candidate manifest says candidate-only.
- Affected: corpus promotion, index, manifests.
- Failed approach: relying on one status field or corpus count.
- Prevention: independent candidate promotion gate, cross-file consistency checks, snapshot/index fingerprint validation.
- Regression test: planned in `DATA-001`/`DATA-002`.

## INC-002 — Manifest discovery mismatch

- Date: 2026-12-06
- Status: confirmed symptom; likely path/output contract mismatch.
- Symptoms: 41 `UNPROCESSED`, empty queue, but 9 extracted and 32 OCR candidate artifacts exist.
- Prevention: manifest generator must discover all configured output roots and test referenced files.
- Regression test: planned in `DATA-002`.

## INC-003 — Possible Vietnamese encoding corruption

- Date: 2026-12-06
- Status: suspected persistent corruption; byte-level audit required.
- Symptoms: mojibake markers in parsed records and documentation output.
- Prevention: explicit UTF-8 I/O, byte inspection, Unicode regression fixtures; no blind replacement.
- Regression test: planned in `DATA-003`.

## INC-004 — Unsafe index publication path

- Date: 2026-12-06
- Status: confirmed and fixed.
- Symptoms: legacy builder wrote root index files directly; a new build attempt lacked its source snapshot.
- Root cause: no source-snapshot dependency gate and no versioned active pointer.
- Fix: `build_retrieval_artifacts.py` validates source snapshot/checksum before staging; publication uses versioned directories and `active.json`; legacy `run_rag_pipeline.py` refuses in-place writes.
- Prevention: `validate_active_index()` and production readiness checks.
- Regression test: `test_active_index_missing_fails`; missing-snapshot build returned non-zero and did not activate.

## LESSON-004 — Mojibake detection must be sequence-aware

- Date: 2026-12-06
- Symptoms: broad marker detection created false positives for valid Vietnamese text and terminal rendering.
- Root cause: any `Ã`-like character was treated as corruption.
- Fix: regex requires UTF-8 continuation-byte-shaped sequences; audit reads raw bytes and nested JSON values.
- Prevention: never use blind global character replacement; keep audit read-only by default.
- Regression evidence: audit over 74 artifacts reports zero conservative matches.

## LESSON-005 — Avoid per-record source hashing in candidate audits

- Date: 2026-12-06
- Symptoms: candidate validation became slow when hashing the same PDF for every row.
- Root cause: repeated source-file hashing instead of inventory caching.
- Fix: structural candidate audit is separate from production validation; source inventory hashes each file once.
- Prevention: use source registries/inventories and streaming hashes.
