# Data status

Verified inventory at 2026-12-06 after recovery; counts are not permanent and must be regenerated.

| Artifact | Verified state | Safety status |
|---|---:|---|
| `data/survey/sources` | 41 PDF + 2 TXT, ~154.75 MB | Immutable source area |
| `data/survey/extracted` | 9 TXT, ~1.52 MB | Candidate extraction |
| `data/survey/extracted_32` | 32 OCR TXT, ~3.31 MB | Candidate/OCR draft, ignored by Git |
| `data/review/legal_clause_candidates.jsonl` | 5,713 | Candidate-only |
| `data/review/legal_clause_candidates_32.jsonl` | 11,061 | Candidate-only |
| `data/legal_corpus.jsonl` | 7 canonical rows; 0 full-gate eligible | URL/PDF/text/encoding checks pass; source-page gate is unresolved |
| `data/review/quarantined_legal_records.jsonl` | Existing quarantined test data | Excluded |
| `data/legal_documents` | 25 metadata JSON files | Metadata-only |
| `data/index/active.json` | Disabled | No production index active; v5 retained as non-activated artifact because source-page gate is unmet |
| `data/index/manifest.json` | Legacy 5,719 chunks | Historical; never activate |
| `data/survey/extracted/extraction_manifest.json` | 41 mapped entries | Reconciled |
| `data/survey/ocr_queue_manifest.json` | 1 actionable OCR/structure task + 41 review entries | Reconciled; review is not OCR |

## Incident

`VERIFIED BEFORE RECOVERY`: 5,713 candidate-derived rows had approved/effective fields; 1,104 lacked URLs; 5,718 had reported mojibake markers. `VERIFIED AFTER RECOVERY`: candidate rows are isolated, 7 canonical rows have no detected mojibake, and the expanded 74-artifact audit reports valid UTF-8 with zero conservative mojibake matches. Provenance reconciliation measured 12,165 candidate rows without `source_url`; all remain non-production.

## Recovery order

Completed: containment → manifest reconciliation → approved-record URL/PDF/text/encoding gate → staged BM25 build. Blocked before activation: mandatory source-page traceability. Remaining: source-page recovery, candidate human review, broader legal coverage, evaluation.
