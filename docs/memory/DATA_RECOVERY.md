# Data recovery incident register

Verified on 2026-12-06. Historical figures from the incident report are marked `REPORTED`; current figures are generated from repository artifacts.

| Bug | Verified finding | Implemented control | Status/blocker |
|---|---|---|---|
| DATA-001 candidate merge | Original corpus had 5,720 rows; recovery retained 7 canonical rows and isolated 5,713 candidate rows. Backup SHA-256 matches original. | `recover_corpus.py`, eligibility gate, production loader/index gate, regression tests. | FIXED for containment; human approval still required for candidates. |
| DATA-002 encoding | 74 artifacts audited as UTF-8; conservative detector reports 0 mojibake matches. OCR recognition errors remain separate quality issues. | `audit_encoding.py`; no blind mutation; source hashes preserved. | PARTIALLY_FIXED: OCR text quality requires review. |
| DATA-003 provenance | 16,774 candidate records audited; 12,165 lack `source_url`; 0 registry identity/URL matches were promoted. Canonical records lack `source_page`. | `reconcile_provenance.py`; mandatory source URL/hash/page gate. | BLOCKED pending verified source/page evidence. |
| DATA-004 manifests | 41 PDFs mapped; 1 actionable OCR/structure queue task and 41 separate review tasks. | `sync_survey_manifests.py` with explicit extraction/review states. | FIXED for reconciliation; mappings with ambiguity remain reported. |
| DATA-005/006 OCR | 32/32 OCR drafts map to source PDFs and are inventoried; metadata not inferable remains unknown. | `build_ocr_inventory.py`; candidate-only isolation. | PARTIALLY_FIXED: page/structure review remains. |
| DATA-007 structure | At least one appendix/table-like source is flagged for structure repair; no article ID is fabricated by production gates. | Structural status and OCR queue separation. | BLOCKED pending source-level review. |
| DATA-008/009 quality | Candidate duplicate IDs currently 0 in aggregate report; missing page traceability is 16,774 candidate rows. | Quality report and strict chunk/reference checks. | PARTIALLY_FIXED. |
| DATA-010 sources | 41 PDFs readable and SHA-256 inventoried; originals untouched. | `build_source_inventory.py`. | VERIFIED. |
| DATA-011/012/013 metadata | 25 legal document JSON records remain metadata-only; validity/category are not promoted to evidence without review. | Eligibility gate and explicit non-production status. | BLOCKED for legal publication. |
| DATA-014/015/016 retrieval | Active index is disabled; v5 BM25 is non-activated; dense is unavailable/disabled; quarantine is excluded. | Versioned staging/publish builders and loader checks. | FIXED for fail-closed containment; activation blocked by page gate. |
| DATA-017/018 governance | Central validator reports PASS/WARNING/ERROR/BLOCKED; no approval is fabricated. | `validate_data.py`, review-ready classification, approval hash checks. | PARTIALLY_FIXED: human review not performed. |
| DATA-019 resources | Latest free space is C: ~0.21 GiB and D: ~18.48 GiB. No large model/OCR rebuild run. | Streaming hashes, staging, D: preference documented. | BLOCKED for storage-heavy work on C:. |
| DATA-020 report | Machine-readable and human-readable reports generated from artifacts. | `data_quality_report.py`. | VERIFIED. |

## Recovery artifacts

- Backup: `data/review/backups/corpus-recovery-2026-12-06/legal_corpus.jsonl`
- Snapshot lineage: `data/snapshots/`
- Source/OCR inventories: `data/manifests/`
- Reports: `data/reports/` and `docs/reports/DATA_RECOVERY_REPORT.md`
- Active index pointer: `data/index/active.json` (disabled intentionally)

No legal candidate was approved in this recovery. The next safe operation is to recover page-level provenance for the seven retained records from the immutable PDFs, with a human-verifiable audit trail, then rerun the production gate.

## DATA-005 checkpoint

- Page cache: 44 PDFs and 2,393 page records, source page base one, PDF page index base zero.
- Canonical alignment: 0/7 verified; all seven are `PAGE_NOT_FOUND` because the referenced raw PDFs are scans without a usable text layer and no OCR engine is installed locally.
- Candidate alignment: 5,290 verified against PDF text-layer pages, 9,088 proposed from existing OCR page markers, 8 ambiguous, 2,395 not found. Proposed mappings are review evidence only and were not written into production corpus.
- Text quality: 16,781 records audited; 5,086 suspected correction records; 0 confirmed or source-verified corrections.
- Structural quality: 980 conflict groups and 162 duplicate extraction groups; no automatic merge.
- Benchmark: 300 review samples prepared; 0 verified ground-truth passages; metrics remain not measured.
- External URL work: official metadata matches were recorded for 12/2022/NĐ-CP, 274/2025/NĐ-CP, 15/2026/VBHN-NĐ-BYT, and 283/2026/NĐ-CP in `data/reports/source_url_recovery_report.json`. They remain pending local PDF hash/version comparison and were not propagated to candidates.
