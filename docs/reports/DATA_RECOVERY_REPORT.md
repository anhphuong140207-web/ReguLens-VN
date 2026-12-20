# ReguLens VN data quality report

Generated: `2026-12-06T16:27:13.606849+00:00`

## Summary

| Metric | Value |
|---|---:|
| source_pdfs | 41 |
| ocr_drafts | 32 |
| candidate_records | 16774 |
| approved_field_records | 7 |
| quarantined_records | 1 |
| duplicate_groups_candidates | 0 |
| missing_page_candidate_records | 16774 |
| missing_source_url_candidate_records | 12165 |
| production_chunks | 0 |
| active_index | disabled_or_invalid:IntegrityError |
| dense | unavailable |
| disk_free_gb | 18.43 |

## Candidate artifacts

### `data\review\legal_clause_candidates.jsonl`

- Records: 5713
- Duplicate ID groups: 0
- Conflicting structural groups: 28
- Empty/whitespace: 0/0
- Missing page: 5713
- Mojibake records: 0

### `data\review\legal_clause_candidates_32.jsonl`

- Records: 11061
- Duplicate ID groups: 0
- Conflicting structural groups: 952
- Empty/whitespace: 0/0
- Missing page: 11061
- Mojibake records: 0

## Readiness

- Active index: `disabled_or_invalid:IntegrityError`
- Dense: `unavailable`
- Candidate leakage in corpus: `0`
- Quarantine leakage in corpus: `0`

