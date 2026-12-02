# ReguLens VN — Project Data & Change Log

This file is the human-maintained record for the ReguLens VN corpus and experiments. Update it whenever a source, corpus snapshot, extraction rule, model, evaluation set, or project decision changes.

## 1. Project identity

| Field | Value |
|---|---|
| Project | ReguLens VN |
| Purpose | Evidence-grounded review of Vietnamese employment policies |
| Current branch | `data` |
| Current corpus snapshot | `corpus_2026-10-05` |
| Reference date | `2026-10-05` |
| Current MVP topics | Trial employment, overtime, annual leave |
| Legal status | Research/demo only; not legal advice |
| Data policy | No real employee records or secrets in Git |

## 2. Source registry

Use one row per legal document. Do not mark a source `approved` until the official text, effective status, amendments, and hash have been checked.

| document_id | document_number | title | authority | official_url | official_pdf_url | effective_date | legal_status | scope | review_state | verification_date | snapshot_id | text_hash |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `labor_code_2019` | `45/2019/QH14` | Bộ luật Lao động | Quốc hội | https://vanban.chinhphu.vn/?docid=198540&pageid=27160 | TBD | 2021-01-01 | `needs_verification` | Core: contracts, trial, pay, hours, leave | `candidate` | 2026-10-05 | `corpus_2026-10-05` | TBD |
| `labor_code_consolidated_2026` | `18/VBHN-VPQH` | Văn bản hợp nhất Bộ luật Lao động | Văn phòng Quốc hội | https://vanban.chinhphu.vn/?classid=2629&docid=217002&pageid=27160 | TBD | 2026-02-12 | `needs_verification` | Core reference text | `candidate` | 2026-10-05 | `corpus_2026-10-05` | TBD |
| `labor_decree_145_2020` | `145/2020/NĐ-CP` | Quy định chi tiết và hướng dẫn thi hành một số điều của Bộ luật Lao động | Chính phủ | https://vanban.chinhphu.vn/?classid=1&docid=201967&pageid=27160 | TBD | 2021-02-01 | `needs_verification` | Core: labor conditions and relations | `candidate` | 2026-10-05 | `corpus_2026-10-05` | TBD |
| `minimum_wage_293_2025` | `293/2025/NĐ-CP` | Mức lương tối thiểu | Chính phủ | https://vanban.chinhphu.vn/?docid=215832&pageid=27160 | TBD | 2026-01-01 | `needs_verification` | Add only if salary review is in scope | `candidate` | 2026-10-05 | `corpus_2026-10-05` | TBD |
| `foreign_workers_219_2025` | `219/2025/NĐ-CP` | Người lao động nước ngoài làm việc tại Việt Nam | Chính phủ | https://vanban.chinhphu.vn/?docid=214840&pageid=27160 | TBD | 2025-08-07 | `needs_verification` | Extended: foreign workers | `candidate` | 2026-10-05 | `corpus_2026-10-05` | TBD |
| `penalties_283_2026` | `283/2026/NĐ-CP` | Xử phạt vi phạm hành chính trong lĩnh vực lao động | Chính phủ | https://vanban.chinhphu.vn/?docid=218871&pageid=27160&typegroupid=4 | TBD | 2026-09-10 | `needs_verification` | Extended: penalties; not MVP | `candidate` | 2026-10-05 | `corpus_2026-10-05` | TBD |
| `overseas_workers_amendment_372_2025` | `372/2025/NĐ-CP` | Sửa đổi Nghị định 112/2021/NĐ-CP | Chính phủ | https://vanban.chinhphu.vn/?classid=1&docid=216433&pageid=27160 | TBD | 2026-01-01 | `needs_verification` | Required when overseas-worker scope is enabled | `candidate` | 2026-10-05 | `corpus_2026-10-05` | TBD |

## 3. Required metadata for every extracted chunk

```yaml
chunk_id: "labor_code_consolidated_2026::Article-35::Clause-1"
document_id: "labor_code_consolidated_2026"
document_number: "18/VBHN-VPQH"
document_title: "Văn bản hợp nhất Bộ luật Lao động"
document_type: "consolidated_text"
issuing_authority: "Văn phòng Quốc hội"
reference_date: "2026-10-05"
legal_status: "needs_verification"
locator: "Điều 35, Khoản 1"
parent_ids: []
related_ids: []
source_url: "https://vanban.chinhphu.vn/..."
official_pdf_url: "TBD"
raw_text_hash: "sha256:TBD"
review_state: "candidate"
annotator: "TBD"
verification_date: "TBD"
snapshot_id: "corpus_2026-10-05"
```

## 4. Corpus decisions

| Date | Decision | Reason | Impact |
|---|---|---|---|
| 2026-10-05 | Start with the Core corpus | Keep the 10-week MVP reproducible and auditable | Trial/overtime/leave first; extended topics are deferred |
| 2026-10-05 | Keep synthetic demo corpus separate from legal corpus | Prevent unverified text from becoming legal evidence | Synthetic chunks may test software but cannot support legal claims |
| 2026-10-05 | Preserve current and historical status separately | Avoid retrieving repealed or replaced text as current law | Every snapshot requires a reference date |

## 5. Change log

Record every material data change. Never overwrite a prior entry; append a new row.

| Date | Change ID | Area | Before | After | Files/URLs | Reason | Verified by |
|---|---|---|---|---|---|---|---|
| 2026-10-05 | `DATA-001` | Initial registry | No registry | Added candidate source registry and metadata template | This file; survey PDF | Establish provenance before extraction | Codex |
| 2026-10-06 | `DATA-002` | Legal research validation | Survey catalogue only | Added official-source validation and expanded 14-domain map | `LEGAL_RESEARCH_VALIDATION.md` | Validate the survey and prevent a flat, incomplete labour corpus | Codex |
| 2026-10-06 | `DATA-003` | Machine-readable preparation | Markdown-only notes | Added `source_registry.json`, `corpus_manifest.json`, and core extraction plan | `data/source_registry.json`; `data/corpus_manifest.json`; `data/corpus/CORE_EXTRACTION_PLAN.md` | Make corpus preparation reproducible before exact-text extraction | Codex |
| 2026-10-06 | `DATA-004` | Survey document inventory | 14-source registry | Generated separate metadata JSON files for all 25 survey-listed documents | `data/legal_documents/*.json` | Ensure no law/decree listed in the survey is omitted from the data plan | Codex |
| 2026-11-07 | `DATA-005` | OCR inventory and evidence hygiene | Stale OCR/queue manifests and one unproven approved test record | Rebuilt manifests from 41 source PDFs, quarantined the test record, and kept only 7 provenance-valid approved records in `data/legal_corpus.jsonl` | `scripts/sync_survey_manifests.py`; `scripts/quarantine_unproven_legal_records.py`; `data/review/quarantined_legal_records.jsonl` | Prevent draft OCR and test content from being treated as current legal evidence | Codex |

## 6. Extraction and review log

| Date | Source | Sections extracted | Sections excluded | Review result | Follow-up |
|---|---|---|---|---|---|
| TBD | `18/VBHN-VPQH` | TBD | TBD | Not started | Download official text and verify amendments |
| TBD | `145/2020/NĐ-CP` | TBD | TBD | Not started | Check current amendments and effective provisions |

## 7. Experiment log

| Date | Corpus snapshot | Query set | Retriever/model | K | Hit@K | MRR@K | Latency | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| 2026-10-05 | `demo_v0` | Starter queries | BM25 | 5 | 1.00 on supported queries | 0.50 | ~0.2 ms | Synthetic corpus only; not a legal result |
| 2026-10-05 | `demo_v0` | Starter queries | Dense | 5 | Not run | Not run | Not run | Sentence Transformers model not installed |
| 2026-10-05 | `demo_v0` | Starter queries | Hybrid | 5 | 1.00 on supported queries | 0.50 | ~0.2 ms | Falls back to lexical results when dense is unavailable |

## 8. Open issues

- [ ] Download and hash official files for every Core source.
- [ ] Verify current amendment and repeal relationships.
- [ ] Extract article/paragraph-level Markdown from the Core sources.
- [ ] Add `source_registry.json` generated from the reviewed rows above.
- [ ] Create independent dev/test qrels from manually reviewed policy cases.
- [ ] Install and benchmark the selected Vietnamese-capable dense model.
- [ ] Add tests that reject citations to `candidate`, `repealed`, or `unknown` sources for current-law answers.
- [ ] Download and hash official source files, then extract exact article-level Markdown.
- [ ] Create `corpus_2026-10-06_core_v1` after article-level review.

## 9. Update protocol

When changing project data:

1. Create or select a new `snapshot_id`.
2. Add or update the source-registry row; do not delete the old record.
3. Record the official URL, download date, reference date, and SHA-256 hash.
4. Record amendments, replacements, and effective dates.
5. Extract text without silently changing wording; preserve article locators.
6. Update the change log and extraction log.
7. Run validation and evaluation against the new snapshot.
8. Commit the file and generated corpus changes together.
