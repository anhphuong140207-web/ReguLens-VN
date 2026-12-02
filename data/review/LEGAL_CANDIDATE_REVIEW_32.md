# Legal clause candidates from the remaining 32 PDFs

The OCR drafts are stored separately in `data/survey/extracted_32`.
The structured output is `legal_clause_candidates_32.jsonl` and contains
11,061 candidate records from all 32 PDFs. Records are marked
`needs_human_verification` and `candidate_only`; they are not approved legal
evidence and are not merged into `legal_clause_candidates.jsonl`.

Use each record's `source_pdf`, `locator`, and `raw_text` to compare it with the
official PDF in `data/survey/sources`. One appendix had no reliable article
markers in OCR and is represented by a page-level fallback record.
