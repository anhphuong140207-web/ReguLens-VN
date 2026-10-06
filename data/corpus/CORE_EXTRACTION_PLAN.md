# Core corpus extraction plan

This directory will contain exact article-level Markdown extracted from official source files. The current repository contains metadata preparation only; no summary in this file is legal evidence.

## Target source order

1. `18/VBHN-VPQH` — current consolidated reading reference.
2. `45/2019/QH14` — original-law provenance and amendment relationship.
3. `145/2020/NĐ-CP` — detailed labour conditions and labour relations.
4. `293/2025/NĐ-CP` — add only when salary review is explicitly enabled.

## Required Markdown format

```markdown
# Điều 35 — Sửa đổi, bổ sung, chấm dứt hợp đồng lao động

> document_id: labor_code_consolidated_2026
> document_number: 18/VBHN-VPQH
> locator: Điều 35, Khoản 1, Điểm a
> source_page_url: https://vanban.chinhphu.vn/...
> official_pdf_url: ...
> reference_date: 2026-10-05
> legal_status: current_reference_candidate
> review_state: candidate
> snapshot_id: corpus_2026-10-06_core_v1
> raw_text_sha256: sha256:...

[Exact text copied from the reviewed official source.]
```

## Extraction rules

- Copy exact Vietnamese text; do not paraphrase inside evidence chunks.
- Keep article, clause, and point locators.
- Preserve footnotes and cross-references in metadata or parent context.
- Store the source PDF hash and download date.
- Mark amendments and historical text explicitly.
- Keep penalty chunks in a separate collection.
- Create one negative evaluation case for every topic where the corpus lacks enough evidence.

## Approval states

`candidate` → `text_extracted` → `second_review` → `approved`

Use `rejected`, `historical`, or `needs_chain_review` when a source is not safe for current-law evidence.

