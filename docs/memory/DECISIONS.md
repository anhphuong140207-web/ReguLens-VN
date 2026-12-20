# Architectural decisions

Decisions are append-only. User-approved and agent-proposed decisions are labelled.

## ADR-001 — Repository-backed project memory

- Date: 2026-12-06
- Status: ACCEPTED; user-requested
- Context: conversation memory is temporary and project work spans sessions.
- Decision: use root `AGENTS.md`, `PLANS.md`, and selective `docs/memory/*` Markdown plus standard-library status/check utilities.
- Rationale: searchable, version-controlled, portable, low overhead, no extra database.
- Alternatives: external database, vector memory, chat-only history; rejected for overhead or non-portability.
- Consequences: substantive tasks must update current state, task registry, handoff, and validation.
- Evidence/files: this bootstrap request; `scripts/memory_check.py`; `scripts/memory_status.py`.

## ADR-002 — Candidate data remains quarantined from approved evidence

- Date: 2026-12-06
- Status: ACCEPTED safety policy; recovery implementation pending
- Context: manifests label 5,713 records candidate-only while corpus fields mark them approved/effective.
- Decision: do not approve, index, or rebuild from contaminated data during memory bootstrap. Reconcile through a separate data task.
- Rationale: legal evidence integrity and no destructive mutation.
- Alternatives: trust corpus fields; trust candidate manifest; both require investigation.
- Consequences: production readiness is blocked; `DATA-001` is next.
- Evidence/files: `data/legal_corpus.jsonl`, `data/review/legal_clause_candidates_manifest.json`, `docs/memory/DATA_STATUS.md`.

## ADR-003 — Versioned staging and fail-closed activation

- Date: 2026-12-06
- Status: ACCEPTED; implementation verified
- Context: legacy index builder wrote directly into `data/index/` without snapshot mapping.
- Decision: build snapshots/indexes in versioned staging/published directories, validate checksums and one-to-one chunk mappings, and activate only through `data/index/active.json`.
- Consequences: legacy in-place rebuild is refused; failed builds cannot become active; root index artifacts remain historical.
- Evidence/files: `scripts/build_corpus_snapshot.py`, `scripts/build_retrieval_artifacts.py`, `src/integrity.py`, `data/index/active.json`.

## ADR-004 — Dense retrieval disabled by default during recovery

- Date: 2026-12-06
- Status: ACCEPTED; user-required safety constraint
- Context: no verified embedding model/index is available and C: has low free space.
- Decision: build BM25 only; dense requires explicit `--dense-model` and successful load.
- Consequences: retrieval is BM25-ready, dense/hybrid is unavailable until a deliberate model experiment.

## ADR-005 — Separate actionable OCR work from human review

- Date: 2026-12-06
- Status: ACCEPTED
- Decision: the OCR queue contains only actionable OCR/structure work; human review is represented separately in `review_entries`.
- Evidence: `scripts/sync_survey_manifests.py`; latest reconciliation reports 1 OCR/structure task and 41 review tasks.

## ADR-006 — Conservative encoding audit only

- Date: 2026-12-06
- Status: ACCEPTED
- Decision: audit raw bytes and nested JSON strings; report only conservative reversible candidates and never bulk-rewrite legal text.
- Evidence: `scripts/audit_encoding.py`; 74 artifacts audited, 0 conservative matches.

## ADR-007 — Page alignment labels reflect evidence source

- Date: 2026-12-06
- Status: ACCEPTED
- Decision: text-layer exact matches may be `PAGE_VERIFIED`; matches derived from existing OCR page markers are only `PAGE_PROPOSED`; ambiguous/no-text matches remain review queue items.
- Rationale: OCR alignment is useful for prioritization but is not equivalent to source inspection or human legal verification.
- Evidence: `scripts/build_page_text_store.py`, `scripts/align_page_provenance.py`, `data/reports/page_alignment_report.json`.

## ADR-008 — Do not install/download OCR models under unsafe disk conditions

- Date: 2026-12-06
- Status: ACCEPTED
- Decision: keep canonical scan provenance blocked when no local OCR engine is available; do not download Docling/EasyOCR/model assets while C: has critical free space.
- Evidence: Docling/EasyOCR unavailable; C: approximately 0.21 GiB free; canonical page alignment is `PAGE_NOT_FOUND`.
