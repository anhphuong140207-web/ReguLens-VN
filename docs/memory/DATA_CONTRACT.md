# Data contract

Executable validators and schemas take precedence over this summary. Relevant code: `scripts/validate_legal_json.py`, `src/legal_corpus.py`, `src/review_contract.py`.

## Required legal record concepts

Every record needs a stable `chunk_id`, `document_id`, document number/title, locator, exact `raw_text`, `embedding_text`, source URL/type, review state, validity status, snapshot ID, hash/algorithm, schema version, and parent/related IDs. Approved evidence additionally needs explicit human reviewer/date and eligible provenance.

## Independent statuses

- Review: `needs_human_verification`, `approved`, historical/rejected states as supported by executable code.
- Validity: `effective`, `partially_effective`, `repealed`, `superseded`, `unknown`, or candidate states.
- Publication eligibility: approved review plus eligible current validity and complete provenance; do not infer it from either field alone.

## Candidate promotion gate

Confirm exact number/title, official URL/PDF, immutable source hash, page traceability, issue/effective dates, amendment/repeal chain, article/clause/point locator, faithful transcription, reviewer/date, snapshot/topic, and at least one citation audit case. Candidate/OCR records remain outside default production retrieval.

## Integrity rules

PDFs are immutable. UTF-8 is required, but bytes must be inspected before repair. Stable IDs must be unique. Index manifest fingerprint and chunk count must match the eligible corpus snapshot. Missing provenance remains explicit. Penalties are a distinct evidence role. Historical/current text is separated. Quarantine never enters production retrieval.
