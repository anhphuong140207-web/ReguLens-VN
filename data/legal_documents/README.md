# Survey-derived legal document metadata

This directory contains one JSON metadata file for each of the 25 documents listed in `docs/reference/regulens_toan_bo_luat_va_nghi_dinh_from_survey.txt`.

These files are not yet legal provision corpora. The source TXT contains summaries and metadata, not the full official text. Every file therefore uses:

- `review_state: "metadata_only"`
- `legal_status: "needs_amendment_and_effective_status_review"`
- `raw_text: null`
- `provisions: []`

The files must not be indexed as evidence until official text is downloaded, split at article/clause/point level, hashed, and reviewed. Use `scripts/build_survey_documents.py` to regenerate the directory when the survey-derived TXT changes.

