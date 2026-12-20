# Scripts

- Kiểm tra/rebuild: `healthcheck.py`, `validate_legal_json.py`, `run_rag_pipeline.py`, `dedupe_legal_json.py`.
- Ingest/OCR: `extract_legal_pdf.py`, `ocr_legal_pdf.py`, `ocr_tesseract_pdf.py`, `build_*_corpus.py`.
- Review: `approve_reviewed_records.py`, `export_review_bundle.py`, `quarantine_unproven_legal_records.py`.
- Provider: `smoke_groq_provider.py`, `smoke_kaggle_provider.py`, `refresh_kaggle_proxy_token.py`.

- Safety/rebuild: `production_readiness.py`, `build_corpus_snapshot.py`, `build_retrieval_artifacts.py`, `recover_corpus.py`, `memory_check.py`, `memory_status.py`.

`run_rag_pipeline.py` is now a safety guard and refuses the historical in-place index rebuild. Use versioned snapshot/published commands; never activate root `data/index/` artifacts.

Luôn đọc `--help`, tạo backup trước khi sửa corpus và không đưa secret vào command history.
