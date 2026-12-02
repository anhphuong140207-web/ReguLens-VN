# Scripts

- Kiểm tra/rebuild: `healthcheck.py`, `validate_legal_json.py`, `run_rag_pipeline.py`, `dedupe_legal_json.py`.
- Ingest/OCR: `extract_legal_pdf.py`, `ocr_legal_pdf.py`, `ocr_tesseract_pdf.py`, `build_*_corpus.py`.
- Review: `approve_reviewed_records.py`, `export_review_bundle.py`, `quarantine_unproven_legal_records.py`.
- Provider: `smoke_groq_provider.py`, `smoke_kaggle_provider.py`, `refresh_kaggle_proxy_token.py`.

Luôn đọc `--help`, tạo backup trước khi sửa corpus và không đưa secret vào command history.
