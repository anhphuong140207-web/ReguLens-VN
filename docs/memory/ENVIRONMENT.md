# Environment

Verified 2026-12-11 from repository/runtime inspection:

- OS/shell: Windows PowerShell; project root `D:\RAG`.
- Branch: `data`; HEAD `a6f34dd`.
- Python environment: repository `.venv/` uses Python `3.11.9` and includes `pypdf`, `pymupdf`, `rapidocr_onnxruntime`, `easyocr`, `docling`, `rank_bm25`, `sentence_transformers`, `transformers`, `torch`, `sklearn`, `scipy`, `numpy`, `streamlit`, `uvicorn`, `pytest`, `psutil`.
- Hardware: Intel 4-thread CPU, `4.20 GB` physical RAM, no CUDA GPU (`CUDA: False`).
- Disk: measured 2026-12-11: `C:` ~2.71 GiB free; `D:` ~16.24 GiB free. Prefer `D:` for caches; avoid downloading multi-GB weights onto `C:`.
- Locally cached models (`VERIFIED`): `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `models/ocr/latin_PP-OCRv3_rec_mobile.onnx`, and `D:/RAG/.tmp/easyocr-models` (`craft_mlt_25k.pth`, `latin_g2.pth`). Heavy models (`BAAI/bge-m3`, `bge-reranker-v2-m3`, 3B–7B GGUF LLMs) are hardware-blocked on 4.2 GB RAM.
- Secrets: `.env` exists locally and is ignored; no secret values are recorded here.

Prefer D: for project caches and large artifacts. Check disk before OCR/model downloads. Do not alter global Git hooks or configuration.
