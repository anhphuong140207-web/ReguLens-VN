# Source modules

- `legal_corpus.py`: đọc JSONL và lọc evidence theo review/validity state.
- `retrieval.py`: tokenize, BM25, dense, hybrid RRF, cache query và context expansion.
- `prepare.py`: dataclass `Chunk` và loader Markdown.
- `analysis.py`: prompt, provider dispatch, schema/report validation và fallback.
- `analysis_schema.py`: schema claims, evidence references và status.
- `review_contract.py`: evidence bundle và citation contract.
- `ingest.py`: pending review, approval và rebuild orchestration.
- `providers/`: adapter Groq, Kaggle và model providers.
- `sft/`: pipeline fine-tuning tùy chọn.

Giữ ranh giới giữa ingest, retrieval, analysis và presentation; không đặt logic UI vào retriever.
