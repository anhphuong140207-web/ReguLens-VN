# `eval/` — Core Retrieval Evaluation Entrypoints (EN / VI)

## English
Standalone CLI evaluators for the core `src/retrieval.py` engine:
- `benchmark_retrieval.py`: Compares BM25, dense, and hybrid retrieval on synthetic/local queries.
- `run.py`: Runs baseline demo corpus retrieval checks.
- `run_legal.py`: Benchmarks approved legal queries against `data/legal_corpus.jsonl` with strict `is_legal_scope_query` abstention checks.

## Tiếng Việt
Các script CLI đánh giá cho bộ truy xuất lõi `src/retrieval.py`:
- `benchmark_retrieval.py`: So sánh BM25, dense và hybrid trên tập câu hỏi kiểm thử.
- `run.py`: Chạy kiểm tra nhanh trên corpus demo.
- `run_legal.py`: Đánh giá các câu hỏi pháp lý trên `data/legal_corpus.jsonl` kèm kiểm tra từ chối ngoài phạm vi `is_legal_scope_query`.
