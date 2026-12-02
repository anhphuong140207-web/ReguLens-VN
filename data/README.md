# Data

- `legal_corpus.jsonl`: corpus pháp lý app nạp mặc định.
- `index/`: BM25/dense artifacts và manifest, có thể rebuild.
- `review/`: candidate, review bundle và backup review.
- `eval/`: query, qrels, annotation và benchmark.
- `survey/`: catalog, OCR draft, PDF nguồn và manifest.
- `legal_documents/`: metadata theo document.
- `raw/`: PDF/text đầu vào cục bộ.
- `runs/`: kết quả chạy pipeline.

Record chỉ được nạp mặc định khi `review_state=approved` và `validity_status` là `effective` hoặc `partially_effective`.
