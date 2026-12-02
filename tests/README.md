# Tests

Chạy toàn bộ test:

```powershell
python -m pytest -q
```

- `test_legal_pipeline.py`: corpus, retrieval và context expansion.
- `test_analysis_schema.py`, `test_analysis_validation.py`: JSON/schema/citation.
- `test_review_contract.py`, `test_review_integration.py`: evidence contract và workflow.
- `test_gemini_*.py`: policy/runtime provider.
- `test_e2e_review_pipeline.py`: luồng tổng thể.

Khi corpus thay đổi, cần ghi nhận rõ các test ranking bị ảnh hưởng bởi snapshot mới.
