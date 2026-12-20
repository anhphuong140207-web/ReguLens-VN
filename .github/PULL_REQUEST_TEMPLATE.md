## Pull Request Summary / Tóm tắt thay đổi

- **Goal / Mục tiêu:**
- **Modified components / Thành phần ảnh hưởng:**

## Verification Checklist / Danh sách kiểm tra bắt buộc

- [ ] `uv sync` succeeds cleanly (CPU-only compatible)
- [ ] `uv run ruff check .` passes with 0 errors
- [ ] `uv run ruff format --check .` passes
- [ ] `uv run basedpyright` passes with 0 errors
- [ ] `REGULENS_LIVE_LLM=0 uv run pytest -q` passes
- [ ] `uv run python scripts/memory_check.py` passes with 0 errors
- [ ] No secrets, `.env` files, or fabricated legal evidence/benchmark metrics included
- [ ] Bilingual docs updated if interfaces or datasets changed
