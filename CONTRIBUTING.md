# Contributing to ReguLens VN / Hướng dẫn đóng góp

Thank you for contributing to **ReguLens VN** — an evidence-grounded Vietnamese labour-law Adaptive GraphRAG research system.

## 1. Development Environment / Môi trường phát triển

ReguLens VN uses **`uv`** (CPU-only PyTorch), **`ruff`**, **`basedpyright`**, and **`pytest`**:

```powershell
uv sync --python 3.11
Copy-Item .env.example .env
```

## 2. Mandatory Quality Gates / Cổng kiểm định bắt buộc

Before opening a pull request, run all checks in order:

```powershell
uv sync
uv run ruff check .
uv run ruff format --check .
$env:NODE_OPTIONS="--max-old-space-size=1700"; uv run basedpyright
$env:REGULENS_LIVE_LLM="0"; uv run pytest -q
uv run python scripts/memory_check.py
```

## 3. Research & Legal Integrity Rules / Quy tắc toàn vẹn khoa học & pháp lý

1. **Never fabricate legal evidence, citations, `source_url`, or benchmark metrics.**
2. **Never bypass `src/integrity.py` fail-closed production corpus/index gates.** OCR and candidate records stay isolated in `data/review/` until explicitly verified by human legal reviewers.
3. **Never tune prompts, thresholds, or routing rules on `Test-90` or holdout test sets** — tune strictly on `Dev-30`.
4. **Never commit `.env`, API keys, private data, or model binaries.**
5. **Preserve Vietnamese Unicode NFC** (`encoding="utf-8"` explicitly everywhere).
6. **Keep identifiers in English** and maintain bilingual (EN + VI) documentation when adding or changing public modules, datasets, or experiments.
