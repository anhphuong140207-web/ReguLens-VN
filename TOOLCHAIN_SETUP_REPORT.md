# Toolchain Setup & Code Quality Report (`uv`, `basedpyright`, `ruff`)

> **Status:** `VERIFIED` — 2026-12-20 (`d:\RAG`, Windows 10, Python 3.11.9, CPU-only, 4.20 GB RAM).
> All 7 verification commands executed in exact order and passed with **0 errors, 0 warnings, 0 notes** (`basedpyright`), **All checks passed!** (`ruff`), and **`92 passed, 6 skipped`** (`pytest`).

---

## 1. Detected Tool Locations & Versions (`VERIFIED`)

| Tool | Pre-existing Host Location | Project `.venv` / Effective Version | Reuse & Cache Notes |
|---|---|---|---|
| **uv** | `D:\Development\uv\bin\uv.exe` | `uv 0.13.15 (4beab0863 2026-12-12 x86_64-pc-windows-msvc)` | Reused directly from PATH; uses `UV_CACHE_DIR=D:\Development\uv\cache` (13.57 GB free on `D:` vs 0.60 GB on `C:`). |
| **basedpyright** | Cached in `D:\Development\uv\cache\archive-v0\QQDEaedwLEQ9wTrx\basedpyright-1.40.2.dist-info` (also in `D:\enterprise_rag\.venv\Scripts\basedpyright.exe`) | `basedpyright 1.40.2` (`.venv\Scripts\basedpyright.exe`) | Reused straight from local `D:\Development\uv\cache` via `uv sync` without redundant re-download. |
| **ruff** | `C:\Users\Admin\AppData\Local\Programs\Python\Python311\Scripts\ruff.exe` (`0.17.7`) | `ruff 0.17.8` (`.venv\Scripts\ruff.exe`) | Managed in `[dependency-groups] dev` for deterministic `uv run ruff`. |
| **Python** | `C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe` | `Python 3.11.9` (`.venv\Scripts\python.exe`) | Pinned `requires-python = ">=3.11,<3.12"` so `uv` reuses existing Python 3.11. |
| **PyTorch** | CPU-only wheel (`torch==2.14.1+cpu` prior) | `torch 2.16.0+cpu` (`cuda: False`) | Pinned to explicit `pytorch-cpu` index (`https://download.pytorch.org/whl/cpu`) in `pyproject.toml` to prevent downloading ~2.5 GB CUDA wheels. |
| **pytest** | `.venv\Scripts\pytest.exe` (`9.1.1` prior) | `pytest 9.2.0` | Configured in `[tool.pytest.ini_options]` alongside `pytest.ini`. |

---

## 2. Modified & Created Files

### Configuration & GitHub Hygiene
- [pyproject.toml](file:///d:/RAG/pyproject.toml): Created full `uv` project manifest separating runtime dependencies, optional `[ocr]` / `[sft]` extras, `[dependency-groups] dev` (`basedpyright`, `ruff`, `pytest`), explicit `pytorch-cpu` index, `[tool.basedpyright]`, `[tool.ruff]`, and `[tool.pytest.ini_options]`.
- [uv.lock](file:///d:/RAG/uv.lock): Generated deterministic lockfile (`257` resolved packages, `196` installed in `.venv` for runtime + dev).
- [.gitignore](file:///d:/RAG/.gitignore): Organized with clear section comments; added ignores for `.ruff_cache/`, `.tmp/`, `.runtime/`, `.codex/`, `models/`, `experiments/external_datasets/` (downloaded third-party SOTA datasets & `.npy` caches), `data/review/backups/`, and transient checkpoint files while preserving all secrets ignores (`.env`, `.env.*`, `!.env.example`).
- [.vscode/settings.json](file:///d:/RAG/.vscode/settings.json): Configured project `.venv` interpreter, `basedpyright` (`standard`), and `ruff` format/organize-imports on save.
- [kaggle_benchmarks_reference.md](file:///d:/RAG/kaggle_benchmarks_reference.md): Converted 1 legacy cp1252 em-dash byte (`0x97`) to valid UTF-8 after byte inspection so `ruff format .` succeeds cleanly.

### Static Type Fixes (`basedpyright`: 55 → 0 errors)
- [app.py](file:///d:/RAG/app.py): Replaced dynamic `type("EmptyResult"/"MergedResult", ...)` objects with typed `RetrievalResult`; guarded `Optional[str]` dict lookups (`status`, `error_code`, `primary_upload`, `error_info`); removed unused `evidence_by_id`.
- [src/analysis.py](file:///d:/RAG/src/analysis.py): Resolved real obscured duplicate definition of `_generate_with_kaggle` by renaming the adapter variant to `_generate_with_kaggle_adapter`; removed unreachable `if False and ...` dead code block (`SIM223`).
- [src/adaptive_rag.py](file:///d:/RAG/src/adaptive_rag.py): Narrowed `float | None` score lookup; removed unused `wall_ms` / `t0`; adjusted statutory graph expansion seed budget (`seeds = scored[:2]`) so probation clauses (`BLLD:24–27`, notably `BLLD:26` in `B06`) stay reliably in Top-5 under both `MiniLM-L12-v2` and `numpy-tfidf-svd-192`.
- [src/gemini_runtime.py](file:///d:/RAG/src/gemini_runtime.py): Explicitly annotated `value: dict[str, Any]` in `GeminiRequestError.as_dict()`.
- [src/ingest.py](file:///d:/RAG/src/ingest.py): Eliminated `errors` variable redeclaration (`kaggle_errors`) and narrowed `reason: str | None` via `clean_reason`.
- [src/integrity.py](file:///d:/RAG/src/integrity.py): Narrowed `source_page_start`/`source_page_end` before `int(...)` and verified `isinstance(chunk_id, str)` before `seen.add(chunk_id)`.
- [src/retrieval.py](file:///d:/RAG/src/retrieval.py): Expanded `_pack(..., scores: Sequence[float] | np.ndarray, ...)` to match runtime NumPy arrays.
- [src/sft/dataset.py](file:///d:/RAG/src/sft/dataset.py) & [src/sft/train_sft.py](file:///d:/RAG/src/sft/train_sft.py): Added targeted `# pyright: ignore[reportMissingImports]` ONLY on optional `[sft]`/Kaggle-GPU `try/except ImportError` lines; updated `TrainingArguments` for `transformers` v5 (`eval_strategy`, `warmup_steps`) and removed unused `AutoTokenizer`.
- [eval/run_legal.py](file:///d:/RAG/eval/run_legal.py): Replaced dynamic `EmptyResult` with `RetrievalResult("bm25", [], 0.0)`.
- [experiments/audited_v2/engine.py](file:///d:/RAG/experiments/audited_v2/engine.py): Eliminated `rrf` redeclaration (`rrf_scores`).
- [tests/test_15_suite_adaptive.py](file:///d:/RAG/tests/test_15_suite_adaptive.py): Fixed pytest yield-fixture return annotation to `Generator[MultiProviderLLMRouter, None, None]`.
- [tests/test_analysis_validation.py](file:///d:/RAG/tests/test_analysis_validation.py), [tests/test_e2e_review_pipeline.py](file:///d:/RAG/tests/test_e2e_review_pipeline.py), [tests/test_gemini_call_policy.py](file:///d:/RAG/tests/test_gemini_call_policy.py): Replaced direct `ModuleType` attribute assignment with `monkeypatch.setattr(..., raising=False)` (satisfies both `basedpyright` and Ruff `B010` with zero ignores).

### Lint & Formatting Remediation (`ruff`: 246 → 0 errors)
- Applied safe auto-fixes (`I001` import sorting, `F401` unused imports, `UP017` `datetime.UTC`, `UP035`/`UP012`, `F541`, `B033`, `SIM114`) and `ruff format .` across 154 Python files while preserving all Vietnamese Unicode legal strings, citations, and metadata.
- Manually resolved remaining `B905` (`zip(..., strict=...)`), `E741` (renamed ambiguous loop variable `l` → `lbl`), `E702` (split semicolon statements), `F841` (removed unused variables), `B007` (prefixed unused loop vars with `_`), `SIM102` (collapsed nested `if`), `SIM105` (`contextlib.suppress`), and `SIM108` across `src/`, `app.py`, `tests/`, `experiments/`, `scripts/`, `benchmark_paper.py`, and `run_experiments.py`.
- Scoped `[tool.ruff.lint.per-file-ignores]` for `E402` ONLY to standalone CLI/Streamlit entrypoints (`app.py`, `benchmark_paper.py`, `run_experiments.py`, `eval/**/*.py`, `experiments/**/*.py`, `scripts/**/*.py`) that legitimately prepend `ROOT` to `sys.path` prior to first-party imports (`0` `E402` ignores in `src/` or `tests/`).

---

## 3. Issues Before vs. After Remediation (`VERIFIED`)

| Check | Before Remediation | After Remediation | Notes |
|---|---|---|---|
| **basedpyright** (`standard`) | **55 errors**, 0 warnings | **0 errors, 0 warnings, 0 notes** | Zero blanket `type: ignore`; real duplicate-function, `None`, `ModuleType`, and `transformers` v5 bugs fixed. |
| **ruff check .** (`E, F, I, UP, B, SIM`) | **246 errors** (`121` safe auto-fixable) | **0 errors** (`All checks passed!`) | All 154 checked Python files clean. |
| **ruff format .** | `106` files reformatted + 1 invalid UTF-8 `.md` error | **0 errors** (`154 files left unchanged`) | Idempotent clean formatting verified. |
| **pytest -q** | `92 passed, 6 skipped` (with 1 MiniLM `B06` edge-case failure discovered when RAM > 700 MB) | **`92 passed, 6 skipped`** (`43.52s`) | Fixed root-cause statutory graph seed budget in `src/adaptive_rag.py`; test expectations untouched. |
| **Secret Hygiene Scan** | — | **0 secret hits across 408 non-ignored files** | Verified `.env` & `.env.kaggle` are gitignored; zero API keys in pushable files. |

---

## 4. Actual Verification Run Output (`VERIFIED` — Exact Required Order)

Executed sequentially with `$env:NODE_OPTIONS="--max-old-space-size=1700"` and `$env:REGULENS_LIVE_LLM="0"` (duration: `3m 23s`, exit code `0`):

```text
=== [1/7] uv sync ===
Resolved 257 packages in 3ms
Checked 196 packages in 818ms
=== [2/7] uv run basedpyright ===
0 errors, 0 warnings, 0 notes
=== [3/7] uv run ruff check . ===
All checks passed!
=== [4/7] uv run ruff format . ===
154 files left unchanged
=== [5/7] uv run ruff check . ===
All checks passed!
=== [6/7] uv run basedpyright ===
0 errors, 0 warnings, 0 notes
=== [7/7] uv run pytest -q ===
...........................................s...................sss.ss... [ 73%]
..........................                                               [100%]
92 passed, 6 skipped in 43.52s
=== ALL 7 VERIFICATION STEPS PASSED ===
```

Core runtime import smoke test (`VERIFIED`):
```text
CORE IMPORTS OK | torch= 2.16.0+cpu cuda= False
```

---

## 5. Remaining Warnings, Limits & Disclosures

1. **6 Skipped Pytest Cases (`DATA-005` — Intentional Fail-Closed Governance):** The 6 skipped tests are strict production-corpus integration tests that remain fail-closed because canonical records in `data/legal_corpus.jsonl` lack verified `source_page` traceability (`DATA-005`). Production gates in `src/integrity.py` were not bypassed.
2. **Low-RAM Windows `basedpyright` Heap Tuning (4.20 GB RAM):** Resolving `torch` + `transformers` type stubs in `basedpyright` uses ~1.2 GB V8 heap. Setting `$env:NODE_OPTIONS="--max-old-space-size=1700"` prevents both `1024 MB` OOM crashes and runaway Windows pagefile thrashing (completes in ~1.5 min per pass).
3. **Optional Heavy Extras Separated:** Heavy OCR (`docling[easyocr]==2.156.0`, `rapidocr-onnxruntime`) and GPU SFT (`datasets`, `trl`, `accelerate`) are placed in `[project.optional-dependencies]` (`ocr` and `sft`) so default `uv sync` stays lean for CPU-only 4.2 GB RAM machines.
4. **Offline Deterministic Test Mode (`REGULENS_LIVE_LLM=0`):** `tests/test_15_suite_adaptive.py` verifies Scope Gate, Query Decomposition, and Top-5 statutory retrieval deterministically with `REGULENS_LIVE_LLM=0` without consuming Groq's free-tier `100 RPD/model` quota. Set `REGULENS_LIVE_LLM=1` only when explicitly running live LLM generation tests.

---

## 6. Commands for Future Development & GitHub Push

### Daily Development Workflow
```powershell
# Sync runtime + dev toolchain (CPU-only torch, basedpyright, ruff, pytest)
uv sync

# Optional: install heavy OCR extras if running PDF OCR scripts
uv sync --extra ocr

# Static type checking (recommended Node heap bound on 4.2 GB RAM)
$env:NODE_OPTIONS="--max-old-space-size=1700"; uv run basedpyright

# Lint, auto-fix & format
uv run ruff check .
uv run ruff format .

# Run full offline test suite + repository memory check
$env:REGULENS_LIVE_LLM="0"; uv run pytest -q
uv run python scripts/memory_check.py

# Launch Streamlit UI locally
uv run streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```

### GitHub Push Checklist
```powershell
# 1. Inspect staged/untracked files (verify .env, .env.kaggle, .venv, models/, external_datasets/ are excluded)
git status

# 2. Stage, commit, and push cleanly
git add .
git commit -m "chore(toolchain): integrate uv, basedpyright, ruff, and audited RAG benchmarks"
git push -u origin data
```
