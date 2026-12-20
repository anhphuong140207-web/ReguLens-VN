# ReguLens VN — Repository & AI Agent Instructions

ReguLens VN is a CPU-only (~4.2 GB RAM) Vietnamese labour-law Adaptive GraphRAG research system. The repository is the durable project memory; conversation context is not authoritative.

## 1. Project Goals & Architecture

- **Goal:** Evidence-grounded Vietnamese labour-law compliance analysis with strict citation verification, early out-of-scope abstention, and reproducible academic benchmarking.
- **Core directories:**
  - `src/`: Reusable application library (`adaptive_rag.py`, `retrieval.py`, `legal_corpus.py`, `integrity.py`, `analysis.py`, `document_parser.py`, `providers/`).
  - `app.py`: Streamlit UI & orchestration only (no core business logic).
  - `experiments/audited_v2/`: Authoritative audited benchmark suite, unit-tested metrics engine (`metrics.py`), and LaTeX/CSV generators.
  - `tests/`: Automated unit, integration, dataset/RAM, and 15+6 compliance verification tests.
  - `data/`: Fail-closed canonical corpus (`data/legal_corpus.jsonl`), source registry, and quarantined review/OCR drafts (`data/review/`).
  - `Datasat_in_my_RAG/` & `results/benchmarks/`: Non-production research QA (`Dev-30`/`Test-90`) and 250-chunk research benchmark corpus.
  - `docs/`: Architecture, methodology, dataset cards, experiment summaries, bilingual file registry (`docs/file_registry/`), and persistent project memory (`docs/memory/`).

## 2. Before Substantive Work

1. Discover applicable `AGENTS.md` files and read `docs/memory/INDEX.md`.
2. Read `docs/memory/CURRENT_STATE.md` and `docs/memory/HANDOFF.md`.
3. Inspect `git status`, relevant source files, tests, manifests, and generated artifacts.
4. Load only memory files relevant to the task; resolve conflicts from actual code and reproducible checks.
5. Recover the active task from `docs/memory/TASKS.md`; do not assume prior work was completed.

## 3. Coding Conventions & Dependency Management

- Manage all Python dependencies via **`uv`** (`pyproject.toml`, `uv.lock`); keep PyTorch pinned to the explicit `pytorch-cpu` index (CPU-only, ~4.2 GB RAM safe).
- Use English identifiers, `pathlib.Path`, explicit `encoding="utf-8"` with Unicode NFC for Vietnamese text, and structured logging over raw `print()` in `src/`.
- Never add blanket `# type: ignore` or weaken tests to pass checks.

## 4. Mandatory Validation Commands

Run before reporting completion or pushing to GitHub:

```powershell
uv sync
uv run ruff check .
uv run ruff format --check .
$env:NODE_OPTIONS="--max-old-space-size=1700"; uv run basedpyright
$env:REGULENS_LIVE_LLM="0"; uv run pytest -q
uv run python scripts/memory_check.py
```

- Do not claim verification without command output or inspected artifact evidence.
- Use evidence labels: `VERIFIED`, `REPORTED`, `PROPOSED`, `ASSUMED`, `BLOCKED`, `DEPRECATED`.

## 5. ReguLens Safety, Dataset & Experimental Integrity Rules

- Official PDFs are immutable source artifacts; never delete original legal documents to free space.
- OCR and candidate records never become legal evidence without explicit human review and provenance; no script may infer approval from filenames, URLs, or LLM outputs.
- Review status (`review_state`) and legal validity (`validity_status`) are independent fields.
- Never fabricate URLs, citations, reviewers, approvals, benchmark measurements, or scientific references.
- Production indexes must identify a verified corpus snapshot and fail closed on invalid/contaminated input; never bypass `src.integrity` gates.
- Missing evidence must produce abstention or explicit uncertainty; API failures are never abstentions and false refusals are never faithful.
- **Anti-leakage & Anti-tampering:** Never tune prompts, thresholds, or routing on `Test-90` or holdout sets (tune on `Dev-30` only). Never manually edit measured benchmark numbers, overwrite historical raw logs, or claim to beat official SOTA using local `(Inspired)` baselines.
- Inspect bytes before encoding repair; never perform blind Vietnamese character replacement.
- Check disk before large artifacts; prefer `D:` for project caches (`UV_CACHE_DIR=D:\Development\uv\cache`).
- **Security:** Never store secrets, API keys, or `.env` files in code, docs, or git commits.

## 6. Context Recovery

After compaction, reset, or restart, reload `docs/memory/INDEX.md`, `CURRENT_STATE.md`, `HANDOFF.md`, inspect the working tree, and continue from the last verified checkpoint. Explicit user instructions and higher-priority platform instructions remain authoritative.
