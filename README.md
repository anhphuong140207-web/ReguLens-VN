# ReguLens VN

ReguLens VN is a small, evidence-grounded RAG demo for reviewing Vietnamese employment-policy text. It compares BM25, dense retrieval, and a reciprocal-rank-fusion hybrid on the same corpus, then produces a structured review with citations when an LLM provider is configured.

This repository is a research/demo project. It is not legal advice, does not certify compliance, and only reports against the versioned corpus included or supplied by the operator.

## MVP scope

- Vietnamese text or UTF-8 TXT input
- Human-confirmed selected text and optional known facts
- BM25, dense, or hybrid top-k retrieval
- Parent/related context expansion from corpus metadata
- Citation validation and explicit insufficient-evidence behavior
- Streamlit demo and reproducible retrieval evaluation

The starter corpus is synthetic and clearly marked as such. Replace it only with manually reviewed source excerpts and update the manifest before making legal or research claims.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

To expose the local app on the LAN, run:

```powershell
streamlit run app.py --server.address 0.0.0.0 --server.port 8502
```

Then open `http://<machine-ip>:8502`. This is LAN access only; public internet
access requires a protected deployment or tunnel and should not expose API keys.

## Production run

The included container runs Streamlit as a non-root user with XSRF protection,
restricted upload size, and a healthcheck for the runtime configuration and
legal corpus:

```powershell
docker build -t regulens-vn .
docker run --rm -p 8501:8501 --env-file .env regulens-vn
```

Check a deployed environment without calling Gemini:

```powershell
python scripts/healthcheck.py --json
```

Kaggle Model Proxy or Groq generation is optional; retrieval-only mode remains
available when no provider is configured. Set provider secrets only in `.env`
or Streamlit secrets, never in Git. Approval is disabled by default and must
be explicitly enabled for an authorized deployment with
`REGULENS_CAN_APPROVE=true`.

To run the retrieval benchmark:

```powershell
python -m eval.run
```

For a persistent public deployment, use the included `render.yaml` with a
Render Docker Web Service and persistent disk. Configure Kaggle/Groq secrets
in the provider dashboard, never in the repository. The disk is mounted via
`REGULENS_DATA_DIR` so pending review data is not tied to the container layer.

Dense retrieval is optional and downloads the configured Sentence Transformers model on first use. BM25 works without it. Install `requirements-optional.txt` only when dense retrieval/OCR is needed. Generation uses the Google Gen AI SDK: set `GEMINI_API_KEY` and optionally `GEMINI_MODEL`. Gemini requests use a bounded application retry policy, a configurable timeout, and fail fast for daily quota exhaustion. Configure `GEMINI_REQUEST_TIMEOUT_SECONDS`, `GEMINI_API_RETRY_ATTEMPTS`, `GEMINI_RETRY_MAX_DELAY_SECONDS`, and `GEMINI_QUOTA_COOLDOWN_SECONDS` as needed. Fallback models require explicit opt-in with `GEMINI_ALLOW_MODEL_FALLBACK=true` and `GEMINI_FALLBACK_MODELS`; no paid provider is selected automatically. The app falls back to retrieval-only mode when generation is disabled or no Gemini key is configured.


## Legal corpus ingestion

`data/legal_corpus.jsonl` is loaded only when records have `review_state: "approved"`
and `validity_status` of `effective` or `partially_effective`. Until then, the app
falls back to the clearly labelled synthetic demo corpus.

To test a PDF source:

```powershell
python scripts/extract_legal_pdf.py data/raw/18-vbhn-vpqh.pdf
```

If the result is `OCR_REQUIRED`, provide a UTF-8 text/OCR export and verify it
against the official PDF before creating article-level JSONL records. The extractor
never creates legal evidence automatically from an image-only PDF.

The current JSONL contains PDF-reviewed Nghị định 145/2020/NĐ-CP provisions
(Articles 60, 61, and 66). They are included in retrieval with
`review_state: "approved"`; any additional provisions must follow the same
official-PDF review process before approval.

For a local OCR draft used only for navigation:

```powershell
python scripts/ocr_legal_pdf.py data/raw/18-vbhn-vpqh.pdf data/raw/18-vbhn-vpqh_ocr_draft.txt
```

For review without accessing the local Streamlit app, export a portable bundle:

```powershell
python scripts/export_review_bundle.py
```

Upload `data/eval/review_bundle.md` to GPT and ask it to compare each `raw_text`
with the linked official source. This is a review artifact, not a replacement for
the official source.

## Repository layout

```text
data/corpus/       Reviewed Markdown source excerpts
data/eval/         Queries and relevance labels
src/prepare.py     Corpus loading and validation
src/retrieval.py   BM25, dense, and hybrid retrievers
src/analysis.py    Evidence assembly, generation adapter, validators
eval/run.py        Hit@K, MRR@K, latency, and predictions
app.py             Streamlit demo
configs/           Versioned model and prompt settings
```

## Vietnamese SFT (Kaggle GPU)

The SFT implementation is in `src/sft/dataset.py` and `src/sft/train_sft.py`.
Install the pinned/compatible training dependencies from `requirements-sft.txt`,
then run a data-only validation before using the GPU:

```powershell
pip install -r requirements-sft.txt
python -m src.sft.train_sft --prepare-only
python -m src.sft.train_sft --smoke-test --max-steps 1
python -m src.sft.train_sft --max-steps 400
```

The default source is `5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca` and the base
model is `unsloth/Llama-3.2-1B-Instruct-bnb-4bit`. No Hugging Face token is
stored in code; configure login through Kaggle secrets or `huggingface-cli login`.
The preparation step writes `data/processed/{train,validation,test}.jsonl` and
`manifest.json`, including rejected records, split counts, source revision, and
tokenization/loss assumptions. Padding is excluded from loss (`-100`); all
non-padding conversation tokens are trained, matching the current SFT design.

## Privacy

No secrets or user text are written to Git by default. Local indexes, run outputs, `.env`, and Streamlit secrets are ignored. Keep the GitHub repository private and do not use real employee records without documented authorization.

