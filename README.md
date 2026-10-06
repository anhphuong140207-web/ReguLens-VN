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

To run the retrieval benchmark:

```powershell
python -m eval.run
```

Dense retrieval downloads the configured Sentence Transformers model on first use. BM25 works without that model. Generation is optional; set `OPENAI_API_KEY` and `OPENAI_MODEL` in a local `.env` only if you want LLM analysis.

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

## Privacy

No secrets or user text are written to Git by default. Local indexes, run outputs, `.env`, and Streamlit secrets are ignored. Keep the GitHub repository private and do not use real employee records without documented authorization.

