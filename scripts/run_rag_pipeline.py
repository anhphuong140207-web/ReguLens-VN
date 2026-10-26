"""Build ReguLens indexes and run one end-to-end retrieval/generation smoke test."""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis import expand_context, generate_review
from src.config import dense_model_name, file_fingerprint
from src.legal_corpus import filter_results_for_query, load_legal_corpus
from src.retrieval import Retriever


MODEL = dense_model_name()
QUERY = "Người lao động được làm thêm tối đa bao nhiêu giờ trong một ngày?"


def main() -> int:
    load_dotenv(ROOT / ".env", override=False)

    corpus_path = ROOT / "data" / "legal_corpus.jsonl"
    chunks = load_legal_corpus(corpus_path)
    retriever = Retriever(chunks, dense_model=MODEL)
    corpus_fingerprint = file_fingerprint(corpus_path)

    index_dir = ROOT / "data" / "index"
    run_dir = ROOT / "data" / "runs"
    index_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "chunks.json").write_text(
        json.dumps([chunk.as_dict() for chunk in chunks], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.save(index_dir / "dense_embeddings.npy", retriever.embeddings)
    with (index_dir / "bm25.pkl").open("wb") as handle:
        pickle.dump(retriever.bm25_index, handle)
    (index_dir / "manifest.json").write_text(
        json.dumps({"chunk_count": len(chunks), "dense_model": MODEL, "corpus_fingerprint": corpus_fingerprint, "methods": ["bm25", "dense", "hybrid"]}, indent=2),
        encoding="utf-8",
    )

    hybrid = retriever.hybrid(QUERY, 5)
    evidence = filter_results_for_query(QUERY, hybrid.results)
    evidence = expand_context(evidence, chunks)
    review = generate_review(QUERY, {}, evidence)
    output = {
        "query": QUERY,
        "chunk_count": len(chunks),
        "retrieved": [{"chunk_id": item["chunk_id"], "title": item["title"], "score": item["score"]} for item in evidence],
        "review": review,
    }
    output_path = run_dir / "rag_smoke_result.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"Saved index: {index_dir}")
    print(f"Saved result: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
