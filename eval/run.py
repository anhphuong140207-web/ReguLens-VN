"""Run a small retrieval benchmark over data/eval/queries.jsonl."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prepare import load_corpus
from src.retrieval import Retriever


def metrics(results: list[dict], gold: list[str], k: int) -> tuple[float, float]:
    ids = [x["chunk_id"] for x in results[:k]]
    hits = sum(x in gold for x in ids)
    rr = next((1 / (i + 1) for i, x in enumerate(ids) if x in gold), 0.0)
    return float(hits > 0), rr


def main() -> None:
    root = ROOT
    chunks = load_corpus(root / "data" / "corpus")
    retriever = Retriever(chunks)
    queries = [
        json.loads(line)
        for line in (root / "data" / "eval" / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = []
    for q in queries:
        for method in ("bm25", "dense", "hybrid"):
            started = perf_counter()
            result = getattr(retriever, method)(q["selected_text"], 5)
            hit, rr = metrics(result.results, q["gold_ids"], 5)
            rows.append(
                {
                    "query_id": q["query_id"],
                    "method": method,
                    "hit_at_5": hit,
                    "mrr_at_5": rr,
                    "latency_ms": result.latency_ms or (perf_counter() - started) * 1000,
                }
            )
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
