"""Benchmark the approved legal corpus separately from the synthetic demo."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.legal_corpus import filter_results_for_query, is_legal_scope_query, load_legal_corpus
from src.retrieval import RetrievalResult, Retriever


def main() -> None:
    root = ROOT
    chunks = load_legal_corpus(root / "data" / "legal_corpus.jsonl")
    retriever = Retriever(chunks)
    queries = [
        json.loads(line)
        for line in (root / "data" / "eval" / "legal_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = []
    for query in queries:
        result = (
            retriever.bm25(query["selected_text"], 3)
            if is_legal_scope_query(query["selected_text"])
            else RetrievalResult("bm25", [], 0.0)
        )
        filtered = filter_results_for_query(query["selected_text"], result.results)
        ids = [item["chunk_id"] for item in filtered]
        rows.append(
            {
                "query_id": query["query_id"],
                "top_ids": ids,
                "hit_at_3": bool(set(ids) & set(query["gold_ids"])),
                "expected_abstain": not query["gold_ids"],
                "returned_evidence": bool(ids),
            }
        )
    evaluated = [row for row in rows if not row["expected_abstain"]]
    summary = {
        "query_count": len(rows),
        "supported_query_count": len(evaluated),
        "recall_at_3": sum(row["hit_at_3"] for row in evaluated) / len(evaluated) if evaluated else 0.0,
        "unsupported_abstain_rate": sum(not row["returned_evidence"] for row in rows if row["expected_abstain"])
        / max(1, sum(row["expected_abstain"] for row in rows)),
    }
    print(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
