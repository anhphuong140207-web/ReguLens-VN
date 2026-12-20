"""Measured BM25/dense/hybrid retrieval benchmark on approved legal queries."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import dense_model_name
from src.legal_corpus import load_legal_corpus
from src.retrieval import Retriever


def hit_and_rr(results: list[dict], gold: set[str], k: int) -> tuple[float, float]:
    ids = [str(item.get("provision_id") or item.get("chunk_id")) for item in results[:k]]
    hit = any(item in gold for item in ids)
    rank = next((index + 1 for index, item in enumerate(ids) if item in gold), None)
    return float(hit), (1.0 / rank if rank else 0.0)


def main() -> None:
    chunks = load_legal_corpus(ROOT / "data" / "legal_corpus.jsonl")
    retriever = Retriever(chunks, dense_model=dense_model_name())
    queries = [
        json.loads(line)
        for line in (ROOT / "data" / "eval" / "legal_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    methods = ("bm25", "dense", "hybrid")
    ks = (1, 3, 5)
    rows: list[dict] = []
    failures: list[dict] = []
    for query in queries:
        gold = set(query.get("gold_ids", []))
        per_method: dict[str, list[dict]] = {}
        for method in methods:
            started = perf_counter()
            result = getattr(retriever, method)(query["selected_text"], max(ks))
            per_method[method] = result.results
            expanded = retriever.expand_context(result.results)
            rows.append(
                {
                    "query_id": query["query_id"],
                    "method": method,
                    "latency_ms": round(result.latency_ms or (perf_counter() - started) * 1000, 3),
                    **{f"hit_at_{k}": hit_and_rr(result.results, gold, k)[0] for k in ks},
                    "mrr_at_5": hit_and_rr(result.results, gold, 5)[1],
                    "raw_top_k": result.results,
                    "expanded_evidence_bundle": expanded,
                }
            )
            provisions = [item.get("provision_id") or item.get("chunk_id") for item in result.results]
            if len(provisions) != len(set(provisions)):
                failures.append(
                    {"query_id": query["query_id"], "method": method, "type": "duplicate_result", "ids": provisions}
                )
            for k in ks:
                if gold and not set(provisions[:k]) & gold:
                    failures.append(
                        {
                            "query_id": query["query_id"],
                            "method": method,
                            "type": "gold_not_in_top_k",
                            "k": k,
                            "gold": sorted(gold),
                            "raw_ids": provisions[:k],
                        }
                    )
            if not gold and result.results:
                failures.append(
                    {
                        "query_id": query["query_id"],
                        "method": method,
                        "type": "unsupported_query_returned_results",
                        "raw_ids": provisions,
                    }
                )
            context_ids = {item.get("chunk_id") for item in expanded}
            missing_context = []
            for item in result.results:
                missing_context.extend(
                    context_id
                    for context_id in [item.get("parent_id"), *(item.get("related_ids") or [])]
                    if context_id and context_id not in context_ids
                )
            if missing_context:
                failures.append(
                    {
                        "query_id": query["query_id"],
                        "method": method,
                        "type": "missing_parent_or_related_context",
                        "ids": sorted(set(missing_context)),
                    }
                )
        for k in ks:
            bm25_ids = {x.get("provision_id") or x.get("chunk_id") for x in per_method["bm25"][:k]}
            dense_ids = {x.get("provision_id") or x.get("chunk_id") for x in per_method["dense"][:k]}
            if gold and not bm25_ids & gold and dense_ids & gold:
                failures.append({"query_id": query["query_id"], "type": "lexical_miss", "k": k})
            if gold and not dense_ids & gold and bm25_ids & gold:
                failures.append({"query_id": query["query_id"], "type": "semantic_miss", "k": k})

    summary: dict[str, dict[str, float | None]] = {}
    query_by_id = {query["query_id"]: query for query in queries}
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        supported_rows = [row for row in method_rows if query_by_id[row["query_id"]].get("gold_ids")]
        unsupported_rows = [row for row in method_rows if not query_by_id[row["query_id"]].get("gold_ids")]
        summary[method] = {
            **{f"hit_at_{k}": sum(row[f"hit_at_{k}"] for row in supported_rows) / len(supported_rows) for k in ks},
            "mrr_at_5": sum(row["mrr_at_5"] for row in supported_rows) / len(supported_rows),
            "unsupported_abstain_rate": sum(not row["raw_top_k"] for row in unsupported_rows)
            / max(1, len(unsupported_rows)),
            "mean_latency_ms": sum(row["latency_ms"] for row in method_rows) / len(method_rows),
        }
    print(json.dumps({"summary": summary, "failures": failures, "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
