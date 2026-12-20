"""Compute error taxonomy, macro averages, and token/indexing summary from bidirectional_raw_logs.json."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "experiments" / "results" / "bidirectional_raw_logs.json"
OUT_CSV = ROOT / "experiments" / "results" / "bidirectional_error_analysis.csv"


def main() -> int:
    d = json.loads(RAW.read_text(encoding="utf-8"))
    print("META:", json.dumps(d["metadata"], indent=2))
    print("\nINDEXING & RAM:")
    for ds, obj in d["datasets"].items():
        print(
            f"  {ds:16s}: chunks={obj['chunks']}, ret_qs={obj['retrieval_queries']}, "
            f"e2e_qs={obj['e2e_queries']}, idx={obj['indexing_s']}, rss={obj['peak_rss_mb']}MB"
        )

    datasets = ["LiHuaWorld", "MultiHop-RAG", "2WikiMultiHopQA", "ReguLens-VN"]
    methods = [
        "NaiveRAG",
        "LightRAG_Inspired",
        "MiniRAG_Inspired",
        "RAP-RAG_Inspired",
        "My_RAG_Method (Original)",
        "My_RAG_General + Adaptive",
    ]
    print("\nMACRO AVERAGES ACROSS ALL 4 DATASETS:")
    for m in methods:
        r5 = np.mean([d["datasets"][ds]["retrieval_summary"][m]["recall_at_5"] for ds in datasets])
        mrr = np.mean([d["datasets"][ds]["retrieval_summary"][m]["mrr_at_5"] for ds in datasets])
        ndcg = np.mean([d["datasets"][ds]["retrieval_summary"][m]["ndcg_at_5"] for ds in datasets])
        acc = np.mean([d["datasets"][ds]["e2e_summary"][m]["accuracy_pct"] for ds in datasets])
        faith = np.mean([d["datasets"][ds]["e2e_summary"][m]["faithfulness_pct"] for ds in datasets])
        hal = np.mean([d["datasets"][ds]["e2e_summary"][m]["hallucination_pct"] for ds in datasets])
        lat = np.mean([d["datasets"][ds]["e2e_summary"][m]["avg_e2e_s"] for ds in datasets])
        print(
            f"  {m:26s} | R@5={r5:5.2f}% MRR@5={mrr:5.2f}% nDCG@5={ndcg:5.2f}% | "
            f"E2E Acc={acc:5.2f}% Faith={faith:5.2f}% Halluc={hal:4.2f}% Lat={lat:.3f}s"
        )

    print("\nERROR TAXONOMY BY DATASET x METHOD:")
    err_rows = []
    for ds in datasets:
        rows = [r for r in d["raw_e2e_records"] if r["dataset"] == ds]
        by_m = defaultdict(list)
        for r in rows:
            by_m[r["method"]].append(r)
        for m in methods:
            rs = by_m[m]
            c = Counter()
            for r in rs:
                if r["acc"] == 1.0:
                    c["correct"] += 1
                elif r["hop_type"] == "unanswerable" and not r["abstained"]:
                    c["oos_hallucination"] += 1
                elif r["abstained"]:
                    has_ev = bool(set(r["retrieved_keys"]).intersection(set(r["gold_keys"])))
                    c["over_abstain_with_ev" if has_ev else "abstain_no_ev"] += 1
                else:
                    has_ev = bool(set(r["retrieved_keys"]).intersection(set(r["gold_keys"])))
                    c["wrong_synthesis_with_ev" if has_ev else "retrieval_miss_wrong"] += 1
            err_rows.append(
                {
                    "dataset": ds,
                    "method": m,
                    "total": len(rs),
                    "correct": c["correct"],
                    "over_abstain_with_ev": c["over_abstain_with_ev"],
                    "abstain_no_ev": c["abstain_no_ev"],
                    "wrong_synthesis_with_ev": c["wrong_synthesis_with_ev"],
                    "retrieval_miss_wrong": c["retrieval_miss_wrong"],
                    "oos_hallucination": c["oos_hallucination"],
                }
            )
            print(f"  {ds:15s} | {m:26s} | {dict(c)}")

    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "method",
                "total",
                "correct",
                "over_abstain_with_ev",
                "abstain_no_ev",
                "wrong_synthesis_with_ev",
                "retrieval_miss_wrong",
                "oos_hallucination",
            ],
        )
        w.writeheader()
        w.writerows(err_rows)

    print("\nSAMPLE ERRORS (My_RAG_General + Adaptive):")
    for r in d["raw_e2e_records"]:
        if r["method"] == "My_RAG_General + Adaptive" and r["acc"] == 0.0:
            has_ev = bool(set(r["retrieved_keys"]).intersection(set(r["gold_keys"])))
            full_ev = set(r["gold_keys"]).issubset(set(r["retrieved_keys"]))
            print(
                f"  [{r['dataset']}] {r['qid']} ({r['hop_type']}) "
                f"any_ev={has_ev} full_ev={full_ev} abst={r['abstained']} ans={r['answer'][:110]!r}"
            )

    figs = [p.name for p in sorted((ROOT / "experiments" / "reports" / "figures").glob("*.png"))]
    print("\nFIGURES:", figs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
